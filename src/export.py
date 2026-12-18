"""ONNX export, numerical-parity check and latency benchmark (Part B).

Based on Session 14, Experiment 37 (torch.onnx.export -> onnx.checker -> onnxruntime -> compare outputs),
extended with dynamic batch axes, a batch of real test images, top-1 agreement and latency statistics.
"""
import time

import numpy as np
import torch
import torch.nn as nn


def export_onnx(model, path, input_size=224, opset=17):
    """Export a model whose forward returns logits. model.eval() + torch.no_grad() are applied here:
    eval() freezes BatchNorm (running statistics) and turns Dropout off, so the exported graph is the
    deterministic inference function; no_grad() avoids recording an autograd graph during tracing."""
    model = model.eval().cpu()
    dummy = torch.randn(1, 3, input_size, input_size)
    kwargs = dict(export_params=True, opset_version=opset, do_constant_folding=True,
                  input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}})
    with torch.no_grad():
        try:
            torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
        except TypeError:                      # older PyTorch without the `dynamo` argument
            torch.onnx.export(model, dummy, str(path), **kwargs)
    return path


class GradCamExport(nn.Module):
    """ResNet-18 that returns (logits, Grad-CAM of the predicted class) in ONE forward pass, so that the
    API can produce Grad-CAM with ONNX Runtime, which has no autograd.

    Grad-CAM:  alpha_k^c = (1/Z) sum_ij  d y^c / d A^k_ij ,   L^c = ReLU( sum_k alpha_k^c A^k ).
    In ResNet-18 the last conv block is followed by global average pooling p_k = (1/Z) sum_ij A^k_ij and the
    head, so d y^c / d A^k_ij = (1/Z) d y^c / d p_k is the same at every position: alpha_k^c is proportional
    to d y^c / d p_k, which can be written in closed form for our heads:
      * Linear head:                         d y^c / d p = W[c]
      * Dropout-Linear-ReLU-Dropout-Linear:  d y^c / d p = (W2[c] * 1[h > 0]) @ W1     (dropout = identity in eval)
    The result is checked against the hook-based Grad-CAM of Session 14 in the notebook.
    """

    def __init__(self, net):
        super().__init__()
        self.net = net.eval()
        head = net.fc
        if isinstance(head, nn.Linear):
            self.kind, self.l1, self.l2 = "linear", head, None
        else:
            lin = [m for m in head if isinstance(m, nn.Linear)]
            assert len(lin) == 2, "unsupported head"
            self.kind, self.l1, self.l2 = "mlp", lin[0], lin[1]

    def features(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        return n.layer4(n.layer3(n.layer2(n.layer1(x))))          # A: (B, 512, 7, 7)

    def forward(self, x):
        A = self.features(x)
        p = A.mean(dim=(2, 3))                                     # global average pooling
        if self.kind == "linear":
            logits = self.l1(p)
            c = logits.argmax(1)
            g = self.l1.weight[c]                                  # (B, 512)
        else:
            h = self.l1(p)
            logits = self.l2(torch.relu(h))
            c = logits.argmax(1)
            g = (self.l2.weight[c] * (h > 0).to(h.dtype)) @ self.l1.weight
        cam = torch.relu((g[:, :, None, None] * A).sum(1))        # (B, 7, 7)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)   # 0..1 per image
        return logits, cam


def export_gradcam_onnx(net, path, input_size=224, opset=17):
    m = GradCamExport(net).eval().cpu()
    dummy = torch.randn(1, 3, input_size, input_size)
    kwargs = dict(export_params=True, opset_version=opset, do_constant_folding=True,
                  input_names=["input"], output_names=["logits", "cam"],
                  dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}, "cam": {0: "batch_size"}})
    with torch.no_grad():
        try:
            torch.onnx.export(m, dummy, str(path), dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(m, dummy, str(path), **kwargs)
    return path


def ort_session(path, threads=None):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def parity(model, session, batches):
    """Max |y_torch - y_onnx| and top-1 agreement over a list of input batches (CPU, FP32)."""
    model = model.eval().cpu()
    name = session.get_inputs()[0].name
    diffs, agree, n = [], 0, 0
    with torch.no_grad():
        for x in batches:
            yt = model(x).numpy()
            yo = session.run(None, {name: x.numpy()})[0]
            diffs.append(np.abs(yt - yo).max())
            agree += int((yt.argmax(1) == yo.argmax(1)).sum()); n += len(x)
    return {"max_abs_diff": float(np.max(diffs)), "top1_agreement": 100 * agree / n, "n_images": n}


def benchmark(fn, x, warmup=5, runs=50):
    """Latency statistics of fn(x) in ms (mean, P50, P95) and throughput in images/s."""
    for _ in range(warmup):
        fn(x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(x); t.append((time.perf_counter() - t0) * 1000)
    t = np.array(t)
    return {"mean_ms": t.mean(), "p50_ms": np.percentile(t, 50), "p95_ms": np.percentile(t, 95),
            "throughput_img_s": len(x) * 1000 / t.mean()}
