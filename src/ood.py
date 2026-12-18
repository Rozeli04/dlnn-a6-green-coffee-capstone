"""'Is this a coffee bean?' guard (extra experiment E4): Mahalanobis distance in feature space.

A classifier always answers with one of its classes, even for an image that is not a coffee bean (a logo got
'defect' at 95 %). Softmax confidence cannot detect this. Following Lee et al. (2018, 'A simple unified framework
for detecting out-of-distribution samples'), we model the 512-d pooled features of the training images with one
Gaussian per class and a shared covariance. The score of an image is its smallest Mahalanobis distance to the
class means: in-distribution beans are close, unrelated images are far. The threshold is the 99th percentile of
the validation scores, i.e. at most ~1 % of normal beans are rejected.
"""
import numpy as np
import torch
import torch.nn as nn

from .export import GradCamExport


class GradCamOODExport(GradCamExport):
    """Same graph as GradCamExport (logits, Grad-CAM) plus a third output: the pooled 512-d features."""

    def forward(self, x):
        A = self.features(x)
        p = A.mean(dim=(2, 3))
        if self.kind == "linear":
            logits = self.l1(p); c = logits.argmax(1); g = self.l1.weight[c]
        else:
            h = self.l1(p); logits = self.l2(torch.relu(h)); c = logits.argmax(1)
            g = (self.l2.weight[c] * (h > 0).to(h.dtype)) @ self.l1.weight
        cam = torch.relu((g[:, :, None, None] * A).sum(1))
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return logits, cam, p


def export_gradcam_ood_onnx(net, path, input_size=224, opset=17):
    m = GradCamOODExport(net).eval().cpu()
    dummy = torch.randn(1, 3, input_size, input_size)
    kwargs = dict(export_params=True, opset_version=opset, do_constant_folding=True,
                  input_names=["input"], output_names=["logits", "cam", "features"],
                  dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"},
                                "cam": {0: "batch_size"}, "features": {0: "batch_size"}})
    with torch.no_grad():
        try:
            torch.onnx.export(m, dummy, str(path), dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(m, dummy, str(path), **kwargs)
    return path


def fit_mahalanobis(features, labels, n_classes):
    """Class means and the inverse of the shared (Ledoit-Wolf shrunk) covariance."""
    from sklearn.covariance import LedoitWolf
    features = np.asarray(features, dtype=np.float64)
    means = np.stack([features[labels == c].mean(0) for c in range(n_classes)])
    centred = features - means[labels]
    precision = LedoitWolf().fit(centred).precision_
    return means.astype(np.float32), precision.astype(np.float32)


def mahalanobis_score(features, means, precision):
    """Smallest squared Mahalanobis distance to any class mean (higher = more unusual)."""
    f = np.asarray(features, dtype=np.float64)
    d = []
    for mu in means.astype(np.float64):
        z = f - mu
        d.append(np.einsum("ij,jk,ik->i", z, precision.astype(np.float64), z))
    return np.min(np.stack(d, 1), 1)


def auroc(scores_in, scores_out):
    """Area under the ROC curve for 'out' (positive) vs 'in' (negative): 1.0 = perfect separation."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(scores_in)), np.ones(len(scores_out))]
    return float(roc_auc_score(y, np.r_[scores_in, scores_out]))
