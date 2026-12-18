"""Post-training quantization of the ONNX model with ONNX Runtime (elective Task 2).

Model A: FP32 ONNX.  Model B: dynamic INT8 (weights INT8, activations quantized on the fly at run time, i.e.
FP32 in the graph).  Model C: static INT8 (weights and activations INT8, activation ranges calibrated on a
representative set of training images, QDQ format, per-channel weights).
"""
from collections import Counter

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process


class ImageCalibrationReader(CalibrationDataReader):
    """Feeds calibration batches (numpy, NCHW, already normalised) to the static quantizer."""

    def __init__(self, batches, input_name="input"):
        self.data = iter([{input_name: b} for b in batches])

    def get_next(self):
        return next(self.data, None)


def preprocess(fp32_path, out_path):
    """Shape inference + graph optimisation recommended by ONNX Runtime before quantization."""
    quant_pre_process(str(fp32_path), str(out_path), skip_symbolic_shape=True)
    return out_path


def make_dynamic(fp32_path, out_path):
    quantize_dynamic(str(fp32_path), str(out_path), weight_type=QuantType.QInt8)
    return out_path


def make_static(fp32_path, out_path, calib_batches, per_channel=True):
    quantize_static(str(fp32_path), str(out_path), ImageCalibrationReader(calib_batches),
                    quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=per_channel)
    return out_path


def op_summary(path):
    """Operator types in the graph (used to report which layers were quantized)."""
    return Counter(n.op_type for n in onnx.load(str(path)).graph.node)


def quantized_layer_types(path):
    """Layer types that run in INT8.
    Dynamic model: the integer operators inserted by ONNX Runtime (ConvInteger, MatMulInteger).
    Static (QDQ) model: the operators whose inputs come from a DequantizeLinear node, i.e. layers wrapped by
    Quantize/Dequantize pairs that ONNX Runtime fuses into INT8 kernels at load time."""
    g = onnx.load(str(path)).graph
    ops = Counter(n.op_type for n in g.node)
    integer = {k: v for k, v in ops.items() if k.endswith("Integer") or k.startswith("QLinear")}
    if integer:
        return integer
    dq_out = {o for n in g.node if n.op_type == "DequantizeLinear" for o in n.output}
    wrapped = Counter(n.op_type for n in g.node if n.op_type not in ("QuantizeLinear", "DequantizeLinear")
                      and any(i in dq_out for i in n.input))
    return dict(wrapped)


def evaluate_session(session, loader):
    """Accuracy (%) and predictions of an ONNX Runtime session over a PyTorch DataLoader."""
    name = session.get_inputs()[0].name
    ys, ps = [], []
    for x, y in loader:
        out = session.run(None, {name: x.numpy()})[0]
        ys.append(y.numpy()); ps.append(out.argmax(1))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return 100 * float((y == p).mean()), y, p
