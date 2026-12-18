"""Grad-CAM (Part C) — the hook-based implementation of Session 14 (Experiments 38–39), packaged as a class."""
import base64
import io

import numpy as np
import torch
from matplotlib import cm as mpl_cm
from PIL import Image


class GradCAM:
    """Hooks on the last convolutional block (model.layer4[-1]) store the feature maps A^k and their gradients.
    alpha_k^c = mean over (i, j) of d y^c / d A^k_ij ;  heatmap = ReLU( sum_k alpha_k^c A^k ), scaled to 0..1."""

    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        self.layer = target_layer if target_layer is not None else model.layer4[-1]
        self.store = {}
        self.handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.store["A"] = output
        output.register_hook(lambda g: self.store.__setitem__("dA", g))

    def __call__(self, x, class_idx=None):
        """x: (1, 3, H, W). Returns (heatmap 7x7 in 0..1, class index, softmax probabilities, alpha (512,))."""
        self.model.zero_grad()
        x = x.clone().requires_grad_(False)
        logits = self.model(x)
        probs = logits.softmax(1)[0].detach()
        c = int(logits.argmax(1)) if class_idx is None else int(class_idx)
        logits[0, c].backward()
        A, dA = self.store["A"].detach()[0], self.store["dA"].detach()[0]       # (512, 7, 7)
        alpha = dA.mean(dim=(1, 2))                                           # channel importance weights
        cam = torch.relu((alpha[:, None, None] * A).sum(0))
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), c, probs.cpu().numpy(), alpha.cpu().numpy()

    def remove(self):
        self.handle.remove()


def overlay(image: Image.Image, cam: np.ndarray, alpha=0.45, size=None):
    """Resize the heatmap to the image (bilinear, as in Session 14) and blend it with the 'jet' colour map."""
    image = image.convert("RGB")
    if size:
        image = image.resize((size, size))
    heat = Image.fromarray(np.uint8(255 * cam)).resize(image.size, Image.Resampling.BILINEAR)
    heat = np.asarray(heat) / 255.0
    colour = mpl_cm.jet(heat)[..., :3]
    out = (1 - alpha) * np.asarray(image) / 255.0 + alpha * colour
    return Image.fromarray(np.uint8(255 * out.clip(0, 1))), heat


def focus_area(heat: np.ndarray, threshold=0.6):
    """Percentage of the image with heatmap >= threshold (Session 14, Experiment 39)."""
    return 100 * float((heat >= threshold).mean())


def bean_mask(image: Image.Image, size=224):
    """Rough foreground mask of the bean (pixels that differ from the border colour). Used to measure how much
    of the Grad-CAM energy falls on the bean versus the background."""
    a = np.asarray(image.convert("RGB").resize((size, size))).astype(float)
    border = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.sqrt(((a - bg) ** 2).sum(-1))
    return dist > max(30.0, np.percentile(dist, 40))


def energy_on_bean(heat: np.ndarray, mask: np.ndarray):
    """Share (%) of the heatmap energy that lies on the bean mask."""
    return 100 * float(heat[mask].sum() / (heat.sum() + 1e-8))


def to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
