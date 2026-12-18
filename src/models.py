"""Backbone + classification heads."""
import torch.nn as nn
from torchvision import models


def build_model(kind: str = "baseline", n_classes: int = 4, pretrained: bool = True, dropout: float = 0.3):
    """baseline: ResNet-18 with its fc replaced by one Linear layer.
    tuned:    ResNet-18 with a regularised head (Dropout(dropout) → Linear 512→256 → ReLU → Dropout 0.2 → Linear)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    in_f = net.fc.in_features
    if kind == "baseline":
        net.fc = nn.Linear(in_f, n_classes)
    elif kind == "tuned":
        net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, 256), nn.ReLU(inplace=True),
                               nn.Dropout(0.2), nn.Linear(256, n_classes))
    else:
        raise ValueError(kind)
    return net


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
