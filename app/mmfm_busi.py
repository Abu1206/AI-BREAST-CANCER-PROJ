"""Inference adapter for the public MMFM BUSI ResNet-18 checkpoint.

Checkpoint: noe95/mmfm-breast-imaging-checkpoints/busi_resnet18_fold1.pth
Model implementation follows NouranFadlallah/MMFM's SingleBackboneClassifier
and torchvision ResNet-18 state-dict layout. The checkpoint is CC BY 4.0.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn

from app.busi_preprocessing import prepare_busi_image

def _conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = _conv3x3(in_channels, channels, stride)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18Backbone(nn.Module):
    """ResNet-18 matching torchvision's standard parameter names and shapes."""
    def __init__(self):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Identity()
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _make_layer(self, channels: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        layers = [BasicBlock(self.inplanes, channels, stride, downsample)]
        self.inplanes = channels
        layers.extend(BasicBlock(self.inplanes, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(self.avgpool(x).flatten(1))


class MMFMBusiClassifier(nn.Module):
    """Single-modality binary classifier from the public MMFM BUSI checkpoint."""
    def __init__(self):
        super().__init__()
        self.backbone = ResNet18Backbone()
        self.projection = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(512, 2)

    def forward(self, x1: torch.Tensor, x2=None, x3=None, presence_mask=None):
        logits = self.classifier(self.projection(self.backbone(x1)))
        return logits, None, None


def preprocess_busi(image: Image.Image, mask: Image.Image | None = None, size: int = 224) -> torch.Tensor:
    """Match the checkpoint's deterministic BUSI validation transform.

    It converts to grayscale, median-filters, optionally crops to the mask bounds
    with a 5% margin, resizes, scales to [0, 1], and repeats grayscale to RGB.
    """
    _, image, _ = prepare_busi_image(image, mask, size)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1).contiguous()
