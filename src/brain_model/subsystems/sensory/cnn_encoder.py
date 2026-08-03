from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

from brain_model.core.interfaces import SensorySubsystem
from brain_model.core.signals import SensoryEmbedding


class VGGCNNEncoder(SensorySubsystem):
    """VGG-style CNN encoder that projects to a fixed embedding size.

    If torchvision is available, VGG11 is used as a backbone (pretrained
    optional). Otherwise a small ConvNet fallback is used.
    """

    modality = "visual"

    def __init__(self, input_size: tuple = (3, 64, 64), out_dim: int = 64, pretrained: bool = False):
        super().__init__()
        self.out_dim = out_dim
        try:
            from torchvision import models

            vgg = models.vgg11(pretrained=pretrained)
            features = vgg.features
            # Adaptive pool + flatten to produce feature vector
            self.backbone = nn.Sequential(features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
            in_dim = vgg.classifier[0].in_features
            self.proj = nn.Linear(in_dim, out_dim)
        except Exception:
            # Fallback small convnet
            C, H, W = input_size
            self.backbone = nn.Sequential(
                nn.Conv2d(C, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.proj = nn.Linear(64, out_dim)

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        # Accept precomputed embedding (B, out_dim)
        if raw_input.ndim == 2 and raw_input.shape[1] == self.out_dim:
            emb = raw_input
        else:
            feat = self.backbone(raw_input)
            emb = self.proj(feat)
        return SensoryEmbedding(modality=self.modality, embedding=emb)
