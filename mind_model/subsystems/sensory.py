"""
Reference sensory encoders. Each is a thin wrapper producing a fixed-size
embedding for one modality -- swap freely as long as SensoryEmbedding shape
contract is respected.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import SensorySubsystem
from mind_model.core.signals import SensoryEmbedding


class MLPVisionEncoder(SensorySubsystem):
    """Placeholder-simple vision encoder: flatten + MLP.

    Swap for a ViT/ConvNet backbone for real workloads; kept minimal here
    so the reference pipeline runs without external model weights.
    """

    modality = "visual"

    def __init__(self, input_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embed_dim),
        )

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        return SensoryEmbedding(modality=self.modality, embedding=self.net(raw_input))


class MLPAudioEncoder(SensorySubsystem):
    """Placeholder audio encoder. Swap for a wav2vec-style model."""

    modality = "auditory"

    def __init__(self, input_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embed_dim),
        )

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        return SensoryEmbedding(modality=self.modality, embedding=self.net(raw_input))


class MLPSomatosensoryEncoder(SensorySubsystem):
    """Placeholder touch/proprioception encoder."""

    modality = "somatosensory"

    def __init__(self, input_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, embed_dim),
        )

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        return SensoryEmbedding(modality=self.modality, embedding=self.net(raw_input))
