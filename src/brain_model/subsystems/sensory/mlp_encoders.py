"""
Reference sensory encoders. Each is a thin wrapper producing a fixed-size
embedding for one modality -- swap freely as long as SensoryEmbedding shape
contract is respected.

References (full entries in docs/ARCHITECTURE.md#references):
  Dosovitskiy et al. (2021), ICLR (ViT) -- the intended vision backbone.
  Baevski et al. (2020), NeurIPS (wav2vec 2.0) -- the intended audio
    backbone.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import SensorySubsystem
from brain_model.core.signals import SensoryEmbedding


class MLPVisionEncoder(SensorySubsystem):
    """Placeholder-simple vision encoder: flatten + MLP.

    Swap for a ViT/ConvNet backbone for real workloads; kept minimal here
    so the reference pipeline runs without external model weights.
    """

    modality = "visual"

    def __init__(self, input_dim: int | tuple = 64, embed_dim: int = 128):
        """If `input_dim` is an int, treat inputs as flattened vectors.

        If `input_dim` is a tuple `(C, H, W)`, build a small convnet that
        accepts image tensors of shape `(B, C, H, W)` and projects to
        `embed_dim`.
        """
        super().__init__()
        self.embed_dim = embed_dim
        if isinstance(input_dim, tuple):
            C, H, W = input_dim
            # Small convnet -> global avgpool -> linear
            self.net = nn.Sequential(
                nn.Conv2d(C, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(64, embed_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Linear(256, embed_dim),
            )

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        # Accept either precomputed embedding (B, E) or raw input.
        if raw_input.ndim == 2 and raw_input.shape[1] == self.embed_dim:
            emb = raw_input
        else:
            emb = self.net(raw_input)
        return SensoryEmbedding(modality=self.modality, embedding=emb)


class MLPAudioEncoder(SensorySubsystem):
    """Placeholder audio encoder. Swap for a wav2vec-style model."""

    modality = "auditory"

    def __init__(self, input_dim: int | None = 512, embed_dim: int = 128):
        """`input_dim` is the waveform length (S) or None if inputs will
        be precomputed features. Builds a small 1D conv encoder for raw
        waveforms.
        """
        super().__init__()
        self.embed_dim = embed_dim
        if isinstance(input_dim, int):
            self.net = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(32, embed_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, embed_dim),
            )

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        # Accept (B, S) waveform or (B, E) precomputed features
        if raw_input.ndim == 2 and raw_input.shape[1] == self.embed_dim:
            emb = raw_input
        else:
            # waveform expected (B, S) -> conv1d expects (B, C_in, S)
            if raw_input.ndim == 2:
                x = raw_input.unsqueeze(1)
            else:
                x = raw_input
            emb = self.net(x)
        return SensoryEmbedding(modality=self.modality, embedding=emb)


class MLPSomatosensoryEncoder(SensorySubsystem):
    """Placeholder touch/proprioception encoder."""

    modality = "somatosensory"

    def __init__(self, input_dim: int | tuple = 16, embed_dim: int = 128):
        """`input_dim` can be an int (flattened), a tuple (N_sensors, T)
        indicating a short time-series per sensor, or a tactile spec of the
        form ("tactile", (H, W)) for taxel/grid inputs.
        """
        super().__init__()
        self.embed_dim = embed_dim
        # time-series per-sensor: (N, T)
        if isinstance(input_dim, tuple) and not (
            isinstance(input_dim[0], str) and input_dim[0] == "tactile"
        ):
            N, T = input_dim
            # 1D conv across time with sensors as channels
            self.net = nn.Sequential(
                nn.Conv1d(N, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(32, embed_dim),
            )
        # tactile grid: ('tactile', (H, W))
        elif isinstance(input_dim, tuple) and isinstance(input_dim[0], str) and input_dim[0] == "tactile":
            _, (H, W) = input_dim
            # small 2D conv net for tactile images
            self.net = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(32, embed_dim),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, embed_dim),
            )

    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        # Accept (B, N, T), (B, H, W) tactile images, or (B, E)
        if raw_input.ndim == 2 and raw_input.shape[1] == self.embed_dim:
            emb = raw_input
        else:
            if raw_input.ndim == 3:
                # Could be (B, N, T) or (B, H, W). We assume (B, N, T) when
                # the third dimension is small; otherwise treat as (B, H, W)
                if raw_input.shape[2] <= 32:
                    # (B, N, T)
                    x = raw_input
                    emb = self.net(x)
                else:
                    # (B, H, W) tactile image
                    x = raw_input.unsqueeze(1)  # (B, 1, H, W)
                    emb = self.net(x)
            elif raw_input.ndim == 4:
                # (B, 1, H, W) tactile
                emb = self.net(raw_input)
            else:
                emb = self.net(raw_input)
        return SensoryEmbedding(modality=self.modality, embedding=emb)
