"""
DINOv2FrozenEncoder: frozen, pretrained self-supervised ViT features.

Every vision encoder elsewhere in this package (`MLPVisionEncoder`,
`VGGCNNEncoder`, `SimpleViT`) is trained from scratch on whatever tiny
synthetic dataset the benchmark builds -- fine for a plumbing test, but at
stage-3 scale the vision encoder is not what the experiment is about. What
matters is whether the *brain* (hippocampus, world model, basal ganglia,
cerebellum) does something useful with good visual features; confounding
that with "can a from-scratch ViT even learn to see" would make a negative
result ambiguous. DINOv2 (Oquab et al. 2023) is frozen for exactly the
reason stage 1's ASR decoder and audio encoder are frozen -- see
`pipeline_test_dummy/README.md`'s "What's frozen and why" -- except here
the frozen apparatus sits at the *input*, not the output: only the small
trainable `readout` projection separates the frozen backbone from the rest
of the brain, so nothing downstream can be credited for having learned to
see.

The backbone is loaded via `torch.hub`, not bundled as a dependency, so
importing this module never requires it -- `backbone=` accepts an
already-constructed module (e.g. a stub) for testing without a network
call, or for injecting a locally cached checkpoint.

References (full entries in docs/ARCHITECTURE.md#references):
  Oquab et al. (2023), arXiv:2304.07193 (DINOv2) -- the frozen backbone.
  Caron et al. (2021), ICCV (DINO) -- the self-distillation objective
    DINOv2 builds on; the reason these features transfer without labels.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import SensorySubsystem
from brain_model.core.signals import SensoryEmbedding

# CLS-token width per variant -- fixed by the pretrained checkpoint, not a
# knob. ViT-S/14 is the default: ~22M frozen parameters, the smallest DINOv2
# release, chosen so the frozen apparatus does not dwarf the trainable brain
# it sits in front of.
DINOV2_FEATURE_DIMS = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
}


class DINOv2FrozenEncoder(SensorySubsystem):
    """Frozen DINOv2 ViT + a small trainable linear readout to `out_dim`."""

    modality = "visual"

    def __init__(
        self,
        out_dim: int,
        variant: str = "dinov2_vits14",
        backbone: nn.Module | None = None,
    ):
        super().__init__()
        if variant not in DINOV2_FEATURE_DIMS:
            raise ValueError(f"unknown DINOv2 variant {variant!r}, expected one of "
                              f"{list(DINOV2_FEATURE_DIMS)}")
        if backbone is None:
            # Deferred: only hit when nobody has already provided a backbone
            # (e.g. a test stub), so importing this module never requires
            # network access or the `torch.hub` cache to exist.
            # skip_validation=True: without it, torch.hub calls GitHub's API
            # to check whether this repo is a fork before it will even look
            # at the release assets -- a metadata call, unrelated to the
            # actual weights (served from dl.fbaipublicfiles.com), but one
            # that hit a 403 rate limit in this dev environment. Skipping it
            # does not skip any verification of the weights themselves.
            backbone = torch.hub.load("facebookresearch/dinov2", variant, skip_validation=True)
        self.backbone = backbone
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        feat_dim = DINOV2_FEATURE_DIMS[variant]
        self.readout = nn.Linear(feat_dim, out_dim)

    def forward(self, x: torch.Tensor) -> SensoryEmbedding:
        with torch.no_grad():
            feats = self.backbone(x)  # (B, feat_dim), CLS-pooled by the DINOv2 forward
        emb = self.readout(feats)
        return SensoryEmbedding(modality=self.modality, embedding=emb)

    def train(self, mode: bool = True) -> "DINOv2FrozenEncoder":
        """Keep the backbone in eval() regardless of the outer module's mode.

        Without this, `model.train()` on the parent brain would flip the
        backbone's BatchNorm/dropout behaviour even though it never trains
        -- the same class of bug stage 1 was written to avoid by calling
        `.eval()` once and never again relying on the caller to preserve it.
        """
        super().train(mode)
        self.backbone.eval()
        return self
