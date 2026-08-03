"""
Posterior cortex: slow, statistical world-model learning over consolidated
experience (gated sensory state fused with hippocampal recall).

Covers occipital, temporal and parietal association cortex -- perceptual
hierarchies, semantic knowledge, the world model. Named "posterior" rather
than "neocortex" because prefrontal cortex is neocortex too; see
PosteriorCortexSystem for why that distinction matters here.

Reference implementation: a GRU-based recurrent world model with a linear
next-state prediction head. Swap for a JEPA-style latent world model or a
larger transformer for real workloads -- the fusion + recurrence interface
is what's fixed here, not the specific architecture.

References (full entries in docs/ARCHITECTURE.md#references):
  Cho et al. (2014), EMNLP -- the GRU used below.
  Ha & Schmidhuber (2018), NeurIPS -- recurrent latent world model driving
    a policy; the closest precedent for this module's shape.
  Hafner et al. (2023), arXiv:2301.04104 (DreamerV3) -- a stronger drop-in
    replacement for the recurrent core.
  LeCun (2022), OpenReview BZ5a1r-kVsf; Assran et al. (2023), CVPR
    (I-JEPA) -- the JEPA-style latent world model this is a placeholder for.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import PosteriorCortexSystem
from brain_model.core.signals import GatedSensoryState, EpisodicRecall, WorldModelState


class GRUWorldModel(PosteriorCortexSystem):
    def __init__(self, sensory_dim: int, episode_dim: int, world_dim: int = 256):
        super().__init__()
        self.fusion = nn.Linear(sensory_dim + episode_dim, world_dim)
        self.gru_cell = nn.GRUCell(world_dim, world_dim)
        self.predictor = nn.Linear(world_dim, world_dim)
        self.world_dim = world_dim
        self._hidden: torch.Tensor | None = None

    def forward(
        self, gated_state: GatedSensoryState, recall: EpisodicRecall
    ) -> WorldModelState:
        sensory = torch.cat(list(gated_state.gated_embeddings.values()), dim=-1)
        fused = torch.relu(self.fusion(torch.cat([sensory, recall.retrieved], dim=-1)))
        b = fused.shape[0]
        if self._hidden is None or self._hidden.shape[0] != b:
            self._hidden = torch.zeros(b, self.world_dim, device=fused.device)
        self._hidden = self.gru_cell(fused, self._hidden)
        prediction = self.predictor(self._hidden)
        return WorldModelState(hidden=self._hidden, prediction=prediction)

    def reset_state(self) -> None:
        self._hidden = None
