"""
Amygdala: fast, coarse valence/arousal tagging on a low-latency path.

Reference implementation is deliberately shallow (1 hidden layer) relative
to Neocortex -- the point is asymmetric latency/depth vs. the "slow path",
not accuracy. See AmygdalaSystem docstring for the fast-path-only vs.
fast+slow-path open question.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import AmygdalaSystem
from mind_model.core.signals import GatedSensoryState, SalienceTag


class FastPathAmygdala(AmygdalaSystem):
    def __init__(self, total_gated_dim: int):
        super().__init__()
        # Deliberately shallow: 1 hidden layer, mirrors "low road" latency.
        self.net = nn.Sequential(nn.Linear(total_gated_dim, 32), nn.ReLU())
        self.valence_head = nn.Linear(32, 1)
        self.arousal_head = nn.Linear(32, 1)

    def forward(self, gated_state: GatedSensoryState) -> SalienceTag:
        combined = torch.cat(list(gated_state.gated_embeddings.values()), dim=-1)
        h = self.net(combined)
        return SalienceTag(
            valence=torch.tanh(self.valence_head(h)),
            arousal=torch.sigmoid(self.arousal_head(h)),
        )
