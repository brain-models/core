"""
BypassWorkspace: the ablation. Averages all contributions with no
capacity limit, no competition, and no learned parameters.

Exists to be the control condition for AttentionBottleneckWorkspace. If a
brain wired through this performs as well as one wired through the
bottleneck, then the bottleneck is an interpretability convenience rather
than a computational necessity -- the open question in
GlobalWorkspaceSystem, and one of the few in this repo that a single
clean A/B can actually settle.

Deliberately parameter-free, so that a bottleneck-vs-bypass comparison is
not confounded by a difference in parameter count.
"""
from __future__ import annotations

import torch

from brain_model.core.interfaces import GlobalWorkspaceSystem
from brain_model.core.signals import BroadcastState


class BypassWorkspace(GlobalWorkspaceSystem):
    def __init__(self, common_dim: int):
        super().__init__()
        self.common_dim = common_dim
        self.num_slots = 1

    def forward(self, contributions: dict[str, torch.Tensor]) -> BroadcastState:
        names = list(contributions.keys())
        stacked = torch.stack([contributions[n] for n in names], dim=1)  # (B, N, D)
        pooled = stacked.mean(dim=1)  # (B, D)
        b, n = stacked.shape[0], stacked.shape[1]

        # Uniform by construction: nothing competes for access here.
        uniform = torch.full((b, 1), 1.0 / n, device=stacked.device)
        return BroadcastState(
            workspace=pooled.unsqueeze(1),
            broadcast=pooled,
            contribution_weights={n_: uniform for n_ in names},
        )
