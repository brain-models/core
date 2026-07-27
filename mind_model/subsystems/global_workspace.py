"""
Global workspace: integrates competing subsystem outputs into one shared
broadcast representation available system-wide.

Reference implementation: an attention-based bottleneck over per-subsystem
contributions, each already projected to a common dimension by its source.
See BroadcastState docstring for the necessity-vs-convenience open
question -- BypassWorkspace below implements the ablation (raw
concatenation, no bottleneck) for that experiment.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import GlobalWorkspaceSystem
from mind_model.core.signals import BroadcastState


class AttentionBottleneckWorkspace(GlobalWorkspaceSystem):
    def __init__(self, common_dim: int, workspace_dim: int = 128):
        super().__init__()
        self.common_dim = common_dim
        self.query = nn.Parameter(torch.randn(1, common_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=common_dim, num_heads=4, batch_first=True
        )
        self.out_proj = nn.Linear(common_dim, workspace_dim)

    def forward(self, contributions: dict[str, torch.Tensor]) -> BroadcastState:
        names = list(contributions.keys())
        kv = torch.stack([contributions[n] for n in names], dim=1)  # (B, S, D)
        b = kv.shape[0]
        q = self.query.unsqueeze(0).expand(b, 1, -1)  # (B, 1, D)
        attended, weights = self.attn(q, kv, kv)  # weights: (B, 1, S)
        content = self.out_proj(attended.squeeze(1))
        source_weights = {n: weights[:, 0, i] for i, n in enumerate(names)}
        return BroadcastState(content=content, source_weights=source_weights)


class BypassWorkspace(GlobalWorkspaceSystem):
    """Ablation: no bottleneck, just concatenation + linear projection.
    Use to test whether the attention bottleneck in
    AttentionBottleneckWorkspace does real computational work or is mainly
    an interpretability convenience (see BroadcastState open question).
    """

    def __init__(self, common_dim: int, num_sources: int, workspace_dim: int = 128):
        super().__init__()
        self.out_proj = nn.Linear(common_dim * num_sources, workspace_dim)

    def forward(self, contributions: dict[str, torch.Tensor]) -> BroadcastState:
        names = list(contributions.keys())
        flat = torch.cat([contributions[n] for n in names], dim=-1)
        content = self.out_proj(flat)
        return BroadcastState(content=content, source_weights={})
