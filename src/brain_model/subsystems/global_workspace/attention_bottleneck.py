"""
AttentionBottleneckWorkspace: a small set of workspace slots that attend
over all subsystem contributions, then broadcast a pooled summary back.

The bottleneck is the point. Slots are far fewer than contributors and
narrower than the concatenation of their outputs, so subsystems compete
for workspace access rather than all being read in full -- the
"ignition"/limited-capacity property that global workspace theory treats
as central, rendered as attention over a fixed slot budget.

Compare against BypassWorkspace (`bypass.py`) on any downstream task: if
performance does not differ, the bottleneck is doing no computational
work, which is the open question in the GlobalWorkspaceSystem docstring.

References (full entries in docs/ARCHITECTURE.md#references):
  Baars (1988) -- the original global workspace proposal.
  Dehaene, Kerszberg & Changeux (1998), PNAS 95:14529 -- limited-capacity
    workspace with ignition dynamics.
  Goyal et al. (2022), ICLR -- Coordination Among Neural Modules Through a
    Shared Global Workspace; the closest ML precedent for this module.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import GlobalWorkspaceSystem
from brain_model.core.signals import BroadcastState


class AttentionBottleneckWorkspace(GlobalWorkspaceSystem):
    def __init__(self, common_dim: int, num_slots: int = 4, num_heads: int = 4):
        super().__init__()
        self.common_dim = common_dim
        self.num_slots = num_slots
        self.slots = nn.Parameter(torch.randn(num_slots, common_dim) * 0.02)
        self.write_attn = nn.MultiheadAttention(
            embed_dim=common_dim, num_heads=num_heads, batch_first=True
        )

    def forward(self, contributions: dict[str, torch.Tensor]) -> BroadcastState:
        names = list(contributions.keys())
        # (B, N_contributors, D_common)
        stacked = torch.stack([contributions[n] for n in names], dim=1)
        b = stacked.shape[0]

        slots = self.slots.unsqueeze(0).expand(b, -1, -1)  # (B, N_slots, D)
        workspace, attn = self.write_attn(slots, stacked, stacked)

        # Averaged over slots: how much each contributor won workspace access.
        # (B, N_slots, N_contributors) -> (B, N_contributors)
        per_contributor = attn.mean(dim=1)
        contribution_weights = {
            n: per_contributor[:, i : i + 1] for i, n in enumerate(names)
        }

        return BroadcastState(
            workspace=workspace,
            broadcast=workspace.mean(dim=1),
            contribution_weights=contribution_weights,
        )
