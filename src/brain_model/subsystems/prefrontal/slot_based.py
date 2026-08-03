"""
Prefrontal cortex: working memory, goal maintenance, planning; emits
top-down attention control fed back to the Thalamus.

Reference implementation: a fixed number of working-memory "slots" updated
via cross-attention from the world-model state, echoing bounded human
working-memory capacity (see WorkingMemoryState open question). Action
proposals are produced by a small MLP head per slot, letting different
slots represent competing candidate goals/actions.

Norepinephrine scales the slot update (locus-coeruleus gain), and the
module emits an affect_regulation signal back to the amygdala.

References (full entries in docs/ARCHITECTURE.md#references):
  Miller & Cohen (2001), Annu. Rev. Neurosci. 24:167 -- PFC as goal
    maintenance issuing top-down bias, the basis for the attention-control
    output fed back to the Thalamus.
  O'Reilly & Frank (2006), Neural Comput. 18:283 -- gated working-memory
    slots learned jointly with basal-ganglia-style selection.
  Cowan (2001), Behav. Brain Sci. 24:87 -- the ~4-item capacity estimate
    behind using a small fixed slot count rather than unbounded memory.
  Aston-Jones & Cohen (2005), Annu. Rev. Neurosci. 28:403 -- adaptive gain
    theory; the basis for norepinephrine-as-gain below.
  Sreenivasan & D'Esposito (2019), Nat. Rev. Neurosci. 20:466 -- the case
    that working-memory content lives in posterior cortex while prefrontal
    cortex carries control; the rival to this slot-based implementation.
  Ochsner & Gross (2005), Trends Cogn. Sci. 9:242 -- prefrontal
    reappraisal of affective responses; the affect_regulation output.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import PrefrontalSystem
from brain_model.core.signals import (
    ActionProposal,
    NeuromodulatorState,
    WorkingMemoryState,
    WorldModelState,
)


class SlotBasedPrefrontal(PrefrontalSystem):
    def __init__(
        self,
        world_dim: int,
        goal_dim: int,
        slot_dim: int = 64,
        num_slots: int = 6,  # cf. ~4-7 item human WM capacity; deliberately small
        action_dim: int = 32,
        attention_control_dim: int = 32,
        regulation_dim: int = 16,
        norepinephrine_gain: float = 0.5,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.norepinephrine_gain = norepinephrine_gain
        self.slots = nn.Parameter(torch.randn(num_slots, slot_dim) * 0.02)
        self.update_attn = nn.MultiheadAttention(
            embed_dim=slot_dim, num_heads=4, batch_first=True
        )
        self.world_proj = nn.Linear(world_dim, slot_dim)
        self.goal_proj = nn.Linear(goal_dim, slot_dim)
        self.goal_out = nn.Linear(slot_dim * num_slots, goal_dim)
        self.attention_control_head = nn.Linear(slot_dim * num_slots, attention_control_dim)
        self.regulation_head = nn.Linear(slot_dim * num_slots, regulation_dim)
        self.action_heads = nn.ModuleList(
            [nn.Linear(slot_dim, action_dim) for _ in range(num_slots)]
        )
        self.value_heads = nn.ModuleList(
            [nn.Linear(slot_dim, 1) for _ in range(num_slots)]
        )

    def forward(
        self,
        world_state: WorldModelState,
        goal_input: torch.Tensor | None,
        neuromodulators: NeuromodulatorState | None = None,
    ) -> WorkingMemoryState:
        b = world_state.hidden.shape[0]
        world_kv = self.world_proj(world_state.hidden).unsqueeze(1)  # (B, 1, D)
        slots_q = self.slots.unsqueeze(0).expand(b, -1, -1)  # (B, N, D)
        updated_slots, _ = self.update_attn(slots_q, world_kv, world_kv)

        if neuromodulators is not None:
            # Locus-coeruleus gain: norepinephrine in [0, 1] scales how
            # strongly new world state displaces the maintained slots.
            # Centred on 0.5, so neutral tone leaves the update unchanged.
            gain = 1.0 + self.norepinephrine_gain * (
                neuromodulators.norepinephrine - 0.5
            ) * 2.0
            updated_slots = updated_slots * gain.unsqueeze(1)

        if goal_input is not None:
            goal_bias = self.goal_proj(goal_input).unsqueeze(1)
            updated_slots = updated_slots + goal_bias

        flat = updated_slots.reshape(b, -1)
        goal = self.goal_out(flat)
        attention_control = self.attention_control_head(flat)
        affect_regulation = self.regulation_head(flat)
        self._last_slots = updated_slots  # cached for propose_actions
        return WorkingMemoryState(
            slots=updated_slots,
            goal=goal,
            attention_control=attention_control,
            affect_regulation=affect_regulation,
        )

    def propose_actions(self, wm_state: WorkingMemoryState) -> list[ActionProposal]:
        proposals = []
        for i in range(self.num_slots):
            slot = wm_state.slots[:, i, :]
            proposals.append(
                ActionProposal(
                    action=self.action_heads[i](slot),
                    value_estimate=self.value_heads[i](slot),
                    source=f"prefrontal_slot_{i}",
                )
            )
        return proposals
