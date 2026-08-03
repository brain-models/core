"""
Variant: prefrontal cortex carries control signals only, with no
working-memory content of its own.

The canonical WorkingMemoryState gives prefrontal cortex a `slots` tensor
holding maintained content. Sreenivasan & D'Esposito (2019) argue the
opposite: WM content is maintained in posterior sensory cortex, and
prefrontal cortex carries only the control-side representation --
priority, task set, gating. Those are not two implementations of one
contract, they disagree about where content lives, so they need different
types and different consumers.

This variant is the second horn. Nothing here changes the canonical types;
a brain built on this imports from here instead, and the two can be run on
the same benchmark.

Worked example for the variant mechanism -- see README.md in this folder.

Reference (full entry in docs/ARCHITECTURE.md#references):
  Sreenivasan & D'Esposito (2019), Nat. Rev. Neurosci. 20:466.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn

from brain_model.core.signals import (
    ActionProposal,
    NeuromodulatorState,
    WorldModelState,
)

VARIANT = {
    "name": "control_only_wm",
    "alternative_to": ["WorkingMemoryState", "PrefrontalSystem"],
    "conjecture": (
        "Working-memory content is maintained in posterior cortex, not "
        "prefrontal cortex; prefrontal cortex represents only control "
        "(priority, task set, gating). Sreenivasan & D'Esposito (2019)."
    ),
    "status": "proposed",
    "since_schema": 1,
    "decided_by": (
        "A delayed-match-to-sample task with a distractor during the delay. "
        "If content lives in posterior cortex, a brain built on this variant "
        "should degrade under distraction in step with posterior-cortex "
        "capacity, and be roughly insensitive to prefrontal width -- whereas "
        "the canonical slot-based brain should be the reverse. Report both "
        "sweeps, not just end accuracy."
    ),
    "used_by": [],
}


@dataclass
class ControlOnlyWorkingMemoryState:
    """Prefrontal output with no content slots.

    Differs from the canonical WorkingMemoryState by the *absence* of
    `slots`: there is deliberately nowhere here for maintained content to
    live. Everything else is control signalling, and `priority` is the new
    piece -- the top-down bias over posterior-cortex representations that
    does the maintenance work `slots` was doing.

    goal: (B, D_goal) as canonical
    attention_control: (B, D_modality_signal) -> back to Thalamus
    affect_regulation: (B, D_regulation) -> back to Amygdala
    priority: (B, D_world) multiplicative bias applied to the posterior
        cortex latent; this is where maintenance happens under this account
    """

    goal: torch.Tensor
    attention_control: torch.Tensor
    affect_regulation: torch.Tensor
    priority: torch.Tensor


class ControlOnlyPrefrontalSystem(ABC, nn.Module):
    """Prefrontal interface for the content-in-posterior-cortex account.

    Differs from the canonical PrefrontalSystem in one consequential way:
    `propose_actions` also takes the WorldModelState, because under this
    account the prefrontal state does not contain enough to generate an
    action on its own -- the content has to be read back out of posterior
    cortex. That extra argument is the whole conjecture, made mechanical.
    """

    @abstractmethod
    def forward(
        self,
        world_state: WorldModelState,
        goal_input: torch.Tensor | None,
        neuromodulators: NeuromodulatorState | None = None,
    ) -> ControlOnlyWorkingMemoryState:
        ...

    @abstractmethod
    def propose_actions(
        self,
        wm_state: ControlOnlyWorkingMemoryState,
        world_state: WorldModelState,
    ) -> list[ActionProposal]:
        ...
