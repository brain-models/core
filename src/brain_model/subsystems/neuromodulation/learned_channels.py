"""
LearnedChannelNeuromodulation: STUB. Learn the *number* of independent
global broadcast channels rather than hand-fixing four named ones -- the
open question in NeuromodulatorState.

Left unimplemented deliberately: a good research PR. One approach is a
sparsity-regularized bank of up to `max_channels` global scalars, then
measuring how many the model actually uses.

Note this variant cannot emit a NeuromodulatorState, whose four fields are
named and fixed. Implementing it properly means introducing a signal
variant (see brain_model/core/variants/) rather than bending the canonical
type -- which is itself part of the experiment.

References (full entries in docs/ARCHITECTURE.md#references):
  Doya (2002), Neural Networks 15:495 -- the four-named-scalar mapping this
    is the counterproposal to.
"""
from __future__ import annotations

import torch

from brain_model.core.interfaces import NeuromodulationSystem
from brain_model.core.signals import NeuromodulatorState, SalienceTag, WorldModelState


class LearnedChannelNeuromodulation(NeuromodulationSystem):
    def __init__(self, world_dim: int, max_channels: int = 8):
        super().__init__()
        raise NotImplementedError(
            "Explore e.g. a sparsity-regularized bank of up to max_channels "
            "global scalars and see how many the model actually uses."
        )

    def forward(
        self,
        reward_prediction_error: torch.Tensor,
        world_state: WorldModelState,
        salience: SalienceTag,
    ) -> NeuromodulatorState:
        raise NotImplementedError
