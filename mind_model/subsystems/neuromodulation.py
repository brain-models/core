"""
Neuromodulatory systems: global scalar broadcast signals.

Reference implementation computes 4 named scalars from reward-prediction
error, world-model surprise, and amygdalar salience. See
NeuromodulatorState docstring for the fixed-set-of-scalars-vs-learned-
number-of-channels open question -- LearnedChannelNeuromodulation below is
a stub for the alternative.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import NeuromodulationSystem
from mind_model.core.signals import NeuromodulatorState, SalienceTag, WorldModelState


class NamedScalarNeuromodulation(NeuromodulationSystem):
    def __init__(self, world_dim: int):
        super().__init__()
        # Small per-channel heads; each consumes RPE + world surprise + salience.
        in_dim = 1 + world_dim + 2  # rpe, world_state.hidden, valence, arousal
        self.dopamine_head = nn.Linear(in_dim, 1)
        self.norepinephrine_head = nn.Linear(in_dim, 1)
        self.acetylcholine_head = nn.Linear(in_dim, 1)
        self.serotonin_head = nn.Linear(in_dim, 1)

    def forward(
        self,
        reward_prediction_error: torch.Tensor,
        world_state: WorldModelState,
        salience: SalienceTag,
    ) -> NeuromodulatorState:
        combined = torch.cat(
            [reward_prediction_error, world_state.hidden, salience.valence, salience.arousal],
            dim=-1,
        )
        return NeuromodulatorState(
            dopamine=torch.tanh(self.dopamine_head(combined)),
            norepinephrine=torch.sigmoid(self.norepinephrine_head(combined)),
            acetylcholine=torch.sigmoid(self.acetylcholine_head(combined)),
            serotonin=torch.sigmoid(self.serotonin_head(combined)),
        )


class LearnedChannelNeuromodulation(NeuromodulationSystem):
    """STUB: learn the *number* of independent global channels rather than
    hand-fixing 4 named ones. Left unimplemented -- a good research PR.
    """

    def __init__(self, world_dim: int, max_channels: int = 8):
        super().__init__()
        raise NotImplementedError(
            "Explore e.g. a sparsity-regularized bank of up to max_channels "
            "global scalars and see how many the model actually uses."
        )
