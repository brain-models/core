"""
NamedScalarNeuromodulation: four named global scalars (dopamine,
norepinephrine, acetylcholine, serotonin) computed from reward-prediction
error, world-model state, and amygdalar salience.

The fixed-set half of the open question in NeuromodulatorState; see
`learned_channels.py` for the learned-channel-count alternative.

References (full entries in docs/ARCHITECTURE.md#references):
  Schultz, Dayan & Montague (1997), Science 275:1593 -- dopamine as a
    reward-prediction-error signal.
  Doya (2002), Neural Networks 15:495 -- neuromodulators as global scalars
    setting learning/selection metaparameters; the basis for the named
    fixed-scalar design here.
  Yu & Dayan (2005), Neuron 46:681 -- acetylcholine/norepinephrine as
    expected vs. unexpected uncertainty signals.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import NeuromodulationSystem
from brain_model.core.signals import NeuromodulatorState, SalienceTag, WorldModelState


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
