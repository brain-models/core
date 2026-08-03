"""
Basal ganglia: action selection among competing proposals via learned
value, modulated by dopamine (reward-prediction-error-like signal).

Reference implementation: softmax competition over proposer value
estimates, with dopamine controlling selection temperature (higher
dopamine -> sharper/more exploitative selection; lower -> flatter/more
exploratory) -- a direct, simple stand-in for dopaminergic modulation of
action-selection sharpness in the real basal ganglia.

References (full entries in docs/ARCHITECTURE.md#references):
  Redgrave, Prescott & Gurney (1999), Neuroscience 89:1009 -- the basal
    ganglia framed as a generic action-selection mechanism.
  Frank (2005), J. Cogn. Neurosci. 17:51 -- dopamine shifting the
    exploit/explore balance of Go/NoGo selection; the precedent for
    dopamine-as-temperature below.
  Sutton & Barto (2018), 2nd ed. -- softmax/Boltzmann action selection and
    the temperature parameter.
"""
from __future__ import annotations

import torch

from brain_model.core.interfaces import BasalGangliaSystem
from brain_model.core.signals import ActionProposal, NeuromodulatorState, SelectedAction


class SoftmaxCompetitionBasalGanglia(BasalGangliaSystem):
    def __init__(self, min_temperature: float = 0.1, max_temperature: float = 2.0):
        super().__init__()
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature

    def forward(
        self, proposals: list[ActionProposal], neuromodulators: NeuromodulatorState
    ) -> SelectedAction:
        values = torch.cat([p.value_estimate for p in proposals], dim=-1)  # (B, N)
        # dopamine in [-1, 1] -> temperature in [max, min] (higher DA = sharper)
        dopamine = neuromodulators.dopamine.clamp(-1, 1)
        temperature = self.max_temperature - (dopamine + 1) / 2 * (
            self.max_temperature - self.min_temperature
        )
        weights = torch.softmax(values / temperature, dim=-1)  # (B, N)

        actions = torch.stack([p.action for p in proposals], dim=1)  # (B, N, D)
        selected_action = torch.einsum("bn,bnd->bd", weights, actions)
        selected_value = (weights * values).sum(dim=-1, keepdim=True)

        return SelectedAction(
            action=selected_action, value=selected_value, selection_weights=weights
        )
