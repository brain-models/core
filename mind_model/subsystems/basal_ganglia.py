"""
Basal ganglia: action selection among competing proposals via learned
value, modulated by dopamine (reward-prediction-error-like signal).

Reference implementation: softmax competition over proposer value
estimates, with dopamine controlling selection temperature (higher
dopamine -> sharper/more exploitative selection; lower -> flatter/more
exploratory) -- a direct, simple stand-in for dopaminergic modulation of
action-selection sharpness in the real basal ganglia.
"""
from __future__ import annotations

import torch

from mind_model.core.interfaces import BasalGangliaSystem
from mind_model.core.signals import ActionProposal, NeuromodulatorState, SelectedAction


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
