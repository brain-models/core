"""
ActorCriticBasalGanglia: a learned critic instead of trusting the proposer.

`SoftmaxCompetitionBasalGanglia` selects directly over each proposal's own
`value_estimate` -- it has no opinion of its own, only prefrontal's. Real
basal ganglia circuitry does not merely relay an upstream value signal: the
corticostriatal synapse is itself a site of dopamine-modulated plasticity,
meaning the striatum learns its own value function rather than passively
forwarding one (Joel, Niv & Ruppin 2002). This implementation adds that: a
critic estimates a state-value baseline `V(s)`, and selection is driven by
each proposal's *advantage* -- `value_estimate - V(s)` -- rather than its
raw value. `dopamine` still sets selection temperature exactly as in
SoftmaxCompetitionBasalGanglia (Frank 2005); what changes is what gets
divided by that temperature.

**Known limitation, stated plainly.** `BasalGangliaSystem.forward` takes
`(proposals, neuromodulators)` -- there is no separate world-state input at
this interface boundary (see interfaces.py). The critic therefore reads a
*proxy* for state: the mean of the proposals' own action vectors, which is
a reasonable stand-in since those actions are themselves conditioned on the
state by prefrontal, but it is not the state itself, and two different
states that happen to produce similar mean proposals would be indistinguishable
to this critic. Passing world_state directly would be a cleaner critic input,
but that is a schema change to a canonical interface (core/interfaces.py) --
a tier-3 promotion needing an RFC (see docs/rfcs/) -- so it is left as a
noted next step rather than done here.

References (full entries in docs/ARCHITECTURE.md#references):
  Joel, Niv & Ruppin (2002), Neural Networks 15:535 -- actor-critic models
    of the basal ganglia; the direct precedent for a locally-learned critic
    here instead of a purely relayed value.
  Frank (2005), J. Cogn. Neurosci. 17:51 -- dopamine shifting the
    exploit/explore balance via selection temperature; unchanged here.
  Sutton & Barto (2018), 2nd ed. -- the actor-critic formalism generally,
    and the advantage (value minus a baseline) as the standard way to
    reduce variance in what a policy is scored against.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import BasalGangliaSystem
from brain_model.core.signals import ActionProposal, NeuromodulatorState, SelectedAction


class ActorCriticBasalGanglia(BasalGangliaSystem):
    def __init__(
        self,
        action_dim: int,
        hidden_dim: int = 64,
        min_temperature: float = 0.1,
        max_temperature: float = 2.0,
    ):
        super().__init__()
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        # V(s), estimated from the pooled proposal actions -- see the
        # "known limitation" note above on why this is a proxy, not the
        # actual world state.
        self.critic = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        self._last_baseline: torch.Tensor | None = None  # exposed for inspection only

    def forward(
        self, proposals: list[ActionProposal], neuromodulators: NeuromodulatorState
    ) -> SelectedAction:
        values = torch.cat([p.value_estimate for p in proposals], dim=-1)  # (B, N)
        actions = torch.stack([p.action for p in proposals], dim=1)        # (B, N, D)

        state_proxy = actions.mean(dim=1)         # (B, D) -- order/count invariant
        baseline = self.critic(state_proxy)        # (B, 1) -- the critic's V(s)
        self._last_baseline = baseline.detach()
        advantage = values - baseline               # (B, N) -- locally computed, not imported

        dopamine = neuromodulators.dopamine.clamp(-1, 1)
        temperature = self.max_temperature - (dopamine + 1) / 2 * (
            self.max_temperature - self.min_temperature
        )
        weights = torch.softmax(advantage / temperature, dim=-1)

        selected_action = torch.einsum("bn,bnd->bd", weights, actions)
        # Reported value is still the raw proposer value, not the advantage:
        # SelectedAction.value documents "the winning action + its value",
        # and an advantage can be negative, which would misrepresent what
        # this field means to every downstream reader.
        selected_value = (weights * values).sum(dim=-1, keepdim=True)

        return SelectedAction(
            action=selected_action, value=selected_value, selection_weights=weights
        )
