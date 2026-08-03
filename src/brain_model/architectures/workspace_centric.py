"""
WorkspaceCentricBrain: the same subsystems, wired through a
capacity-limited shared workspace instead of point to point.

The difference from FeedforwardLoopBrain is one edge, and it is the whole
claim. There, prefrontal cortex reads the posterior-cortex latent directly.
Here, posterior cortex, hippocampus, amygdala and thalamus all *write* to a
global workspace, and prefrontal cortex reads only the broadcast. Any
subsystem's contribution can therefore be crowded out by another competing
for the same limited access -- which is what global workspace theory says
should happen, and what a direct wire makes impossible.

That single change is what makes the bottleneck testable. Run this brain
with AttentionBottleneckWorkspace and again with BypassWorkspace (which
averages everything, no capacity limit, no parameters) on the same task. If
the two score the same, the bottleneck is an interpretability convenience,
not a computational necessity -- the open question in
GlobalWorkspaceSystem, settled by an A/B rather than by argument.

DIMENSION CONTRACT: the workspace's `common_dim` must equal the prefrontal
system's expected world dimension, since the broadcast is what prefrontal
cortex now receives in place of the posterior-cortex latent. The recipes in
brain_model/recipes.py set them equal; a mismatch surfaces as a shape error
in the prefrontal projection.

References (full entries in docs/ARCHITECTURE.md#references):
  Baars (1988); Dehaene, Kerszberg & Changeux (1998), PNAS 95:14529.
  Goyal et al. (2022), ICLR -- shared workspace as an inter-module
    coordination mechanism, the ML precedent for this wiring.
  VanRullen & Kanai (2021), Trends Neurosci. 44:692.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.brain import Brain
from brain_model.core.signals import (
    MotorCommand,
    NeuromodulatorState,
    SalienceTag,
    WorldModelState,
)

# Subsystems granted write access to the workspace. Deliberately a
# module-level constant rather than a parameter: who can write to the
# workspace is part of the architecture's claim, so changing it should be a
# visible diff on this file, not a config value someone passes in.
WORKSPACE_WRITERS = ("thalamus", "amygdala", "hippocampus", "posterior_cortex")


class WorkspaceCentricBrain(Brain):
    SCHEMA_VERSION = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.global_workspace is None:
            raise ValueError(
                "WorkspaceCentricBrain requires a global_workspace; that is "
                "the only thing distinguishing it from FeedforwardLoopBrain. "
                "Use BypassWorkspace for the no-bottleneck control condition."
            )

        # Each writer speaks its own dimensionality; the workspace contract
        # says the caller projects into common_dim. LazyLinear so the
        # architecture does not have to be told every subsystem's width --
        # in_features are inferred on the first step.
        common_dim = self.global_workspace.common_dim
        self.workspace_projections = nn.ModuleDict(
            {name: nn.LazyLinear(common_dim) for name in WORKSPACE_WRITERS}
        )

        # Same one-step-late signals as the feed-forward wiring: the lags are
        # a property of the loop topology, which this architecture shares.
        self._prev_attention_control: torch.Tensor | None = None
        self._prev_goal: torch.Tensor | None = None
        self._prev_value_estimate: torch.Tensor | None = None
        self._prev_salience: SalienceTag | None = None
        self._prev_regulation: torch.Tensor | None = None
        self._prev_neuromodulators: NeuromodulatorState | None = None
        self._last_broadcast: torch.Tensor | None = None

    def step(
        self,
        raw_inputs: dict[str, torch.Tensor],
        goal_input: torch.Tensor | None = None,
        feedback: torch.Tensor | None = None,
        reward: torch.Tensor | None = None,
    ) -> MotorCommand:
        """One pass, with the workspace mediating posterior -> prefrontal.

        Trunk:
            sensory -> thalamus -> {amygdala, hippocampus, posterior cortex}
            -> GLOBAL WORKSPACE -> prefrontal -> basal ganglia
            -> cerebellum -> motor

        Modulatory edges are identical to FeedforwardLoopBrain, so any
        difference measured between the two is attributable to the
        workspace and not to a second change smuggled in alongside it.
        """
        b = next(iter(raw_inputs.values())).shape[0]
        device = next(iter(raw_inputs.values())).device

        # 1-5: identical to the feed-forward trunk.
        embeddings = {
            name: system(raw_inputs[name])
            for name, system in self.sensory_systems.items()
            if name in raw_inputs
        }

        attention_control = self._prev_attention_control
        if attention_control is None:
            control_dim = self.thalamus.scorers[next(iter(embeddings))].in1_features  # type: ignore[attr-defined]
            attention_control = torch.zeros(b, control_dim, device=device)
        gated_state = self.thalamus(
            embeddings, attention_control, affective_bias=self._prev_salience
        )

        salience = self.amygdala(gated_state, regulation=self._prev_regulation)

        query = torch.cat(list(gated_state.gated_embeddings.values()), dim=-1)
        neuromodulators = self._prev_neuromodulators or NeuromodulatorState.neutral(b, device)
        recall = self.hippocampus(query, neuromodulators=neuromodulators)

        world_state = self.posterior_cortex(gated_state, recall)

        neuromodulators = self.neuromodulation(
            reward - self._prev_value_estimate
            if reward is not None and self._prev_value_estimate is not None
            else torch.zeros(b, 1, device=device),
            world_state,
            salience,
        )

        priority = (salience.arousal * neuromodulators.acetylcholine).clamp(0, 1)
        self.hippocampus.write(query.detach(), timestamp=0.0, priority=priority.detach())

        # 6. THE DIFFERENCE. Four subsystems write to the workspace and
        # compete for its limited capacity; prefrontal cortex sees only what
        # survives. The amygdala contributes its (valence, arousal) pair, so
        # affect competes for workspace access on the same terms as sensory
        # and mnemonic content rather than riding a private channel.
        contributions = {
            "thalamus": self.workspace_projections["thalamus"](query),
            "amygdala": self.workspace_projections["amygdala"](
                torch.cat([salience.valence, salience.arousal], dim=-1)
            ),
            "hippocampus": self.workspace_projections["hippocampus"](recall.retrieved),
            "posterior_cortex": self.workspace_projections["posterior_cortex"](
                world_state.hidden
            ),
        }
        broadcast_state = self.global_workspace(contributions)
        self._last_broadcast = broadcast_state

        # Prefrontal cortex reads the broadcast in place of the
        # posterior-cortex latent. The prediction field is carried through
        # unchanged: it is a training target, not something PFC consumes.
        workspace_view = WorldModelState(
            hidden=broadcast_state.broadcast, prediction=world_state.prediction
        )

        wm_state = self.prefrontal(
            workspace_view,
            goal_input if goal_input is not None else self._prev_goal,
            neuromodulators=neuromodulators,
        )

        proposals = self.prefrontal.propose_actions(wm_state)
        selected = self.basal_ganglia(proposals, neuromodulators)
        correction = self.cerebellum(selected.action, feedback)
        command = self.motor(selected, correction)

        self._prev_attention_control = wm_state.attention_control.detach()
        self._prev_goal = wm_state.goal.detach()
        self._prev_regulation = wm_state.affect_regulation.detach()
        self._prev_value_estimate = selected.value.detach()
        self._prev_salience = SalienceTag(
            valence=salience.valence.detach(), arousal=salience.arousal.detach()
        )
        self._prev_neuromodulators = NeuromodulatorState(
            dopamine=neuromodulators.dopamine.detach(),
            norepinephrine=neuromodulators.norepinephrine.detach(),
            acetylcholine=neuromodulators.acetylcholine.detach(),
            serotonin=neuromodulators.serotonin.detach(),
        )

        return command

    @property
    def last_broadcast(self):
        """The most recent BroadcastState, or None before the first step.

        Exposed because `contribution_weights` is the measurement this
        architecture exists to produce: which subsystems actually won
        workspace access, per step.
        """
        return self._last_broadcast

    def reset(self) -> None:
        self._prev_attention_control = None
        self._prev_goal = None
        self._prev_value_estimate = None
        self._prev_salience = None
        self._prev_regulation = None
        self._prev_neuromodulators = None
        self._last_broadcast = None
        if hasattr(self.posterior_cortex, "reset_state"):
            self.posterior_cortex.reset_state()  # type: ignore[attr-defined]
