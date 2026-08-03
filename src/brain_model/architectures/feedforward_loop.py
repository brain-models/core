"""
FeedforwardLoopBrain: the reference wiring, matching the block diagram in
docs/ARCHITECTURE.md.

Subsystems talk point to point along a single feed-forward trunk, with a
handful of modulatory edges closing the loop one step late. Nothing
mediates between them, so this wiring takes no global workspace at all --
pass `global_workspace=None`. Compare WorkspaceCentricBrain, which routes
prefrontal input through the workspace and so makes the bottleneck
load-bearing; running the two on one task is how the
is-the-bottleneck-necessary question gets answered rather than argued.

This class is deliberately "dumb" -- it only wires interfaces together in
the order the block diagram specifies. All conjectures about *subsystems*
live in brain_model/subsystems/; the conjecture in this file is the wiring
itself. Swapping any one subsystem for an alternative implementation
should never require changing it.
"""
from __future__ import annotations

import torch

from brain_model.brain import Brain
from brain_model.core.signals import MotorCommand, NeuromodulatorState, SalienceTag


class FeedforwardLoopBrain(Brain):
    SCHEMA_VERSION = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Signals consumed one step late, because their producer runs
        # downstream of their consumer within a step. See step() for why
        # each lag is defensible rather than merely convenient.
        self._prev_attention_control: torch.Tensor | None = None
        self._prev_goal: torch.Tensor | None = None
        self._prev_value_estimate: torch.Tensor | None = None
        self._prev_salience: SalienceTag | None = None
        self._prev_regulation: torch.Tensor | None = None
        self._prev_neuromodulators: NeuromodulatorState | None = None

    def step(
        self,
        raw_inputs: dict[str, torch.Tensor],
        goal_input: torch.Tensor | None = None,
        feedback: torch.Tensor | None = None,
        reward: torch.Tensor | None = None,
    ) -> MotorCommand:
        """One full pass through the system, following the block diagram.

        Feed-forward trunk:
            sensory -> thalamus -> {amygdala, hippocampus, posterior cortex}
            -> prefrontal -> basal ganglia -> cerebellum -> motor

        Modulatory edges, all of which are actually wired here rather than
        only drawn in the diagram:
            amygdala   -> thalamus     (affective gain bias, next step)
            amygdala   -> hippocampus  (encoding priority on write)
            prefrontal -> amygdala     (regulation gate, next step)
            prefrontal -> thalamus     (attention control, next step)
            neuromodulation -> hippocampus (ACh), prefrontal (NE),
                               basal ganglia (dopamine)

        Three signals are read one step late -- attention control, the
        affective bias, and the regulation gate -- because their producer
        sits downstream of their consumer in the trunk. That is a real
        property of the loop, not a workaround: cortex biases the thalamus
        for the *next* sample, it cannot bias the one already in flight.
        """
        b = next(iter(raw_inputs.values())).shape[0]
        device = next(iter(raw_inputs.values())).device

        # 1. Sensory encoding (independent per modality)
        embeddings = {
            name: system(raw_inputs[name])
            for name, system in self.sensory_systems.items()
            if name in raw_inputs
        }

        # 2. Thalamic gating: top-down attention control from the previous
        # PFC step, biased by the previous step's affective tag (amygdala ->
        # TRN), so a threatening stream gets gain even when attention is
        # pointed elsewhere.
        attention_control = self._prev_attention_control
        if attention_control is None:
            control_dim = self.thalamus.scorers[next(iter(embeddings))].in1_features  # type: ignore[attr-defined]
            attention_control = torch.zeros(b, control_dim, device=device)
        gated_state = self.thalamus(
            embeddings, attention_control, affective_bias=self._prev_salience
        )

        # 3. Fast path: amygdala tags the gated sensory state, under whatever
        # top-down regulation PFC asserted last step. The tag annotates the
        # sensory stream -- it does not gate or replace it, and steps 4-5
        # below read `gated_state` directly regardless of what it says.
        salience = self.amygdala(gated_state, regulation=self._prev_regulation)

        # 4. Hippocampal recall keyed off current gated sensory state.
        # Acetylcholine (previous step's tone -- neuromodulator levels move
        # slowly relative to one sensory sweep) sets encoding vs. retrieval.
        query = torch.cat(list(gated_state.gated_embeddings.values()), dim=-1)
        neuromodulators = self._prev_neuromodulators or NeuromodulatorState.neutral(b, device)
        recall = self.hippocampus(query, neuromodulators=neuromodulators)

        # 5. Posterior-cortex world-model update (fuses sensory + recall)
        world_state = self.posterior_cortex(gated_state, recall)

        # 6. Neuromodulation: global scalars from RPE + world state + affect
        rpe = (
            reward - self._prev_value_estimate
            if reward is not None and self._prev_value_estimate is not None
            else torch.zeros(b, 1, device=device)
        )
        neuromodulators = self.neuromodulation(rpe, world_state, salience)

        # 7. Write this experience to hippocampus. Encoding priority comes
        # from amygdalar arousal and acetylcholine -- emotionally arousing
        # experiences are encoded more strongly (McGaugh).
        priority = (salience.arousal * neuromodulators.acetylcholine).clamp(0, 1)
        self.hippocampus.write(query.detach(), timestamp=0.0, priority=priority.detach())

        # 8. Prefrontal: update working memory/goal under norepinephrine
        # gain, emit attention control and the affect-regulation signal
        wm_state = self.prefrontal(
            world_state,
            goal_input if goal_input is not None else self._prev_goal,
            neuromodulators=neuromodulators,
        )

        # 9. Action proposals -> basal ganglia selection (dopamine-modulated)
        proposals = self.prefrontal.propose_actions(wm_state)
        selected = self.basal_ganglia(proposals, neuromodulators)

        # 10. Cerebellar correction (predictive-only if no feedback yet)
        correction = self.cerebellum(selected.action, feedback)

        # 11. Motor output
        command = self.motor(selected, correction)

        # Carry the loop-closing signals into the next step.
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

    def reset(self) -> None:
        """Clear recurrent/episodic state between independent episodes."""
        self._prev_attention_control = None
        self._prev_goal = None
        self._prev_value_estimate = None
        self._prev_salience = None
        self._prev_regulation = None
        self._prev_neuromodulators = None
        if hasattr(self.posterior_cortex, "reset_state"):
            self.posterior_cortex.reset_state()  # type: ignore[attr-defined]
