"""
MindModel: orchestrates all subsystems into one end-to-end system,
matching the block diagram in docs/ARCHITECTURE.md.

This class is deliberately "dumb" -- it only wires interfaces together in
the order the block diagram specifies. All actual computation and all
research conjectures live in the individual subsystem implementations
(mind_model/subsystems/) and the interfaces they satisfy
(mind_model/core/interfaces.py). Swapping any one subsystem for an
alternative implementation should never require changing this file.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import (
    AmygdalaSystem,
    BasalGangliaSystem,
    CerebellumSystem,
    GlobalWorkspaceSystem,
    HippocampusSystem,
    MotorSystem,
    NeocortexSystem,
    NeuromodulationSystem,
    PrefrontalSystem,
    SensorySubsystem,
    ThalamusSystem,
)
from mind_model.core.signals import MotorCommand


class MindModel(nn.Module):
    def __init__(
        self,
        sensory_systems: dict[str, SensorySubsystem],
        thalamus: ThalamusSystem,
        amygdala: AmygdalaSystem,
        neuromodulation: NeuromodulationSystem,
        hippocampus: HippocampusSystem,
        neocortex: NeocortexSystem,
        prefrontal: PrefrontalSystem,
        basal_ganglia: BasalGangliaSystem,
        cerebellum: CerebellumSystem,
        motor: MotorSystem,
        global_workspace: GlobalWorkspaceSystem | None = None,
    ):
        super().__init__()
        self.sensory_systems = nn.ModuleDict(sensory_systems)
        self.thalamus = thalamus
        self.amygdala = amygdala
        self.neuromodulation = neuromodulation
        self.hippocampus = hippocampus
        self.neocortex = neocortex
        self.prefrontal = prefrontal
        self.basal_ganglia = basal_ganglia
        self.cerebellum = cerebellum
        self.motor = motor
        self.global_workspace = global_workspace  # optional, see ablation note
        # Lazily-created per-source projections so each subsystem's native
        # dimension can be mapped into the workspace's common_dim without
        # every subsystem needing to agree on a shared dimension upfront.
        self._workspace_projections = nn.ModuleDict()

        self._prev_attention_control: torch.Tensor | None = None
        self._prev_goal: torch.Tensor | None = None
        self._prev_value_estimate: torch.Tensor | None = None

    def step(
        self,
        raw_inputs: dict[str, torch.Tensor],
        goal_input: torch.Tensor | None = None,
        feedback: torch.Tensor | None = None,
        reward: torch.Tensor | None = None,
    ) -> MotorCommand:
        """One full pass through the system, following the block diagram:

        sensory -> thalamus -> {amygdala, neocortex} -> hippocampus (recall)
        -> neocortex -> prefrontal -> basal ganglia -> cerebellum -> motor
        neuromodulation reads global state and feeds back into basal ganglia.
        """
        b = next(iter(raw_inputs.values())).shape[0]
        device = next(iter(raw_inputs.values())).device

        # 1. Sensory encoding (independent per modality)
        embeddings = {
            name: system(raw_inputs[name])
            for name, system in self.sensory_systems.items()
            if name in raw_inputs
        }

        # 2. Thalamic gating (attention control from previous PFC step, or neutral)
        attention_control = self._prev_attention_control
        if attention_control is None:
            control_dim = self.thalamus.scorers[next(iter(embeddings))].in1_features  # type: ignore[attr-defined]
            attention_control = torch.zeros(b, control_dim, device=device)
        gated_state = self.thalamus(embeddings, attention_control)

        # 3. Fast path: amygdala salience tagging directly off gated sensory state
        salience = self.amygdala(gated_state)

        # 4. Hippocampal recall keyed off current gated sensory state
        query = torch.cat(list(gated_state.gated_embeddings.values()), dim=-1)
        recall = self.hippocampus(query)

        # 5. Neocortical world-model update (fuses sensory + recall)
        world_state = self.neocortex(gated_state, recall)

        # 6. Write this experience to hippocampus for future recall/replay
        self.hippocampus.write(query.detach(), timestamp=0.0)

        # 7. Neuromodulation: global broadcast scalars from RPE + world + salience
        rpe = (
            reward - self._prev_value_estimate
            if reward is not None and self._prev_value_estimate is not None
            else torch.zeros(b, 1, device=device)
        )
        neuromodulators = self.neuromodulation(rpe, world_state, salience)

        # 8. Prefrontal: update working memory/goal, emit attention control
        wm_state = self.prefrontal(world_state, goal_input if goal_input is not None else self._prev_goal)
        self._prev_attention_control = wm_state.attention_control.detach()
        self._prev_goal = wm_state.goal.detach()

        # 9. Action proposals -> basal ganglia selection (dopamine-modulated)
        proposals = self.prefrontal.propose_actions(wm_state)
        selected = self.basal_ganglia(proposals, neuromodulators)
        self._prev_value_estimate = selected.value.detach()

        # 10. Cerebellar correction (predictive-only if no feedback yet)
        correction = self.cerebellum(selected.action, feedback)

        # 11. Motor output
        command = self.motor(selected, correction)

        # 12. (Optional) Global workspace broadcast -- available for logging /
        # downstream consumers; not required for the control loop above.
        if self.global_workspace is not None:
            raw_contributions = {
                "neocortex": world_state.hidden,
                "hippocampus": recall.retrieved,
                "prefrontal": wm_state.goal,
            }
            common_dim = self.global_workspace.common_dim
            projected = {}
            for name, tensor in raw_contributions.items():
                if name not in self._workspace_projections:
                    self._workspace_projections[name] = nn.Linear(
                        tensor.shape[-1], common_dim, device=tensor.device
                    )
                projected[name] = self._workspace_projections[name](tensor)
            _ = self.global_workspace(projected)

        return command

    def reset(self) -> None:
        """Clear recurrent/episodic state between independent episodes."""
        self._prev_attention_control = None
        self._prev_goal = None
        self._prev_value_estimate = None
        if hasattr(self.neocortex, "reset_state"):
            self.neocortex.reset_state()  # type: ignore[attr-defined]
