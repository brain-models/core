"""
Abstract interfaces for every subsystem in the architecture.

Each ABC below defines ONLY the interface (inputs/outputs/shapes via the
types in `signals.py`), not an implementation. The bet of this repo is
that fixing these interfaces is more valuable, and more durable, than any
one reference implementation -- implementations should be swappable as
neuroscience understanding and ML methods both improve.

Every subsystem is a torch.nn.Module so reference implementations can be
trained end-to-end or independently, per the per-subsystem benchmark idea
in benchmarks/README.md.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from mind_model.core.signals import (
    ActionProposal,
    BroadcastState,
    CerebellarCorrection,
    EpisodicRecall,
    GatedSensoryState,
    MotorCommand,
    NeuromodulatorState,
    SalienceTag,
    SelectedAction,
    SensoryEmbedding,
    WorkingMemoryState,
    WorldModelState,
)


class SensorySubsystem(ABC, nn.Module):
    """Encodes one raw modality into a fixed-size embedding.

    Reference candidates: ViT/ConvNet (vision), wav2vec-style (audio),
    patch-based encoders (somatosensory / generic timeseries).
    """

    modality: str

    @abstractmethod
    def forward(self, raw_input: torch.Tensor) -> SensoryEmbedding:
        ...


class ThalamusSystem(ABC, nn.Module):
    """Gates/routes sensory embeddings based on top-down attention control.

    in:  dict[modality -> SensoryEmbedding], attention_control (B, D)
    out: GatedSensoryState
    """

    @abstractmethod
    def forward(
        self,
        embeddings: dict[str, SensoryEmbedding],
        attention_control: torch.Tensor,
    ) -> GatedSensoryState:
        ...


class AmygdalaSystem(ABC, nn.Module):
    """Fast, coarse valence/arousal tagging on the low-latency path.

    OPEN QUESTION (see SalienceTag): should this consume raw-ish gated
    sensory embeddings only (a true "low road" bypassing neocortex), or
    also full WorldModelState once available? Reference implementations
    should be benchmarked on reaction-latency-to-threat tasks under both
    wirings.
    """

    @abstractmethod
    def forward(self, gated_state: GatedSensoryState) -> SalienceTag:
        ...


class NeuromodulationSystem(ABC, nn.Module):
    """Computes global scalar broadcast signals from system-wide error/state.

    in:  reward_prediction_error (B, 1), current WorldModelState, SalienceTag
    out: NeuromodulatorState, broadcast to every other subsystem
    """

    @abstractmethod
    def forward(
        self,
        reward_prediction_error: torch.Tensor,
        world_state: WorldModelState,
        salience: SalienceTag,
    ) -> NeuromodulatorState:
        ...


class HippocampusSystem(ABC, nn.Module):
    """Fast episodic encoding, indexing, and retrieval; supports replay.

    `write` is a separate method from `forward` (retrieval) because
    encoding and retrieval are believed to be temporally and
    computationally distinct operations (encode during experience,
    replay during rest/offline phases) -- keeping them separate methods
    makes that distinction testable rather than assumed away.
    """

    @abstractmethod
    def forward(self, query_state: torch.Tensor) -> EpisodicRecall:
        """Retrieve episodes similar to `query_state`, shape (B, D_query)."""
        ...

    @abstractmethod
    def write(self, episode: torch.Tensor, timestamp: float) -> None:
        """Store a new episode, shape (D_episode,) or (B, D_episode)."""
        ...

    @abstractmethod
    def replay(self, batch_size: int) -> torch.Tensor:
        """Sample a batch of past episodes for offline consolidation."""
        ...


class NeocortexSystem(ABC, nn.Module):
    """Slow statistical world-model learning over consolidated experience.

    in:  gated sensory state, episodic recall (consolidated experience)
    out: WorldModelState (current latent + next-state prediction)
    """

    @abstractmethod
    def forward(
        self, gated_state: GatedSensoryState, recall: EpisodicRecall
    ) -> WorldModelState:
        ...


class PrefrontalSystem(ABC, nn.Module):
    """Working memory, goal maintenance, planning; emits top-down attention.

    in:  WorldModelState, current goal signal (B, D_goal) or None to persist
    out: WorkingMemoryState (includes attention_control fed back to Thalamus)
    """

    @abstractmethod
    def forward(
        self, world_state: WorldModelState, goal_input: torch.Tensor | None
    ) -> WorkingMemoryState:
        ...

    @abstractmethod
    def propose_actions(self, wm_state: WorkingMemoryState) -> list[ActionProposal]:
        """Emit one or more competing action proposals for BasalGanglia."""
        ...


class BasalGangliaSystem(ABC, nn.Module):
    """Selects one action among competing proposals via learned value.

    in:  list[ActionProposal], NeuromodulatorState (dopamine modulates
         selection sharpness / exploration)
    out: SelectedAction
    """

    @abstractmethod
    def forward(
        self, proposals: list[ActionProposal], neuromodulators: NeuromodulatorState
    ) -> SelectedAction:
        ...


class CerebellumSystem(ABC, nn.Module):
    """Forward-model based error correction and timing refinement.

    in:  efference copy of intended action/output (B, D), actual feedback
         (B, D) if available else None (predictive-only mode)
    out: CerebellarCorrection

    Generic over "what" is being corrected -- see CerebellarCorrection
    docstring for the single-corrector-vs-many open question.
    """

    @abstractmethod
    def forward(
        self, efference_copy: torch.Tensor, feedback: torch.Tensor | None
    ) -> CerebellarCorrection:
        ...


class MotorSystem(ABC, nn.Module):
    """Converts a selected action + cerebellar correction into commands.

    in:  SelectedAction, CerebellarCorrection
    out: MotorCommand
    """

    @abstractmethod
    def forward(
        self, selected: SelectedAction, correction: CerebellarCorrection
    ) -> MotorCommand:
        ...


class GlobalWorkspaceSystem(ABC, nn.Module):
    """Integrates competing subsystem outputs into one broadcast state.

    in:  dict[subsystem_name -> torch.Tensor] (each already projected to a
         common dimension by its source subsystem)
    out: BroadcastState, re-broadcast to all subsystems as shared context

    See BroadcastState docstring for the necessity-vs-convenience open
    question -- this module should be easy to ablate (bypass entirely,
    feeding raw concatenation instead) for that experiment.
    """

    @abstractmethod
    def forward(self, contributions: dict[str, torch.Tensor]) -> BroadcastState:
        ...
