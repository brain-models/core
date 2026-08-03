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

Changing an interface follows the same three tiers as changing a signal --
additive, variant, or promotion. See the header of `signals.py`. An
interface whose contract genuinely differs belongs in
`brain_model/core/variants/` under its own name, not as a breaking edit
here: that way existing architectures keep working and the two contracts
can be compared side by side.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from brain_model.core.signals import (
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

    in:  dict[modality -> SensoryEmbedding], attention_control (B, D),
         affective_bias (previous step's SalienceTag, or None)
    out: GatedSensoryState

    `affective_bias` carries the amygdala -> thalamus/TRN projection: an
    affectively tagged stream gets gain even when top-down attention is
    pointed elsewhere, which is why threat cuts through inattention. It is
    the *previous* step's tag, since the amygdala reads this module's
    output within a step.
    """

    @abstractmethod
    def forward(
        self,
        embeddings: dict[str, SensoryEmbedding],
        attention_control: torch.Tensor,
        affective_bias: SalienceTag | None = None,
    ) -> GatedSensoryState:
        ...


class AmygdalaSystem(ABC, nn.Module):
    """Fast, coarse valence/arousal tagging on the low-latency path.

    in:  GatedSensoryState, regulation (B, D_regulation) or None
    out: SalienceTag, an annotation carried *alongside* the gated sensory
         state rather than replacing it (see SalienceTag)

    `regulation` is the previous step's prefrontal affect_regulation
    signal, standing in for vmPFC -> intercalated cells -> central nucleus
    inhibition (extinction, reappraisal). Implementations should treat it
    as suppressive only: top-down control dampens an affective response,
    it does not manufacture one.

    OPEN QUESTION (see SalienceTag): should this consume raw-ish gated
    sensory embeddings only (a true "low road" bypassing cortex), or also
    full WorldModelState once available? Reference implementations should
    be benchmarked on reaction-latency-to-threat tasks under both wirings.
    """

    @abstractmethod
    def forward(
        self,
        gated_state: GatedSensoryState,
        regulation: torch.Tensor | None = None,
    ) -> SalienceTag:
        ...


class NeuromodulationSystem(ABC, nn.Module):
    """Computes global scalar broadcast signals from system-wide error/state.

    in:  reward_prediction_error (B, 1), current WorldModelState, SalienceTag
    out: NeuromodulatorState

    The output is genuinely broadcast: MindModel.step passes it to the
    hippocampus (acetylcholine gates encoding vs. retrieval), the
    prefrontal cortex (norepinephrine as update gain) and the basal
    ganglia (dopamine as selection temperature). A subsystem may ignore
    it, but nothing here is wired one-way to a single consumer.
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
    def forward(
        self,
        query_state: torch.Tensor,
        neuromodulators: NeuromodulatorState | None = None,
    ) -> EpisodicRecall:
        """Retrieve episodes similar to `query_state`, shape (B, D_query).

        `neuromodulators` is the previous step's state -- retrieval happens
        before this step's neuromodulator levels can be computed, which is
        defensible given that neuromodulator tone is slow relative to a
        single sensory sweep. Acetylcholine sets the encoding/retrieval
        balance: high ACh suppresses recurrent retrieval in favour of
        feedforward encoding (Hasselmo). None means neutral tone.
        """
        ...

    @abstractmethod
    def write(
        self,
        episode: torch.Tensor,
        timestamp: float,
        priority: torch.Tensor | float = 1.0,
    ) -> None:
        """Store a new episode, shape (D_episode,) or (B, D_episode).

        `priority` in [0, 1] is the encoding strength, driven by amygdalar
        arousal and acetylcholine -- the amygdala -> hippocampus projection
        behind emotional memory enhancement (McGaugh). Scalar, or (B, 1)
        for a per-item priority.
        """
        ...

    @abstractmethod
    def replay(self, batch_size: int) -> torch.Tensor:
        """Sample a batch of past episodes for offline consolidation."""
        ...


class PosteriorCortexSystem(ABC, nn.Module):
    """Slow statistical world-model learning over consolidated experience.

    in:  gated sensory state, episodic recall (consolidated experience)
    out: WorldModelState (current latent + next-state prediction)

    Named "posterior" rather than "neocortex" deliberately: prefrontal
    cortex *is* neocortex, so a NeocortexSystem sitting beside a
    PrefrontalSystem would be a whole/part confusion. The split this
    architecture actually wants is posterior/association cortex
    (occipital, temporal, parietal -- perceptual hierarchies, semantic
    knowledge, the world model) versus prefrontal cortex (goals, task set,
    control).
    """

    @abstractmethod
    def forward(
        self, gated_state: GatedSensoryState, recall: EpisodicRecall
    ) -> WorldModelState:
        ...


class PrefrontalSystem(ABC, nn.Module):
    """Working memory, goal maintenance, planning; emits top-down attention.

    in:  WorldModelState, current goal signal (B, D_goal) or None to persist,
         NeuromodulatorState (norepinephrine as update gain) or None
    out: WorkingMemoryState (includes attention_control fed back to
         Thalamus and affect_regulation fed back to Amygdala)

    Prefrontal cortex is not one thing: dlPFC (BA 9/46) for working-memory
    maintenance and top-down attention, vlPFC for inhibition and retrieval
    selection, OFC/vmPFC for value and affect regulation, ACC for conflict
    and effort. This single interface collapses all of them; splitting it
    is a live design question, not a settled choice.
    """

    @abstractmethod
    def forward(
        self,
        world_state: WorldModelState,
        goal_input: torch.Tensor | None,
        neuromodulators: NeuromodulatorState | None = None,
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
    """Capacity-limited shared workspace that any subsystem can write to and
    any subsystem can read from.

    in:  dict[writer name -> (B, common_dim)] contributions, already
         projected into the workspace's common dimension by the caller
    out: BroadcastState

    `common_dim` is part of the contract: the architecture is responsible
    for projecting each writer's native dimensionality into it, so that
    workspace implementations stay agnostic to who is writing.

    This interface is unusual in that whether it is on the critical path is
    itself the architecture's choice: the feed-forward wiring can run
    without a workspace at all, while a workspace-centric wiring routes
    prefrontal input through it.

    OPEN QUESTION: is the capacity bottleneck computationally necessary or
    an interpretability convenience? BypassWorkspace is the parameter-free
    control condition for exactly that comparison.
    """

    common_dim: int

    @abstractmethod
    def forward(self, contributions: dict[str, torch.Tensor]) -> BroadcastState:
        ...
