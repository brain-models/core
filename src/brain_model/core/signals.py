"""
Shared signal types passed between subsystems.

Design note: these are the "wire formats" of the architecture. The central
research bet of this project is that *these interfaces*, not the internals
of any one subsystem, are the right level to standardize and iterate on.
Each dataclass below corresponds to one edge in docs/ARCHITECTURE.md's
block diagram.

Every signal is a torch.Tensor-backed dataclass so subsystems can be
swapped independently as long as they respect the shape/semantics
documented here. Shapes use a leading batch dimension `B` throughout.

CHANGING THESE TYPES
--------------------
Three tiers, cheapest first (full detail in CONTRIBUTING.md):

1. Additive -- a new field with a default. Old implementations ignore it,
   nothing breaks, no RFC. Reach for this first.
2. A variant -- a differently-named type in `brain_model/core/variants/`,
   coexisting with the canonical type here. This is the intended route for
   any conjecture that needs a genuinely different contract: existing
   architectures keep importing the canonical type and are untouched, and
   the two can be benchmarked against each other in the same repo.
3. Promotion -- a variant replaces a canonical type below. Breaking, so it
   needs an RFC, a SCHEMA_VERSION bump, and migration of every in-tree
   implementation in one PR. Deliberately the expensive path; it should be
   the ratification of a variant that already won on evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

# Bumped only on tier-3 promotions -- i.e. when a type below changes in a
# way that existing implementations cannot satisfy. Out-of-tree packages
# declare the version they were written against; see CONTRIBUTING.md and
# docs/interfaces/CHANGELOG.md.
SCHEMA_VERSION = 1


@dataclass
class SensoryEmbedding:
    """Output of a single sensory subsystem (vision, audio, touch, ...).

    Shape: (B, D_modality). Modalities are NOT combined here -- thalamic
    gating and neocortical fusion happen downstream. Keeping modalities
    separate this far into the pipeline is a deliberate choice: it lets
    each modality's encoder be benchmarked/replaced independently.
    """
    modality: str
    embedding: torch.Tensor
    timestamp: float = 0.0


@dataclass
class GatedSensoryState:
    """Output of the Thalamus: a filtered/weighted view over modalities.

    OPEN QUESTION: real thalamic gating is a mix of hard relay-nucleus
    routing and soft modulatory gain control. This type currently only
    supports soft gain (a weight per modality). A hard-routing variant
    would return a subset of `SensoryEmbedding` instead of weights -- worth
    an experiment comparing the two on a distraction/interference task.
    """
    modality_weights: dict[str, torch.Tensor]  # modality -> (B, 1) gain
    gated_embeddings: dict[str, torch.Tensor]  # modality -> (B, D_modality)


@dataclass
class SalienceTag:
    """Output of the Amygdala: fast, coarse valence/threat/reward estimate.

    Shape: value (B, 1) in roughly [-1, 1] (negative = aversive, positive =
    appetitive), arousal (B, 1) in [0, 1].

    This is an *annotation carried alongside* GatedSensoryState, never a
    replacement for it: the gated sensory stream reaches hippocampus and
    posterior cortex on its own path regardless of what the amygdala says.
    The tag is additive, and it acts by modulating other subsystems
    (thalamic gain, hippocampal encoding priority, neuromodulator levels)
    rather than by standing in for sensory content.

    Computed on a *fast path* directly from the gated sensory state,
    bypassing cortical processing -- LeDoux's "low road" (thalamus ->
    lateral amygdala). Note the low road is well supported in rodents and
    contested in humans (Pessoa & Adolphs 2010); treat the shallow fast
    path as a functional hypothesis, not settled anatomy.

    NAMING CAVEAT: "salience" is imprecise. What this actually encodes is
    core affect (valence x arousal). The salience *network* proper is
    anterior insula + dorsal ACC, and bottom-up attentional priority maps
    live in superior colliculus / pulvinar / LIP -- neither is this.
    """
    valence: torch.Tensor
    arousal: torch.Tensor


@dataclass
class NeuromodulatorState:
    """Global scalar broadcast signals consumed by every other subsystem.

    This is the least standard part of the architecture relative to
    mainstream ML -- most architectures have no first-class analog of a
    system-wide, content-free signal that changes *how* other modules
    learn or gate, rather than carrying content itself.

    dopamine: reward-prediction-error-like signal, (B, 1) in [-1, 1]
        -- VTA/SNc; basal-ganglia selection sharpness.
    norepinephrine: arousal/gain signal, (B, 1) in [0, 1]
        -- locus coeruleus; gain on prefrontal working-memory updates.
    acetylcholine: encoding-vs-retrieval balance signal, (B, 1) in [0, 1]
        -- basal forebrain / medial septum; high = favour encoding, low =
        favour retrieval (Hasselmo).
    serotonin: patience/discounting signal, (B, 1) in [0, 1]
        -- raphe nuclei. Not yet consumed by any subsystem; wiring it to a
        discount factor needs a temporally-extended task to be meaningful.

    The four channels follow Doya (2002)'s metalearning mapping: dopamine
    = TD error, acetylcholine = learning rate, norepinephrine = inverse
    temperature / gain, serotonin = discount factor.

    CAVEAT: "broadcast to all" is a first-order approximation. Real
    neuromodulatory projections are topographically organised and
    target-specific (distinct VTA and LC subpopulations carry different
    signals), the same transmitter has opposite effects through different
    receptors (D1 vs. D2 in the striatal direct/indirect pathways), and
    phasic (~100 ms) and tonic (minutes) dopamine are conflated into one
    scalar here.

    OPEN QUESTION: is a small fixed set of named scalars sufficient, or
    does the number/identity of independent global channels need to be
    learned rather than hand-specified?
    """
    dopamine: torch.Tensor
    norepinephrine: torch.Tensor
    acetylcholine: torch.Tensor
    serotonin: torch.Tensor

    @classmethod
    def neutral(cls, batch_size: int, device: torch.device | None = None) -> "NeuromodulatorState":
        """Baseline tonic state, for the first step before any RPE exists.

        Zero dopamine (no prediction error) and mid-range levels elsewhere,
        so consumers that scale a gain around 0.5 see no modulation.
        """
        zeros = torch.zeros(batch_size, 1, device=device)
        mid = torch.full((batch_size, 1), 0.5, device=device)
        return cls(dopamine=zeros, norepinephrine=mid, acetylcholine=mid, serotonin=mid)


@dataclass
class EpisodicRecall:
    """Output of the Hippocampus: retrieved past episodes for current state.

    keys/values follow a differentiable-memory convention: `retrieved`
    is already a weighted combination over stored episodes, `similarity`
    exposes the raw similarity scores for debugging/analysis.
    """
    retrieved: torch.Tensor  # (B, D_episode) weighted-combination readout
    similarity: torch.Tensor  # (B, K) similarity to top-K stored episodes


@dataclass
class WorldModelState:
    """Output of the Posterior Cortex: a predictive latent state of "the world".

    hidden: (B, D_world) the current latent state
    prediction: (B, D_world) predicted next-state latent (for self-supervised
        training and for feeding surprise/error signals back to amygdala /
        dopamine systems)
    """
    hidden: torch.Tensor
    prediction: Optional[torch.Tensor] = None


@dataclass
class WorkingMemoryState:
    """Output of the Prefrontal Cortex: maintained goal + context state.

    OPEN QUESTION: should capacity be architecturally bounded (e.g. a fixed
    small slot count, echoing ~4-7 item human working memory), or left
    unbounded and only implicitly regularized? `slots` is fixed-size here
    to make that constraint explicit and testable.

    OPEN QUESTION: `slots` currently holds WM content inside the prefrontal
    module. The competing account (Sreenivasan & D'Esposito 2019) is that
    WM *content* lives in posterior sensory cortex while prefrontal cortex
    carries only the control-side representation -- priority, task set,
    gating. An implementation that emitted only attention_control and kept
    no slots of its own would test that directly against this one.

    `affect_regulation` is the top-down emotion-regulation signal sent back
    to the Amygdala, standing in for the vmPFC -> intercalated cells ->
    central nucleus pathway that underlies extinction and deliberate
    reappraisal. It is consumed on the *next* step, since prefrontal cortex
    runs downstream of the amygdala within a step.
    """
    slots: torch.Tensor  # (B, N_slots, D_slot)
    goal: torch.Tensor  # (B, D_goal)
    attention_control: torch.Tensor  # (B, D_modality_signal) -> back to Thalamus
    affect_regulation: torch.Tensor  # (B, D_regulation) -> back to Amygdala


@dataclass
class ActionProposal:
    """A single candidate action, before basal-ganglia selection.

    Multiple proposals (e.g. from different PFC goals, or habitual vs.
    deliberative pathways) can compete; BasalGangliaSystem picks one.
    """
    action: torch.Tensor  # (B, D_action)
    value_estimate: torch.Tensor  # (B, 1) proposer's own value estimate
    source: str = "prefrontal"


@dataclass
class SelectedAction:
    """Output of the Basal Ganglia: the winning action + its value."""
    action: torch.Tensor  # (B, D_action)
    value: torch.Tensor  # (B, 1)
    selection_weights: torch.Tensor  # (B, N_proposals) softmax over competitors


@dataclass
class MotorCommand:
    """Output of Motor/execution layer: fine-grained actuator commands.

    The `command` tensor is the unified actuator vector. Downstream decoders
    may optionally treat a prefix of it as a speech-related subspace and the
    remainder as a separate non-speech motor command subspace.
    """
    command: torch.Tensor  # (B, D_actuator)
    speech: torch.Tensor | None = None
    non_speech: torch.Tensor | None = None

    @classmethod
    def from_command(cls, command: torch.Tensor, speech_dim: int | None = None) -> "MotorCommand":
        if speech_dim is None or speech_dim == 0:
            return cls(command=command)
        if speech_dim < 0 or speech_dim > command.shape[-1]:
            raise ValueError("speech_dim must be between 0 and the actuator command dimension")
        return cls(
            command=command,
            speech=command[..., :speech_dim],
            non_speech=command[..., speech_dim:],
        )

    @property
    def speech_command(self) -> torch.Tensor | None:
        return self.speech

    @property
    def body_command(self) -> torch.Tensor | None:
        return self.non_speech


@dataclass
class CerebellarCorrection:
    """Output of the Cerebellum: predicted error correction + timing.

    OPEN QUESTION: is a single cerebellum-like corrector sufficient across
    motor AND cognitive subsystems (as some cerebellar-cognitive theories
    suggest), or does each subsystem need its own local corrector module?
    This type is deliberately generic (not motor-specific) so it can be
    reused as a probe for that question.
    """
    correction: torch.Tensor  # (B, D) same dim as the thing being corrected
    predicted_error: torch.Tensor  # (B, 1)


@dataclass
class BroadcastState:
    """Output of the Global Workspace: a capacity-limited shared summary.

    Unlike every other signal here, this one is not an edge between two
    named subsystems -- any subsystem may write to it and any may read the
    broadcast. That is the whole claim of global workspace theory, and it
    is why a workspace-centric wiring is a genuinely different architecture
    rather than a variation on the feed-forward one (see
    brain_model/architectures/).

    workspace: (B, N_slots, D_common) the slot contents themselves
    broadcast: (B, D_common) pooled summary -- what consumers actually read
    contribution_weights: writer name -> (B, 1) share of workspace access
        won. Uniform in a bypass/ablation implementation; informative in a
        bottleneck one, where it shows which subsystems are competing
        successfully for access.

    OPEN QUESTION: is the capacity limit computationally necessary, or an
    interpretability convenience? `contribution_weights` exists partly to
    make that measurable rather than only arguable.
    """
    workspace: torch.Tensor
    broadcast: torch.Tensor
    contribution_weights: dict[str, torch.Tensor]
