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
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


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

    This is intentionally computed on a *fast path* directly from raw-ish
    sensory embeddings, bypassing full neocortical processing -- mirroring
    the amygdala's low road. See AmygdalaSystem docstring for the
    fast/slow-path research question.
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

    dopamine: reward-prediction-error-like signal, (B, 1)
    norepinephrine: arousal/gain signal, (B, 1)
    acetylcholine: encoding-vs-retrieval balance signal, (B, 1)
    serotonin: patience/discounting signal, (B, 1)

    OPEN QUESTION: is a small fixed set of named scalars sufficient, or
    does the number/identity of independent global channels need to be
    learned rather than hand-specified?
    """
    dopamine: torch.Tensor
    norepinephrine: torch.Tensor
    acetylcholine: torch.Tensor
    serotonin: torch.Tensor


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
    """Output of the Neocortex: a predictive latent state of "the world".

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
    """
    slots: torch.Tensor  # (B, N_slots, D_slot)
    goal: torch.Tensor  # (B, D_goal)
    attention_control: torch.Tensor  # (B, D_modality_signal) -> back to Thalamus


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
    """Output of Motor/execution layer: fine-grained actuator commands."""
    command: torch.Tensor  # (B, D_actuator)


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
    """Output of the Global Workspace: the single shared representation.

    OPEN QUESTION: is a broadcast bottleneck functionally necessary, or is
    it mainly a convenience for interpretability/debugging? One concrete
    test: ablate this module (let subsystems read each other directly)
    and measure whether task performance changes -- if not, the workspace
    may be doing more explanatory work for humans than computational work
    for the system.
    """
    content: torch.Tensor  # (B, D_workspace)
    source_weights: dict[str, torch.Tensor] = field(default_factory=dict)
