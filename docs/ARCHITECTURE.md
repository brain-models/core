# Architecture

## Thesis

Modern large language models are "neuro-inspired" only at the vocabulary
level (the word *neuron*), not as a systems architecture. There is no
analog, in a standard transformer, of a thalamus, hippocampus, cerebellum,
basal ganglia, or the narrow, typed interfaces between them. The brain is
not one homogeneous computation -- it's a set of specialized,
evolutionarily-patched-together subsystems talking through fairly
constrained channels.

This repo proposes an end-to-end, open, modular system, decomposed along
those lines: each subsystem is (a) named after and loosely mapped to a
real brain structure, (b) given an explicit, versionable interface
(inputs/outputs, defined in `mind_model/core/signals.py` and
`mind_model/core/interfaces.py`), and (c) initially filled in with
whatever current ML architecture best approximates that function --
a placeholder, swappable as neuroscience and ML both improve.

**The central bet: the interfaces, not the internals of any one
subsystem, are the right level to standardize and iterate on.** Fix the
boundaries; let implementations compete and evolve independently.

An open design fork worth stating explicitly rather than resolving: should
decomposition be **anthropomorphic-first** (mirror known brain structures
even where the ML mapping is imperfect, betting that brain-derived
modularity carries information about what's good decomposition), or
**functional-first** (decompose by function, e.g. episodic memory / fast
control-loop correction, and only afterward ask what it resembles
neuroscientifically)? This repo currently leans anthropomorphic-first for
concreteness, but treats that as a hypothesis, not a commitment.

## Block diagram (data flow)

```mermaid
flowchart TB
    subgraph Sensory["Sensory Subsystems"]
        VIS[Visual]
        AUD[Auditory]
        SOM[Somatosensory]
    end

    THAL[Thalamus<br/>gating/routing]
    AMYG[Amygdala<br/>fast salience tagging]
    HIPPO[Hippocampus<br/>episodic memory]
    NEO[Neocortex<br/>world model]
    NEURO[Neuromodulation<br/>global scalars]
    PFC[Prefrontal Cortex<br/>working memory + goals]
    BG[Basal Ganglia<br/>action selection]
    CB[Cerebellum<br/>error correction]
    MOTOR[Motor / Execution]
    GW[Global Workspace<br/>broadcast integration]

    VIS --> THAL
    AUD --> THAL
    SOM --> THAL

    THAL -->|gated sensory state| AMYG
    THAL -->|gated sensory state| HIPPO
    THAL -->|gated sensory state| NEO

    HIPPO -->|episodic recall| NEO
    NEO -->|world model state| PFC
    NEO -.->|write experience| HIPPO

    AMYG -->|salience tag| NEURO
    NEO -->|world model state| NEURO
    NEURO -->|dopamine, NE, ACh, 5-HT<br/>broadcast to all| BG
    NEURO -.->|broadcast| PFC
    NEURO -.->|broadcast| HIPPO

    PFC -->|attention control| THAL
    PFC -->|action proposals| BG
    BG -->|selected action| CB
    CB -->|correction| MOTOR
    BG -->|selected action| MOTOR

    NEO -.-> GW
    HIPPO -.-> GW
    PFC -.-> GW

    style NEURO fill:#4a2020,stroke:#f66
    style GW fill:#202a4a,stroke:#69f
```

Dotted edges are broadcast/side-channel signals (neuromodulation, global
workspace); solid edges are the main feed-forward control loop.

## Class diagram

```mermaid
classDiagram
    class SensorySubsystem {
        <<abstract>>
        +modality: str
        +forward(raw_input) SensoryEmbedding
    }
    class ThalamusSystem {
        <<abstract>>
        +forward(embeddings, attention_control) GatedSensoryState
    }
    class AmygdalaSystem {
        <<abstract>>
        +forward(gated_state) SalienceTag
    }
    class NeuromodulationSystem {
        <<abstract>>
        +forward(rpe, world_state, salience) NeuromodulatorState
    }
    class HippocampusSystem {
        <<abstract>>
        +forward(query_state) EpisodicRecall
        +write(episode, timestamp)
        +replay(batch_size) Tensor
    }
    class NeocortexSystem {
        <<abstract>>
        +forward(gated_state, recall) WorldModelState
    }
    class PrefrontalSystem {
        <<abstract>>
        +forward(world_state, goal_input) WorkingMemoryState
        +propose_actions(wm_state) List~ActionProposal~
    }
    class BasalGangliaSystem {
        <<abstract>>
        +forward(proposals, neuromodulators) SelectedAction
    }
    class CerebellumSystem {
        <<abstract>>
        +forward(efference_copy, feedback) CerebellarCorrection
    }
    class MotorSystem {
        <<abstract>>
        +forward(selected, correction) MotorCommand
    }
    class GlobalWorkspaceSystem {
        <<abstract>>
        +forward(contributions) BroadcastState
    }

    class MindModel {
        +sensory_systems: ModuleDict
        +thalamus: ThalamusSystem
        +amygdala: AmygdalaSystem
        +neuromodulation: NeuromodulationSystem
        +hippocampus: HippocampusSystem
        +neocortex: NeocortexSystem
        +prefrontal: PrefrontalSystem
        +basal_ganglia: BasalGangliaSystem
        +cerebellum: CerebellumSystem
        +motor: MotorSystem
        +global_workspace: GlobalWorkspaceSystem
        +step(raw_inputs, goal_input, feedback, reward) MotorCommand
        +reset()
    }

    MindModel o-- SensorySubsystem
    MindModel o-- ThalamusSystem
    MindModel o-- AmygdalaSystem
    MindModel o-- NeuromodulationSystem
    MindModel o-- HippocampusSystem
    MindModel o-- NeocortexSystem
    MindModel o-- PrefrontalSystem
    MindModel o-- BasalGangliaSystem
    MindModel o-- CerebellumSystem
    MindModel o-- MotorSystem
    MindModel o-- GlobalWorkspaceSystem

    SensorySubsystem <|.. MLPVisionEncoder
    SensorySubsystem <|.. MLPAudioEncoder
    SensorySubsystem <|.. MLPSomatosensoryEncoder
    ThalamusSystem <|.. SoftGainThalamus
    ThalamusSystem <|.. HardRoutingThalamus
    AmygdalaSystem <|.. FastPathAmygdala
    NeuromodulationSystem <|.. NamedScalarNeuromodulation
    NeuromodulationSystem <|.. LearnedChannelNeuromodulation
    HippocampusSystem <|.. RingBufferHippocampus
    NeocortexSystem <|.. GRUWorldModel
    PrefrontalSystem <|.. SlotBasedPrefrontal
    BasalGangliaSystem <|.. SoftmaxCompetitionBasalGanglia
    CerebellumSystem <|.. ForwardModelCerebellum
    MotorSystem <|.. LinearMotorSystem
    GlobalWorkspaceSystem <|.. AttentionBottleneckWorkspace
    GlobalWorkspaceSystem <|.. BypassWorkspace
```

## Component table: function, interface, implementation, open question

| Subsystem | Function | Interface in | Interface out | Reference implementation | Open research question |
|---|---|---|---|---|---|
| Sensory (visual/auditory/somatosensory) | Encode raw modality input | raw tensor | `SensoryEmbedding` | `MLPVisionEncoder`, `MLPAudioEncoder`, `MLPSomatosensoryEncoder` (swap for ViT/wav2vec) | Right embedding granularity; frozen vs. co-trained encoders? |
| Thalamus | Gate/route sensory streams | embeddings + attention control | `GatedSensoryState` | `SoftGainThalamus` (soft gain); `HardRoutingThalamus` (stub) | Hard routing vs. soft gain -- which generalizes better under distraction? |
| Amygdala | Fast coarse valence/arousal tagging | `GatedSensoryState` | `SalienceTag` | `FastPathAmygdala` (shallow net) | Fast-path-only vs. fast+slow dual path? |
| Neuromodulation | Global broadcast scalars | RPE, world state, salience | `NeuromodulatorState` | `NamedScalarNeuromodulation` (4 fixed scalars); `LearnedChannelNeuromodulation` (stub) | Fixed named channels vs. learned channel count? |
| Hippocampus | Episodic memory, replay | query state / episode to write | `EpisodicRecall` | `RingBufferHippocampus` (cosine-sim soft retrieval) | Prioritized vs. uniform replay? |
| Neocortex | Statistical world model | gated state + recall | `WorldModelState` | `GRUWorldModel` (swap for JEPA/transformer) | Single world model serving all consumers, or per-consumer read heads? |
| Prefrontal cortex | Working memory, goals, planning | world state + goal | `WorkingMemoryState`, action proposals | `SlotBasedPrefrontal` (fixed slots) | Bounded (human-like) vs. unbounded working memory capacity? |
| Basal ganglia | Action selection | proposals + neuromodulators | `SelectedAction` | `SoftmaxCompetitionBasalGanglia` (dopamine-modulated temperature) | Scalar value competition vs. richer multi-objective selection? |
| Cerebellum | Error correction, timing | efference copy + feedback | `CerebellarCorrection` | `ForwardModelCerebellum` | One shared corrector vs. one per subsystem (motor + cognitive)? |
| Motor | Final actuator commands | selected action + correction | `MotorCommand` | `LinearMotorSystem` | -- |
| Global workspace | Broadcast integration | per-subsystem contributions | `BroadcastState` | `AttentionBottleneckWorkspace`; `BypassWorkspace` (ablation) | Is the bottleneck computationally necessary, or an interpretability convenience? |

## What this repo is *not* claiming

- Not a claim that any reference implementation here is a good model of
  its corresponding brain structure -- these are placeholders, explicitly
  meant to be replaced.
- Not neuron-level / spiking-network neuromorphic computing -- this is a
  systems-level, module-and-interface decomposition.
- Not a finished system -- several subsystems have deliberately
  unimplemented "STUB" alternatives (see table above) meant as starting
  points for people picking up an open question.

## Contributing

The most useful first contributions are usually **not** a new end-to-end
system, but one of:
1. A new implementation of a single subsystem (see `mind_model/subsystems/`)
   benchmarked against the existing reference (see `benchmarks/README.md`).
2. A resolution (with evidence) of one of the open questions in the table
   above.
3. A refinement or extension of an interface in `mind_model/core/` --
   these should be proposed with an explanation of what new capability or
   experiment they unblock, since interface changes ripple across every
   subsystem.
