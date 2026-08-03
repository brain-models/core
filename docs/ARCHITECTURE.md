# Architecture

## Thesis

Modern large language models are "neuro-inspired" only at the vocabulary
level (the word *neuron*), not as a systems architecture. There is no
analog, in a standard transformer [[34]](#ref-34), of a thalamus,
hippocampus, cerebellum, basal ganglia, or the narrow, typed interfaces
between them. The brain is not one homogeneous computation -- it's a set of
specialized, evolutionarily-patched-together subsystems talking through
fairly constrained channels [[2]](#ref-2), [[3]](#ref-3).

This repo proposes an end-to-end, open, modular system, decomposed along
those lines: each subsystem is (a) named after and loosely mapped to a
real brain structure, (b) given an explicit, versionable interface
(inputs/outputs, defined in `src/brain_model/core/signals.py` and
`src/brain_model/core/interfaces.py`), and (c) initially filled in with
whatever current ML architecture best approximates that function --
a placeholder, swappable as neuroscience and ML both improve.

**The central bet: the interfaces, not the internals of any one
subsystem, are the right level to standardize and iterate on.** Fix the
boundaries; let implementations compete and evolve independently.

The ambition is not new. Integrated cognitive architectures such as ACT-R
[[6]](#ref-6) and Spaun [[7]](#ref-7) argue for the same kind of
whole-system, multi-component modelling; the case that neuroscience should
inform AI architecture is made directly in [[3]](#ref-3), [[4]](#ref-4)
and [[51]](#ref-51), and from a safety rather than a capability angle in
[[52]](#ref-52); and the argument that current deep learning lacks the
inductive biases associated with higher-level cognition -- modularity,
sparse inter-module communication, reusable independent mechanisms -- is
developed in [[5]](#ref-5) and [[10]](#ref-10). What is added here is
narrower and more mechanical: concrete signal dataclasses and abstract base
classes that independent groups can implement against without coordinating.

An open design fork worth stating explicitly rather than resolving: should
decomposition be **anthropomorphic-first** (mirror known brain structures
even where the ML mapping is imperfect, betting that brain-derived
modularity carries information about what's good decomposition), or
**functional-first** (decompose by function, e.g. episodic memory / fast
control-loop correction, and only afterward ask what it resembles
neuroscientifically -- closer to starting at Marr's computational level
[[1]](#ref-1))? This repo currently leans anthropomorphic-first for
concreteness, but treats that as a hypothesis, not a commitment.

## Block diagram (data flow)

![Data-flow block diagram: sensory subsystems feed the thalamus, which gates
into amygdala, hippocampus and posterior cortex; neuromodulation broadcasts global
scalars; prefrontal cortex proposes actions to the basal ganglia, corrected by
the cerebellum before motor execution. Dotted edges carry modulatory signals back
to the thalamus, amygdala and hippocampus.](figures/dataflow.svg)

**Solid edges** are the feed-forward trunk: content flowing through the system
within one step. **Dotted edges** are modulatory -- they change *how* a
subsystem processes its input rather than supplying the input itself. Edges
marked `t+1` are consumed on the next step, because their producer sits
downstream of their consumer in the trunk. That lag is a property of the loop,
not a workaround: cortex can bias the thalamus for the next sample, not the one
already in flight.

Note what the amygdala edge does *not* do. `SalienceTag` is an annotation
carried alongside the gated sensory state, never a substitute for it -- the
hippocampus and posterior cortex read the thalamic output directly whatever the
amygdala says. The tag acts only by modulating other subsystems: thalamic gain
on the next step, hippocampal encoding priority, and neuromodulator levels.

Every dotted edge here is wired in `Brain.step`, not merely drawn.

## Class diagram

`Brain` is abstract. It fixes *which* subsystems exist -- one instance of
each interface -- and leaves *how they are wired* to a subclass. Two
wirings exist; see [Architectures](#architectures) below.

![Class diagram: the abstract Brain holds one instance of each abstract
subsystem interface -- sensory, thalamus, amygdala, neuromodulation,
hippocampus, posterior cortex, prefrontal, basal ganglia, cerebellum, motor
and global workspace -- and is subclassed by FeedforwardLoopBrain and
WorkspaceCentricBrain, which implement step() and
reset().](figures/classes-composition.svg)

Each interface has one or more swappable reference implementations:

![Class diagram: the reference implementations realising each abstract subsystem
interface.](figures/classes-implementations.svg)

## Component table: function, interface, implementation, open question

| Subsystem | Function | Interface in | Interface out | Reference implementation | Open research question | Grounding |
|---|---|---|---|---|---|---|
| Sensory (visual/auditory/somatosensory) | Encode raw modality input | raw tensor | `SensoryEmbedding` | `MLPVisionEncoder`, `MLPAudioEncoder`, `MLPSomatosensoryEncoder` (swap for ViT/wav2vec) | Right embedding granularity; frozen vs. co-trained encoders? | [13](#ref-13), [14](#ref-14) |
| Thalamus | Gate/route sensory streams | embeddings + attention control + affective bias | `GatedSensoryState` | `SoftGainThalamus` (soft gain); `HardRoutingThalamus` (stub) | Hard routing vs. soft gain -- which generalizes better under distraction? | [15](#ref-15), [16](#ref-16), [11](#ref-11), [12](#ref-12), [43](#ref-43), [44](#ref-44), [63](#ref-63), [65](#ref-65) |
| Amygdala | Fast coarse valence/arousal tagging | `GatedSensoryState` + prefrontal regulation | `SalienceTag` (an annotation alongside the gated state, not a replacement) | `FastPathAmygdala` (shallow net) | Fast-path-only vs. fast+slow dual path? | [17](#ref-17), [18](#ref-18), [45](#ref-45), [46](#ref-46), [48](#ref-48) |
| Neuromodulation | Global broadcast scalars | RPE, world state, salience | `NeuromodulatorState` | `NamedScalarNeuromodulation` (4 fixed scalars); `LearnedChannelNeuromodulation` (stub) | Fixed named channels vs. learned channel count? | [19](#ref-19), [20](#ref-20), [21](#ref-21), [49](#ref-49) |
| Hippocampus | Episodic memory, replay | query state + neuromodulators / episode to write + encoding priority | `EpisodicRecall` | `RingBufferHippocampus` (cosine-sim soft retrieval) | Prioritized vs. uniform replay? | [22](#ref-22), [23](#ref-23), [24](#ref-24), [25](#ref-25), [26](#ref-26), [27](#ref-27), [28](#ref-28), [47](#ref-47), [48](#ref-48), [59](#ref-59), [60](#ref-60) |
| Posterior cortex | Statistical world model | gated state + recall | `WorldModelState` | `GRUWorldModel` (swap for JEPA/transformer) | Single world model serving all consumers, or per-consumer read heads? | [29](#ref-29), [30](#ref-30), [31](#ref-31), [32](#ref-32), [33](#ref-33), [61](#ref-61), [62](#ref-62) |
| Prefrontal cortex | Working memory, goals, planning | world state + goal + neuromodulators | `WorkingMemoryState` (attention control + affect regulation), action proposals | `SlotBasedPrefrontal` (fixed slots) | Bounded (human-like) vs. unbounded working memory capacity? | [35](#ref-35), [36](#ref-36), [37](#ref-37), [46](#ref-46), [49](#ref-49), [50](#ref-50), [64](#ref-64) |
| Basal ganglia | Action selection | proposals + neuromodulators | `SelectedAction` | `SoftmaxCompetitionBasalGanglia` (dopamine-modulated temperature) | Scalar value competition vs. richer multi-objective selection? | [38](#ref-38), [39](#ref-39), [9](#ref-9) |
| Cerebellum | Error correction, timing | efference copy + feedback | `CerebellarCorrection` | `ForwardModelCerebellum` | One shared corrector vs. one per subsystem (motor + cognitive)? | [40](#ref-40), [41](#ref-41), [42](#ref-42) |
| Motor | Final actuator commands | selected action + correction | `MotorCommand` | `LinearMotorSystem` | -- | [41](#ref-41) |
| Global workspace | Capacity-limited shared broadcast | per-subsystem contributions, projected to a common dim | `BroadcastState` | `AttentionBottleneckWorkspace`; `BypassWorkspace` (parameter-free ablation) | Is the bottleneck computationally necessary, or an interpretability convenience? | [43](#ref-43), [44](#ref-44) |

The **Grounding** column points at the neuroscience each subsystem is named
after and at the ML work its reference implementation (or its intended
replacement) comes from. It is *not* a claim of equivalence -- see the next
section. Numbers refer to [References](#references).

## What this repo is *not* claiming

- Not a claim that any reference implementation here is a good model of
  its corresponding brain structure -- these are placeholders, explicitly
  meant to be replaced.
- Not neuron-level / spiking-network neuromorphic computing -- this is a
  systems-level, module-and-interface decomposition, aimed at Marr's
  computational and algorithmic levels rather than the implementation level
  [[1]](#ref-1).
- Not a position on learning rules. How these subsystems get trained --
  end-to-end backpropagation vs. more biologically defensible credit
  assignment [[8]](#ref-8) -- is deliberately orthogonal to the interface
  question this repo is about.
- Not a finished system -- several subsystems have deliberately
  unimplemented "STUB" alternatives (see table above) meant as starting
  points for people picking up an open question.

## What recent work (2023-2026) changes here

The neuroscience anchors above are mostly decades old, which is
appropriate -- they are what the subsystem *names* mean. The
implementation targets and the open questions are a different matter, and
several have moved recently enough that the table above would be misleading
without this section.

- **Thalamic gating has a live ML counterpart.** [[63]](#ref-63) is the
  current state of the hard-routing alternative at scale, and
  [[65]](#ref-65) applies brain-inspired expert routing to continual
  learning specifically. Between them, the soft-gain-vs-hard-routing row is
  a runnable comparison rather than a speculation.
- **Episodic memory is now a named subfield.** [[59]](#ref-59) proposes
  five properties episodic memory must have; `EpisodicRecall` should be
  evaluated against that list, not against intuition. [[60]](#ref-60)
  learns *what to write* as a function of surprise -- which is the
  prioritized-vs-uniform replay question in the Hippocampus row, already
  partly answered.
- **The world-model placeholder has real replacements.** DreamerV3 now has
  a peer-reviewed version [[31]](#ref-31), and [[61]](#ref-61) is a
  concrete JEPA-family video world model with planning. The "swap
  `GRUWorldModel` for a JEPA" comment is now a specific, available swap.
- **Connectomes arrived.** [[55]](#ref-55) (whole adult fly brain),
  [[56]](#ref-56) and [[57]](#ref-57) (a cubic millimetre of mouse visual
  cortex, wiring plus function) are the first datasets that could turn the
  anthropomorphic-vs-functional fork in the Thesis into something
  measurable rather than a matter of taste.
- **The strongest counter-argument to this repo is also recent.**
  [[58]](#ref-58) fits a single unstructured model to 10M human choices and
  beats purpose-built cognitive models, generalising to new tasks and
  domains -- with no subsystem decomposition at all. Similarly,
  [[64]](#ref-64) obtains extended deliberation from reinforcement learning
  on an undifferentiated model rather than from a dedicated planner. Both
  are evidence for the position this repo bets against: that scale plus the
  right objective yields the structure, making explicit interfaces
  unnecessary scaffolding. The honest reading is that the bet is still
  open.
- **Others are making a similar bet, independently.** [[66]](#ref-66) is a
  survey-scale version of this thesis for embodied agents; [[67]](#ref-67)
  builds nearly this decomposition *inside* one transformer rather than
  behind interfaces; [[53]](#ref-53) does the decomposition functionally
  rather than
  anatomically, and [[54]](#ref-54) reviews how that lineage connects to
  classical cognitive architectures. Anyone proposing an interface change
  should check these first -- the design space is better explored than it
  looks.

## Architectures

The subsystem set above is one claim; how they are wired is a separate
one. `Brain` holds the first, and a subclass makes the second, so a wiring
can be proposed and measured without touching any subsystem.

| Architecture | Wiring | What it tests |
|---|---|---|
| `FeedforwardLoopBrain` | Point-to-point along the trunk above; no workspace | The reference decomposition as drawn |
| `WorkspaceCentricBrain` | Thalamus, amygdala, hippocampus and posterior cortex write to a global workspace; prefrontal cortex reads only the broadcast | Whether a capacity limit on inter-subsystem communication does computational work |

The two differ in exactly one edge, deliberately, so that any measured
difference is attributable to it. Running `WorkspaceCentricBrain` with
`BypassWorkspace` -- which averages contributions with no capacity limit
and no parameters -- gives the control condition: equal scores mean the
bottleneck is doing nothing.

Architectures are typed against the interfaces and never name a concrete
implementation. Which implementation fills each slot, and at what
dimensions, is a *preparation*
(`src/brain_model/preparations.py`) -- an experimental condition, not an
architectural claim.

## Evolving the interfaces

The central bet is that the interfaces are the durable part, which makes
how they change the most consequential process question in the repo. Three
tiers, cheapest first:

1. **Additive** -- a new field with a default. Nothing breaks; no process.
2. **A variant** -- a differently-named signal or interface in
   `src/brain_model/core/variants/`, coexisting with the canonical one.
   This is the route for any conjecture needing a genuinely different
   contract. Existing architectures keep working; the alternative is
   implementable and benchmarkable alongside them. Variants name the
   conjecture, never a version number: `ControlOnlyWorkingMemoryState`,
   not `WorkingMemoryStateV2`.
3. **Promotion** -- a variant replaces a canonical type. Breaking, so it
   needs an RFC (`docs/rfcs/`), a `SCHEMA_VERSION` bump, evidence from
   having run the variant, and migration of every in-tree implementation
   in one PR.

The point of tier 2 is that most of the open questions in the table above
cannot be settled by an implementation alone -- a learned-channel
neuromodulation system cannot emit `NeuromodulatorState`, whose four
fields are named and fixed; a hard-routing thalamus that returns a subset
of modalities cannot emit `GatedSensoryState`. Under a single-version
scheme those experiments are blocked on a breaking change nobody wants to
make. As variants they are just work someone can start.

Every change to a contract is recorded in
[`docs/interfaces/CHANGELOG.md`](interfaces/CHANGELOG.md).

## Contributing

Full detail in [CONTRIBUTING.md](../CONTRIBUTING.md). The most useful first
contributions are usually **not** a new end-to-end system, but one of:

1. A new implementation of a single subsystem -- a new file in
   `src/brain_model/subsystems/<name>/` plus two lines in that folder's
   `__init__.py`, benchmarked against the existing reference. Each
   subsystem folder has a README stating its open question.
2. A resolution, with evidence, of one of the open questions in the table
   above -- several need a variant before they can even be attempted.
3. A benchmark. Most of the questions above are currently unanswerable for
   want of a task to answer them on, which makes `benchmarks/` the
   bottleneck on the whole project rather than a supporting concern.

## Figures

The diagrams above are checked-in SVGs rather than inline ```mermaid``` blocks,
so they render everywhere -- GitHub, VS Code preview, a plain browser opened on
the file, and print/PDF -- without a mermaid runtime. Sources are
`docs/figures/*.mmd`; after editing one, regenerate with:

```sh
./docs/figures/render.sh
```

That also rebuilds `docs/ARCHITECTURE.html`, a self-contained page (SVGs
inlined, no network needed) that can be opened straight from disk and printed
to PDF.

## References

Every entry below was checked against Crossref, Semantic Scholar, DBLP or
Open Library; DOIs, venues, volumes and page ranges are as recorded there.
Citing a paper here means it motivates a naming choice, an interface, or an
open question -- not that this repo reproduces its results.

### Framing: modularity, cognitive architecture, brain-inspired AI

<a id="ref-1"></a>**[1]** Marr, D. (1982). *Vision: A Computational
Investigation into the Human Representation and Processing of Visual
Information*. W. H. Freeman. (Repr. MIT Press, 2010.)

<a id="ref-2"></a>**[2]** Fodor, J. A. (1983). *The Modularity of Mind*.
MIT Press.

<a id="ref-3"></a>**[3]** Hassabis, D., Kumaran, D., Summerfield, C., &
Botvinick, M. (2017). Neuroscience-Inspired Artificial Intelligence.
*Neuron*, 95(2), 245-258. doi:[10.1016/j.neuron.2017.06.011](https://doi.org/10.1016/j.neuron.2017.06.011)

<a id="ref-4"></a>**[4]** Lake, B. M., Ullman, T. D., Tenenbaum, J. B., &
Gershman, S. J. (2017). Building machines that learn and think like people.
*Behavioral and Brain Sciences*, 40, e253.
doi:[10.1017/S0140525X16001837](https://doi.org/10.1017/S0140525X16001837)

<a id="ref-5"></a>**[5]** Goyal, A., & Bengio, Y. (2022). Inductive biases
for deep learning of higher-level cognition. *Proceedings of the Royal
Society A*, 478(2266), 20210068.
doi:[10.1098/rspa.2021.0068](https://doi.org/10.1098/rspa.2021.0068)

<a id="ref-6"></a>**[6]** Anderson, J. R., Bothell, D., Byrne, M. D.,
Douglass, S., Lebiere, C., & Qin, Y. (2004). An integrated theory of the
mind. *Psychological Review*, 111(4), 1036-1060.
doi:[10.1037/0033-295X.111.4.1036](https://doi.org/10.1037/0033-295X.111.4.1036)

<a id="ref-7"></a>**[7]** Eliasmith, C., Stewart, T. C., Choo, X., Bekolay,
T., DeWolf, T., Tang, Y., & Rasmussen, D. (2012). A Large-Scale Model of
the Functioning Brain. *Science*, 338(6111), 1202-1205.
doi:[10.1126/science.1225266](https://doi.org/10.1126/science.1225266)

<a id="ref-8"></a>**[8]** Lillicrap, T. P., Santoro, A., Marris, L.,
Akerman, C. J., & Hinton, G. (2020). Backpropagation and the brain. *Nature
Reviews Neuroscience*, 21(6), 335-346.
doi:[10.1038/s41583-020-0277-3](https://doi.org/10.1038/s41583-020-0277-3)

<a id="ref-9"></a>**[9]** Sutton, R. S., & Barto, A. G. (2018).
*Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
ISBN 978-0-262-03924-6.

<a id="ref-10"></a>**[10]** Goyal, A., Lamb, A., Hoffmann, J., Sodhani, S.,
Levine, S., Bengio, Y., & Schölkopf, B. (2021). Recurrent Independent
Mechanisms. *ICLR 2021*. arXiv:[1909.10893](https://arxiv.org/abs/1909.10893)

<a id="ref-11"></a>**[11]** Jacobs, R. A., Jordan, M. I., Nowlan, S. J., &
Hinton, G. E. (1991). Adaptive Mixtures of Local Experts. *Neural
Computation*, 3(1), 79-87.
doi:[10.1162/neco.1991.3.1.79](https://doi.org/10.1162/neco.1991.3.1.79)

<a id="ref-12"></a>**[12]** Shazeer, N., Mirhoseini, A., Maziarz, K., Davis,
A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously Large Neural
Networks: The Sparsely-Gated Mixture-of-Experts Layer. *ICLR 2017*.
arXiv:[1701.06538](https://arxiv.org/abs/1701.06538)

### Sensory encoders

<a id="ref-13"></a>**[13]** Dosovitskiy, A., Beyer, L., Kolesnikov, A.,
Weissenborn, D., Zhai, X., Unterthiner, T., et al. (2021). An Image is Worth
16x16 Words: Transformers for Image Recognition at Scale. *ICLR 2021*.
arXiv:[2010.11929](https://arxiv.org/abs/2010.11929)

<a id="ref-14"></a>**[14]** Baevski, A., Zhou, H., Mohamed, A., & Auli, M.
(2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
Representations. *NeurIPS 2020*.
arXiv:[2006.11477](https://arxiv.org/abs/2006.11477)

### Thalamus: gating and routing

<a id="ref-15"></a>**[15]** Sherman, S. M., & Guillery, R. W. (2002). The
role of the thalamus in the flow of information to the cortex.
*Philosophical Transactions of the Royal Society B*, 357(1428), 1695-1708.
doi:[10.1098/rstb.2002.1161](https://doi.org/10.1098/rstb.2002.1161)

<a id="ref-16"></a>**[16]** Halassa, M. M., & Kastner, S. (2017). Thalamic
functions in distributed cognitive control. *Nature Neuroscience*, 20(12),
1669-1679. doi:[10.1038/s41593-017-0020-1](https://doi.org/10.1038/s41593-017-0020-1)

### Amygdala: fast valence tagging

<a id="ref-17"></a>**[17]** LeDoux, J. E. (2000). Emotion Circuits in the
Brain. *Annual Review of Neuroscience*, 23, 155-184.
doi:[10.1146/annurev.neuro.23.1.155](https://doi.org/10.1146/annurev.neuro.23.1.155)

<a id="ref-18"></a>**[18]** Pessoa, L., & Adolphs, R. (2010). Emotion
processing and the amygdala: from a 'low road' to 'many roads' of evaluating
biological significance. *Nature Reviews Neuroscience*, 11(11), 773-782.
doi:[10.1038/nrn2920](https://doi.org/10.1038/nrn2920) --
the direct source for the fast-path-only vs. fast+slow open question.

### Neuromodulation: global scalar broadcast

<a id="ref-19"></a>**[19]** Schultz, W., Dayan, P., & Montague, P. R.
(1997). A Neural Substrate of Prediction and Reward. *Science*, 275(5306),
1593-1599. doi:[10.1126/science.275.5306.1593](https://doi.org/10.1126/science.275.5306.1593)

<a id="ref-20"></a>**[20]** Doya, K. (2002). Metalearning and
neuromodulation. *Neural Networks*, 15(4-6), 495-506.
doi:[10.1016/S0893-6080(02)00044-8](https://doi.org/10.1016/S0893-6080(02)00044-8)
-- the basis for treating neuromodulators as a small set of named global
scalars controlling learning/selection hyperparameters.

<a id="ref-21"></a>**[21]** Yu, A. J., & Dayan, P. (2005). Uncertainty,
Neuromodulation, and Attention. *Neuron*, 46(4), 681-692.
doi:[10.1016/j.neuron.2005.04.026](https://doi.org/10.1016/j.neuron.2005.04.026)

### Hippocampus: episodic memory and replay

<a id="ref-22"></a>**[22]** McClelland, J. L., McNaughton, B. L., &
O'Reilly, R. C. (1995). Why there are complementary learning systems in the
hippocampus and neocortex. *Psychological Review*, 102(3), 419-457.
doi:[10.1037/0033-295X.102.3.419](https://doi.org/10.1037/0033-295X.102.3.419)
-- the fast-episodic / slow-statistical split between Hippocampus and
PosteriorCortex here.

<a id="ref-23"></a>**[23]** Kumaran, D., Hassabis, D., & McClelland, J. L.
(2016). What Learning Systems do Intelligent Agents Need? Complementary
Learning Systems Theory Updated. *Trends in Cognitive Sciences*, 20(7),
512-534. doi:[10.1016/j.tics.2016.05.004](https://doi.org/10.1016/j.tics.2016.05.004)

<a id="ref-24"></a>**[24]** Ólafsdóttir, H. F., Bush, D., & Barry, C.
(2018). The Role of Hippocampal Replay in Memory and Planning. *Current
Biology*, 28(1), R37-R50.
doi:[10.1016/j.cub.2017.10.073](https://doi.org/10.1016/j.cub.2017.10.073)

<a id="ref-25"></a>**[25]** Schaul, T., Quan, J., Antonoglou, I., & Silver,
D. (2016). Prioritized Experience Replay. *ICLR 2016*.
arXiv:[1511.05952](https://arxiv.org/abs/1511.05952) -- the prioritized vs.
uniform replay open question.

<a id="ref-26"></a>**[26]** Mnih, V., Kavukcuoglu, K., Silver, D., et al.
(2015). Human-level control through deep reinforcement learning. *Nature*,
518(7540), 529-533.
doi:[10.1038/nature14236](https://doi.org/10.1038/nature14236)

<a id="ref-27"></a>**[27]** Graves, A., Wayne, G., Reynolds, M., et al.
(2016). Hybrid computing using a neural network with dynamic external
memory. *Nature*, 538(7626), 471-476.
doi:[10.1038/nature20101](https://doi.org/10.1038/nature20101)

<a id="ref-28"></a>**[28]** Botvinick, M., Ritter, S., Wang, J. X.,
Kurth-Nelson, Z., Blundell, C., & Hassabis, D. (2019). Reinforcement
Learning, Fast and Slow. *Trends in Cognitive Sciences*, 23(5), 408-422.
doi:[10.1016/j.tics.2019.02.006](https://doi.org/10.1016/j.tics.2019.02.006)

### Posterior cortex: world models

<a id="ref-29"></a>**[29]** Cho, K., van Merriënboer, B., Gulcehre, C.,
Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning
Phrase Representations using RNN Encoder-Decoder for Statistical Machine
Translation. *EMNLP 2014*, 1724-1734.
doi:[10.3115/v1/D14-1179](https://doi.org/10.3115/v1/D14-1179) -- the GRU
used by `GRUWorldModel`.

<a id="ref-30"></a>**[30]** Ha, D., & Schmidhuber, J. (2018). Recurrent
World Models Facilitate Policy Evolution. *NeurIPS 2018*.
arXiv:[1809.01999](https://arxiv.org/abs/1809.01999)

<a id="ref-31"></a>**[31]** Hafner, D., Pasukonis, J., Ba, J., & Lillicrap,
T. (2025). Mastering diverse control tasks through world models
(DreamerV3). *Nature*, 640(8059), 647-653.
doi:[10.1038/s41586-025-08744-2](https://doi.org/10.1038/s41586-025-08744-2).
Preprint: arXiv:[2301.04104](https://arxiv.org/abs/2301.04104)

<a id="ref-32"></a>**[32]** LeCun, Y. (2022). A Path Towards Autonomous
Machine Intelligence, Version 0.9.2. OpenReview position paper.
<https://openreview.net/forum?id=BZ5a1r-kVsf>

<a id="ref-33"></a>**[33]** Assran, M., Duval, Q., Misra, I., Bojanowski,
P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-Supervised
Learning from Images with a Joint-Embedding Predictive Architecture
(I-JEPA). *CVPR 2023*, 15619-15629.
doi:[10.1109/CVPR52729.2023.01499](https://doi.org/10.1109/CVPR52729.2023.01499)

<a id="ref-34"></a>**[34]** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit,
J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention
Is All You Need. *NeurIPS 2017*.
arXiv:[1706.03762](https://arxiv.org/abs/1706.03762)

### Prefrontal cortex: working memory and control

<a id="ref-35"></a>**[35]** Miller, E. K., & Cohen, J. D. (2001). An
Integrative Theory of Prefrontal Cortex Function. *Annual Review of
Neuroscience*, 24, 167-202.
doi:[10.1146/annurev.neuro.24.1.167](https://doi.org/10.1146/annurev.neuro.24.1.167)

<a id="ref-36"></a>**[36]** O'Reilly, R. C., & Frank, M. J. (2006). Making
Working Memory Work: A Computational Model of Learning in the Prefrontal
Cortex and Basal Ganglia. *Neural Computation*, 18(2), 283-328.
doi:[10.1162/089976606775093909](https://doi.org/10.1162/089976606775093909)

<a id="ref-37"></a>**[37]** Cowan, N. (2001). The magical number 4 in
short-term memory: A reconsideration of mental storage capacity. *Behavioral
and Brain Sciences*, 24(1), 87-114.
doi:[10.1017/S0140525X01003922](https://doi.org/10.1017/S0140525X01003922)
-- the empirical anchor for `SlotBasedPrefrontal`'s bounded slot count.

### Basal ganglia: action selection

<a id="ref-38"></a>**[38]** Redgrave, P., Prescott, T. J., & Gurney, K.
(1999). The basal ganglia: a vertebrate solution to the selection problem?
*Neuroscience*, 89(4), 1009-1023.
doi:[10.1016/S0306-4522(98)00319-4](https://doi.org/10.1016/S0306-4522(98)00319-4)

<a id="ref-39"></a>**[39]** Frank, M. J. (2005). Dynamic Dopamine Modulation
in the Basal Ganglia. *Journal of Cognitive Neuroscience*, 17(1), 51-72.
doi:[10.1162/0898929052880093](https://doi.org/10.1162/0898929052880093) --
the precedent for dopamine modulating selection sharpness, which
`SoftmaxCompetitionBasalGanglia` renders as softmax temperature.

### Cerebellum: internal models

<a id="ref-40"></a>**[40]** Wolpert, D. M., Miall, R. C., & Kawato, M.
(1998). Internal models in the cerebellum. *Trends in Cognitive Sciences*,
2(9), 338-347.
doi:[10.1016/S1364-6613(98)01221-2](https://doi.org/10.1016/S1364-6613(98)01221-2)

<a id="ref-41"></a>**[41]** Wolpert, D. M., & Kawato, M. (1998). Multiple
paired forward and inverse models for motor control. *Neural Networks*,
11(7-8), 1317-1329.
doi:[10.1016/S0893-6080(98)00066-5](https://doi.org/10.1016/S0893-6080(98)00066-5)
-- one corrector vs. many, i.e. the open question in the Cerebellum row.

<a id="ref-42"></a>**[42]** Ito, M. (2008). Control of mental activities by
internal models in the cerebellum. *Nature Reviews Neuroscience*, 9(4),
304-313. doi:[10.1038/nrn2332](https://doi.org/10.1038/nrn2332) -- the
argument that cerebellar internal models also correct *cognitive*, not just
motor, computation.

### Modulatory pathways between subsystems

These ground the modulatory edges -- affective bias on thalamic gain,
prefrontal regulation of the amygdala, cholinergic and noradrenergic gain
-- that are carried alongside the main feed-forward loop rather than
through it.

<a id="ref-43"></a>**[43]** Zikopoulos, B., & Barbas, H. (2012). Pathways
for Emotions and Attention Converge on the Thalamic Reticular Nucleus in
Primates. *Journal of Neuroscience*, 32(15), 5338-5350.
doi:[10.1523/JNEUROSCI.4793-11.2012](https://doi.org/10.1523/JNEUROSCI.4793-11.2012)
-- the anatomical basis for an amygdala-driven bias on thalamic gating.

<a id="ref-44"></a>**[44]** John, Y. J., Zikopoulos, B., Bullock, D., &
Barbas, H. (2016). The Emotional Gatekeeper: A Computational Model of
Attentional Selection and Suppression through the Pathway from the Amygdala
to the Inhibitory Thalamic Reticular Nucleus. *PLOS Computational Biology*,
12(2), e1004722.
doi:[10.1371/journal.pcbi.1004722](https://doi.org/10.1371/journal.pcbi.1004722)
-- the computational form of that pathway, i.e. the precedent for adding an
affective bias term to thalamic gain scores.

<a id="ref-45"></a>**[45]** Quirk, G. J., Likhtik, E., Pelletier, J. G., &
Paré, D. (2003). Stimulation of Medial Prefrontal Cortex Decreases the
Responsiveness of Central Amygdala Output Neurons. *Journal of
Neuroscience*, 23(25), 8800-8807.
doi:[10.1523/JNEUROSCI.23-25-08800.2003](https://doi.org/10.1523/JNEUROSCI.23-25-08800.2003)
-- prefrontal influence on amygdala output is predominantly suppressive,
which is why the regulation gate is one-directional.

<a id="ref-46"></a>**[46]** Ochsner, K. N., & Gross, J. J. (2005). The
cognitive control of emotion. *Trends in Cognitive Sciences*, 9(5),
242-249.
doi:[10.1016/j.tics.2005.03.010](https://doi.org/10.1016/j.tics.2005.03.010)

<a id="ref-47"></a>**[47]** Hasselmo, M. E. (2006). The role of
acetylcholine in learning and memory. *Current Opinion in Neurobiology*,
16(6), 710-715.
doi:[10.1016/j.conb.2006.09.002](https://doi.org/10.1016/j.conb.2006.09.002)
-- acetylcholine setting the encoding-vs-retrieval balance.

<a id="ref-48"></a>**[48]** McGaugh, J. L. (2004). The amygdala modulates
the consolidation of memories of emotionally arousing experiences. *Annual
Review of Neuroscience*, 27, 1-28.
doi:[10.1146/annurev.neuro.27.070203.144157](https://doi.org/10.1146/annurev.neuro.27.070203.144157)
-- amygdalar modulation of what gets consolidated, i.e. write priority.

<a id="ref-49"></a>**[49]** Aston-Jones, G., & Cohen, J. D. (2005). An
Integrative Theory of Locus Coeruleus-Norepinephrine Function: Adaptive Gain
and Optimal Performance. *Annual Review of Neuroscience*, 28, 403-450.
doi:[10.1146/annurev.neuro.28.061604.135709](https://doi.org/10.1146/annurev.neuro.28.061604.135709)

<a id="ref-50"></a>**[50]** Sreenivasan, K. K., & D'Esposito, M. (2019).
The what, where and how of delay activity. *Nature Reviews Neuroscience*,
20(8), 466-481.
doi:[10.1038/s41583-019-0176-7](https://doi.org/10.1038/s41583-019-0176-7)
-- the case that working-memory *content* is held in posterior sensory
cortex while prefrontal cortex carries control; a direct rival to holding
content in prefrontal slots.

### Recent work (2023-2026)

<a id="ref-51"></a>**[51]** Zador, A., Escola, S., Richards, B., et al.
(2023). Catalyzing next-generation Artificial Intelligence through NeuroAI.
*Nature Communications*, 14, 1597.
doi:[10.1038/s41467-023-37180-x](https://doi.org/10.1038/s41467-023-37180-x)

<a id="ref-52"></a>**[52]** Mineault, P., Zanichelli, N., Peng, J. Z., et
al. (2024). NeuroAI for AI Safety.
arXiv:[2411.18526](https://arxiv.org/abs/2411.18526)

<a id="ref-53"></a>**[53]** Sumers, T. R., Yao, S., Narasimhan, K., &
Griffiths, T. L. (2024). Cognitive Architectures for Language Agents
(CoALA). *Transactions on Machine Learning Research*.
arXiv:[2309.02427](https://arxiv.org/abs/2309.02427) -- the closest
contemporary analogue of this repo's decomposition, done functionally
(working/episodic/semantic/procedural memory) rather than anatomically.

<a id="ref-54"></a>**[54]** Fan, H., & Lan, Z. (2026). From Cognitive
Architectures to Language Agents: A Mechanism-Level Review of Lineage,
Convergence, and Migration Gaps.
arXiv:[2607.23942](https://arxiv.org/abs/2607.23942)

<a id="ref-55"></a>**[55]** Dorkenwald, S., Matsliah, A., Sterling, A. R.,
et al. (FlyWire Consortium) (2024). Neuronal wiring diagram of an adult
brain. *Nature*, 634(8032), 124-138.
doi:[10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)

<a id="ref-56"></a>**[56]** The MICrONS Consortium (2025). Functional
connectomics spanning multiple areas of mouse visual cortex. *Nature*,
640(8058), 435-447.
doi:[10.1038/s41586-025-08790-w](https://doi.org/10.1038/s41586-025-08790-w)

<a id="ref-57"></a>**[57]** Ding, Z., Fahey, P. G., Papadopoulos, S., et al.
(2025). Functional connectomics reveals general wiring rule in mouse visual
cortex. *Nature*, 640(8058), 459-469.
doi:[10.1038/s41586-025-08840-3](https://doi.org/10.1038/s41586-025-08840-3)

<a id="ref-58"></a>**[58]** Binz, M., Akata, E., Bethge, M., et al. (2025).
A foundation model to predict and capture human cognition (Centaur).
*Nature*, 644(8078), 1002-1009.
doi:[10.1038/s41586-025-09215-4](https://doi.org/10.1038/s41586-025-09215-4)

<a id="ref-59"></a>**[59]** Pink, M., Wu, Q., Vo, V. A., Turek, J., Mu, J.,
Huth, A., et al. (2025). Position: Episodic Memory is the Missing Piece for
Long-Term LLM Agents. arXiv:[2502.06975](https://arxiv.org/abs/2502.06975)
-- proposes five properties episodic memory must have (long-term storage,
explicit reasoning over memories, single-shot learning,
instance-specificity, contextual binding); a usable spec to test
`EpisodicRecall` against.

<a id="ref-60"></a>**[60]** Behrouz, A., Zhong, P., & Mirrokni, V. (2025).
Titans: Learning to Memorize at Test Time. *NeurIPS 2025*.
arXiv:[2501.00663](https://arxiv.org/abs/2501.00663) -- a learned
surprise-gated long-term memory written at test time; the modern
alternative to this repo's ring buffer, and notable for making
write-priority a learned function of surprise.

<a id="ref-61"></a>**[61]** Assran, M., Bardes, A., Fan, D., et al. (2025).
V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and
Planning. arXiv:[2506.09985](https://arxiv.org/abs/2506.09985) -- makes the
"swap `GRUWorldModel` for a JEPA" note concrete.

<a id="ref-62"></a>**[62]** Rupprecht, T., Zhao, P., Taherin, A., et al.
(2026). Human Cognition in Machines: A Unified Perspective of World Models.
arXiv:[2604.16592](https://arxiv.org/abs/2604.16592)

<a id="ref-63"></a>**[63]** DeepSeek-AI (2024). DeepSeek-V3 Technical
Report. arXiv:[2412.19437](https://arxiv.org/abs/2412.19437) -- large-scale
sparse expert routing with auxiliary-loss-free load balancing; the current
state of the hard-routing option in the Thalamus row.

<a id="ref-64"></a>**[64]** Guo, D., Yang, D., Zhang, H., et al. (2025).
DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning.
*Nature*, 645(8081), 633-638.
doi:[10.1038/s41586-025-09422-z](https://doi.org/10.1038/s41586-025-09422-z)

<a id="ref-65"></a>**[65]** Yan, H., Sun, G., Zhou, K., Li, Q., Wang, L., &
Zhong, Y. (2026). FlyPrompt: Brain-Inspired Random-Expanded Routing with
Temporal-Ensemble Experts for General Continual Learning.
arXiv:[2602.01976](https://arxiv.org/abs/2602.01976)

<a id="ref-66"></a>**[66]** Liu, J., Shi, X., Nguyen, T. D., et al. (2025).
Neural Brain: A Neuroscience-inspired Framework for Embodied Agents.
arXiv:[2505.07634](https://arxiv.org/abs/2505.07634) -- the closest recent
survey-scale statement of this repo's own thesis; worth reading before
proposing an interface change.

<a id="ref-67"></a>**[67]** Jeong, H. (2026). A Miniature Brain Transformer:
Thalamic Gating, Hippocampal Lateralization, Amygdaloid Salience, and
Prefrontal Working Memory in Attention-Coupled Latent Memory.
arXiv:[2603.07217](https://arxiv.org/abs/2603.07217) -- an independent
attempt at nearly this repo's decomposition, inside a single transformer
rather than as separate modules behind interfaces.
