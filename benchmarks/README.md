# Benchmarks

The point of fixing subsystem interfaces (see `docs/ARCHITECTURE.md`) is
that each subsystem should be evaluable **independently**, without
retraining or even fully specifying the rest of the system. This directory
is where those per-subsystem and whole-system benchmarks live.

Still mostly a placeholder -- this is one of the highest-value places for a
first contribution.

## Layout

```
benchmarks/
  harness/result.py     # the result record every benchmark writes
  run_thalamus_distractor.py  # per-subsystem thalamus benchmark prototype
  run_speech_decoder_eval.py   # whole-system speech-decoded image+text benchmark prototype
  subsystems/<name>/    # per-subsystem tasks, mirroring src/brain_model/subsystems/
  system/               # whole-brain tasks
  results/<benchmark>/<implementation>.json   # checked in, git-tracked
```

Benchmarks live here rather than in contributors' own packages, even when
the implementation they were written for is external. The whole value is
cross-implementation comparability, and a benchmark that ships inside one
person's package cannot be run against everyone else's work.

Results are checked in as JSON so the comparison table is reproducible from
the repo rather than from someone's notebook. Write them with
`harness.record()`, which captures the provenance -- seed, preparation,
signal schema version, parameter count -- that makes a number
interpretable a year later.

Datasets are not checked in. Add a loader with a URL and a checksum.

The runner is deliberately undesigned: with no real benchmark yet, any
abstraction would be a guess that the first one has to fight. The result
format is fixed; how you get there is yours.

## Per-subsystem benchmark ideas

## Per-subsystem benchmark ideas

- **Thalamus**: a distraction/interference task (multiple simultaneous
  modality streams, one relevant, others distractor noise) comparing
  `SoftGainThalamus` vs. a hard-routing implementation on task accuracy
  under increasing distractor count.
- **Hippocampus**: a recall-under-interference task (write many episodes,
  query for a specific one after intervening writes) comparing retrieval
  capacity/precision across different memory implementations (ring
  buffer vs. e.g. a learned key-value index).
- **Amygdala**: a reaction-latency-to-threat task, measuring whether a
  fast-path-only wiring beats a full-posterior-cortex-dependent wiring on
  time-to-first-response, and by how much accuracy is traded off.
- **Neuromodulation**: an ablation comparing `NamedScalarNeuromodulation`
  (4 fixed channels) against a learned-channel-count alternative, on
  whether performance is sensitive to the channel count assumption.
- **Basal ganglia**: an exploration/exploitation bandit-style task,
  varying dopamine-driven selection temperature and measuring
  regret over time.
- **Modulatory edges**: each of the dotted edges in the block diagram
  (amygdala -> thalamic gain, amygdala -> hippocampal encoding priority,
  prefrontal -> amygdala regulation, acetylcholine -> retrieval,
  norepinephrine -> working-memory gain) can be individually severed in
  `Brain.step` and measured. An edge that changes nothing on every task
  tried is a candidate for removal.

## Whole-system benchmark idea: the parameter-efficiency question

A central provocation for this project: if brain-derived modularity is
actually a good inductive bias, a `Brain` composed of many small
subsystems might match a monolithic end-to-end model (e.g. a
frontier-scale language or generalist policy model) on some narrower task
family using substantially fewer total parameters, distributed very
differently across the system.

A first version of this benchmark would pick one concrete, scoped task
family (not "general intelligence"), measure total parameter count and
task performance for both a `Brain` configuration and a comparable
monolithic baseline, and report where the parameter-efficiency claim holds
or breaks down.

Contributions defining this benchmark concretely (task family, metrics,
baseline model) are very welcome.
