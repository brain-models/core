# Benchmarks

The point of fixing subsystem interfaces (see `docs/ARCHITECTURE.md`) is
that each subsystem should be evaluable **independently**, without
retraining or even fully specifying the rest of the system. This directory
is where those per-subsystem and whole-system benchmarks live.

Currently a placeholder -- this is one of the highest-value places for a
first contribution. Concretely useful additions:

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
  fast-path-only wiring beats a full-neocortex-dependent wiring on
  time-to-first-response, and by how much accuracy is traded off.
- **Neuromodulation**: an ablation comparing `NamedScalarNeuromodulation`
  (4 fixed channels) against a learned-channel-count alternative, on
  whether performance is sensitive to the channel count assumption.
- **Basal ganglia**: an exploration/exploitation bandit-style task,
  varying dopamine-driven selection temperature and measuring
  regret over time.
- **Global workspace**: `AttentionBottleneckWorkspace` vs. `BypassWorkspace`
  (see `mind_model/subsystems/global_workspace.py`) on any downstream task
  -- if performance doesn't differ, that's informative about whether the
  bottleneck is doing real computational work.

## Whole-system benchmark idea: the parameter-efficiency question

A central provocation for this project: if brain-derived modularity is
actually a good inductive bias, a `MindModel` composed of many small
subsystems might match a monolithic end-to-end model (e.g. a
frontier-scale language or generalist policy model) on some narrower task
family using substantially fewer total parameters, distributed very
differently across the system.

A first version of this benchmark would pick one concrete, scoped task
family (not "general intelligence"), measure total parameter count and
task performance for both a `MindModel` configuration and a comparable
monolithic baseline, and report where the parameter-efficiency claim holds
or breaks down.

Contributions defining this benchmark concretely (task family, metrics,
baseline model) are very welcome.
