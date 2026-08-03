---
RFC: 0001
Title: Initial subsystem interfaces and signals
Author: Arvind Saraf
Status: Implemented
Schema version after this change: 1
---

# 0001 — Initial subsystem interfaces and signals

Written retroactively. Schema v1 predates this process, and an empty RFC
folder teaches a first contributor nothing about the expected shape — so
the initial decomposition is recorded here as if it had been proposed.

## Summary

Establishes eleven subsystem interfaces and their signal types as schema
v1: sensory, thalamus, amygdala, neuromodulation, hippocampus, posterior
cortex, prefrontal, basal ganglia, cerebellum, motor, global workspace.

## The variant being promoted

None — this is the baseline every later variant will be an alternative to.

## Evidence

None, and this is worth being plain about. Schema v1 is a starting point
chosen for concreteness, not a measured result. Its justification is that
independent groups cannot implement against nothing, and that a wrong
interface which is *written down* can be argued with, benchmarked against
and replaced, whereas a vague one cannot.

Each type carries the neuroscience and ML work it is named after — see the
References section of [ARCHITECTURE.md](../ARCHITECTURE.md) — but a
citation motivates a naming choice; it does not validate the contract.

## Ripple

- [x] Signals/interfaces: all of `core/signals.py`, `core/interfaces.py`
- [x] Implementations: the reference implementation of each subsystem
- [x] Architectures: `FeedforwardLoopBrain`, `WorkspaceCentricBrain`
- [x] Benchmarks: none exist yet
- [x] Out-of-tree: none exist yet

## What this unblocks

Independent work on any one subsystem without coordinating on the rest —
the central bet of the project. A contributor can implement a thalamus
against a fixed contract, benchmark it against `SoftGainThalamus`, and
never read the prefrontal code.

## Alternatives

The live fork, stated in ARCHITECTURE.md and deliberately unresolved:
decomposing **functionally** (episodic memory, fast control-loop
correction) and only afterwards asking what each piece resembles
neuroanatomically, rather than **anthropomorphically** as here. v1 leans
anthropomorphic for concreteness, and treats that as a hypothesis. A
functional-first decomposition would be a large set of variants or a
competing set of interfaces, and is a legitimate future RFC.

Several narrower choices are already flagged as open questions in the type
docstrings rather than settled here — bounded vs. unbounded working
memory, fixed vs. learned neuromodulator channel count, hard vs. soft
thalamic gating, one corrector vs. many. Each is a variant waiting to be
written.

## Out-of-tree migration

Not applicable; nothing precedes v1. Implementations written against it
should declare `REQUIRES_SCHEMA = 1`.
