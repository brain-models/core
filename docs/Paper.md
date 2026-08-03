# Paper Draft

This document collects the comparison, motivation, and future paper-ready
material for the `brain-model` project.

## Overview

`brain-model` is an open, modular, brain-inspired architecture that
prioritizes explicit, versionable subsystem interfaces over any single
monolithic implementation. It is designed to make architectural research
repeatable by keeping:

- a fixed set of named subsystems,
- typed wire formats between them,
- swappable implementations for each subsystem, and
- separate architectures that differ by exactly one wiring decision.

## Why this repo

The project is intentionally distinct from low-level spiking simulators and
from older cognitive architectures.

- **Nengo / Brian2** focus on neuron- and population-level simulation. They
  are excellent for building and experimenting with spiking networks and
  biologically grounded dynamical systems, but they do not provide the
  same interface-first, whole-system modularity at the level of thalamus,
  hippocampus, and prefrontal cortex.
- **NuPIC (HTM)** is a legacy platform for hierarchical temporal memory,
  which is a specific theory of cortical computation rather than a general
  experimental framework for subsystem interfaces.
- **OpenCog** is an ambitious integrated AGI framework, but it is split
  across many repositories and is not designed as a minimal, runnable,
  benchmark-driven experiment platform for comparing wiring hypotheses.
- **ACT-R / symbolic cognitive architectures** model task-specific human
  cognition using symbolic processing and production rules; they do not
  target the same ML-compatible interface abstraction layer.

## Current content and future work

### Completed so far

- explicit subsystem interfaces in `src/brain_model/core/`
- two architectures in `src/brain_model/architectures/`
- reusable, ready-to-run brain preparations in `src/brain_model/preparations/`
- a concrete hard-routing thalamus implementation in
  `src/brain_model/subsystems/thalamus/hard_routing.py`
- a comparison anchor point in `docs/Paper.md`

### Future sections

- a formal related-work comparison table
- benchmark design and result provenance
- open questions and hypotheses for each subsystem
- planned experiments for hard routing vs soft gain, workspace bottleneck
  utility, and episodic memory under interference

## Notes

This file is intentionally not the main repo README. It is a dedicated
place to grow the paper-style narrative without cluttering the quickstart
and developer docs.
