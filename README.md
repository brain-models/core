# brain-model

An open, modular, brain-inspired end-to-end system.

**Thesis:** large language models are "neuro-inspired" only at the
vocabulary level (the word *neuron*), not as a systems architecture --
there's no analog of a thalamus, hippocampus, cerebellum, basal ganglia,
or the interfaces between them. This repo proposes a decomposition along
those lines: named subsystems, explicit interfaces between them, and
swappable reference implementations that can improve independently as
neuroscience and ML both progress.

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full block
diagram, class diagram, per-subsystem interface table, and the open
research questions each subsystem raises. Each subsystem is cited back to
the neuroscience it is named after and the ML work its reference
implementation comes from -- see
[References](docs/ARCHITECTURE.md#references).
See **[docs/Paper.md](docs/Paper.md)** for a growing comparison to related
work and a place to assemble future paper content.
## Quickstart

```bash
pip install -e .
python example.py
```

`example.py` runs three brains -- the feed-forward reference wiring, a
workspace-centric wiring, and the workspace ablation -- on random dummy
input to check the wiring holds together. The numbers are meaningless by
construction; it is a smoke test, not a benchmark.

## Three layers

The layout answers three separate questions, and keeping them separate is
what lets people contribute without coordinating:

| Layer | Question | Changes when |
|---|---|---|
| [`core/`](src/brain_model/core/) | What contracts exist? | the thesis changes |
| [`architectures/`](src/brain_model/architectures/) | Which subsystems, wired how? | someone proposes a new decomposition |
| [`preparations.py`](src/brain_model/preparations.py) | Which implementations, at what dimensions? | you run a different experiment |

An architecture is typed against the interfaces and never names a concrete
implementation, so adding an implementation touches nobody else's file.
Picking a thalamus is an experimental condition, not an architectural claim.

## Repo structure

```
src/brain_model/
  core/
    signals.py            # every inter-subsystem signal (the "wire formats")
    interfaces.py         # abstract interface for every subsystem
    variants/             # alternative contracts, coexisting with the canonical ones
  subsystems/<name>/      # one folder per subsystem, one file per implementation
                          # each with a README: open question, benchmark, externals
  architectures/
    feedforward_loop.py   # the reference wiring
    workspace_centric.py  # the same subsystems, mediated by a global workspace
  brain.py                # Brain: the abstract whole-system contract
  preparations.py         # named, ready-to-run brains at fixed dimensions
docs/
  ARCHITECTURE.md         # block diagram, component table, open questions
  interfaces/CHANGELOG.md # every change to a contract
  rfcs/                   # required only to replace a canonical contract
benchmarks/
  harness/                # the result record every benchmark writes
  results/                # checked-in JSON, so comparisons are reproducible
```

The package lives under `src/`, so `pip install -e .` is required. That is
deliberate: it means what you run is what an installer gets, rather than
whatever happens to be in the working directory.

## Contributing

See **[CONTRIBUTING.md](CONTRIBUTING.md)**. The short version: the highest
value contributions are narrow, not new end-to-end systems.

- **A new implementation of one subsystem** — a new file in its folder plus
  two lines in that folder's `__init__.py`. Nothing else changes.
- **Evidence on one of the open questions** — each subsystem README states
  its own, with the benchmark that would settle it.
- **A new contract, without breaking anyone** — if a conjecture needs a
  different signal or interface, add a *variant* under
  [`core/variants/`](src/brain_model/core/variants/) rather than changing
  the canonical type. Existing architectures keep working, yours uses the
  variant, and the two can be benchmarked against each other. Only
  promoting a variant to become the default needs an RFC.

## License

See `LICENSE`.
