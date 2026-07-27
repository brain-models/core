# mind-model

An open, modular, brain-inspired end-to-end system.

**Thesis:** large language models are "neuro-inspired" only at the
vocabulary level (the word *neuron*), not as a systems architecture --
there's no analog of a thalamus, hippocampus, cerebellum, basal ganglia,
or the interfaces between them. This repo proposes a decomposition along
those lines: named subsystems, explicit versioned interfaces between them,
and swappable reference implementations that can improve independently as
neuroscience and ML both progress.

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full block
diagram, class diagram, per-subsystem interface table, and the open
research questions each subsystem raises.

## Quickstart

```bash
pip install -r requirements.txt
python example.py
```

`example.py` wires up one reference implementation per subsystem into a
`MindModel` and runs a few steps of the control loop on random dummy
input, to sanity-check the wiring.

## Repo structure

```
mind_model/
  core/
    signals.py       # dataclasses for every inter-subsystem signal (the "wire formats")
    interfaces.py     # abstract interface for every subsystem
  subsystems/
    sensory.py, thalamus.py, amygdala.py, neuromodulation.py,
    hippocampus.py, neocortex.py, prefrontal.py, basal_ganglia.py,
    cerebellum.py, motor.py, global_workspace.py
    # each: one or more reference implementations of the corresponding interface
  system.py            # MindModel: wires subsystems together per the block diagram
docs/
  ARCHITECTURE.md       # block diagram, class diagram, component table, open questions
benchmarks/
  README.md             # per-subsystem and whole-system evaluation ideas
legacy/
  # earlier exploratory TF1-style sketches, kept for history
```

## Contributing

The highest-value first contributions are usually narrow, not new
end-to-end systems:
- a new implementation of one subsystem, benchmarked against the existing
  reference (see `benchmarks/README.md`)
- evidence-backed progress on one of the open questions in
  `docs/ARCHITECTURE.md`
- a proposed interface refinement in `mind_model/core/`, with an
  explanation of what experiment or capability it unblocks

## License

See `LICENSE`.
