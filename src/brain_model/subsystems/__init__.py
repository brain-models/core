"""Subsystem implementations, one package per subsystem.

Each package holds one file per implementation (or per closely-related
family, like the three MLP sensory encoders), plus an `IMPLEMENTATIONS`
list and a README stating the subsystem's open question and pointing at
its benchmark.

The point of the layout: a new implementation is a new file plus two lines
in that package's `__init__.py`. It never edits anyone else's file, so PRs
from independent contributors do not conflict, `git blame` stays
per-implementation, and ownership can be delegated per folder.

`SUBSYSTEMS` maps package name -> the interface it implements, for tooling
that wants to walk everything without hard-coding the list.
"""
from __future__ import annotations

SUBSYSTEMS = {
    "sensory": "SensorySubsystem",
    "thalamus": "ThalamusSystem",
    "amygdala": "AmygdalaSystem",
    "neuromodulation": "NeuromodulationSystem",
    "hippocampus": "HippocampusSystem",
    "posterior_cortex": "PosteriorCortexSystem",
    "prefrontal": "PrefrontalSystem",
    "basal_ganglia": "BasalGangliaSystem",
    "cerebellum": "CerebellumSystem",
    "motor": "MotorSystem",
    "global_workspace": "GlobalWorkspaceSystem",
}


def all_implementations() -> dict[str, list[type]]:
    """Return {subsystem package name -> [implementation classes]}.

    Walks `SUBSYSTEMS`, so it picks up new implementations as soon as they
    are added to a package's IMPLEMENTATIONS list -- which is what lets
    benchmarks and (later) contract tests cover new work without being
    edited.
    """
    import importlib

    return {
        name: list(
            getattr(
                importlib.import_module(f"brain_model.subsystems.{name}"),
                "IMPLEMENTATIONS",
                [],
            )
        )
        for name in SUBSYSTEMS
    }
