"""
Brain: the abstract whole-system contract.

The division of labour between this class and its subclasses is the point
of the split:

  * `Brain` fixes *which subsystems exist* and holds them. That set is a
    claim about decomposition, and it is shared by every architecture in
    this repo -- changing it is changing the thesis, not the wiring.
  * A subclass fixes *how they are wired* -- the order of the step, which
    signals close the loop one step late, and what is on the critical path.
    That is where architectures actually differ, and it is deliberately the
    only thing a new architecture has to write.

Deliberately thin otherwise. There is no shared step() helper, no hook
system, no lifecycle: a wiring is meant to be read top to bottom as a
single function, because the wiring *is* the research claim.

See brain_model/architectures/ for the implementations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from brain_model.core import signals as _signals
from brain_model.core.interfaces import (
    AmygdalaSystem,
    BasalGangliaSystem,
    CerebellumSystem,
    GlobalWorkspaceSystem,
    HippocampusSystem,
    MotorSystem,
    NeuromodulationSystem,
    PosteriorCortexSystem,
    PrefrontalSystem,
    SensorySubsystem,
    ThalamusSystem,
)
from brain_model.core.signals import MotorCommand


class Brain(ABC, nn.Module):
    """One instance of each subsystem interface, wired by a subclass."""

    # Canonical signal schema this architecture was written against. In-tree
    # architectures are migrated in the same PR that bumps
    # signals.SCHEMA_VERSION, so this check is a tripwire for out-of-tree
    # brains, stale forks and pickled configs rather than for this repo.
    # An architecture built on a variant contract (see core/variants/) lists
    # it in VARIANTS instead -- variants never bump the canonical version,
    # which is the whole reason they exist.
    SCHEMA_VERSION: int = 1
    VARIANTS: tuple[str, ...] = ()

    def __init__(
        self,
        sensory_systems: dict[str, SensorySubsystem],
        thalamus: ThalamusSystem,
        amygdala: AmygdalaSystem,
        neuromodulation: NeuromodulationSystem,
        hippocampus: HippocampusSystem,
        posterior_cortex: PosteriorCortexSystem,
        prefrontal: PrefrontalSystem,
        basal_ganglia: BasalGangliaSystem,
        cerebellum: CerebellumSystem,
        motor: MotorSystem,
        global_workspace: GlobalWorkspaceSystem | None = None,
    ):
        super().__init__()
        self._check_schema()
        self.sensory_systems = nn.ModuleDict(sensory_systems)
        self.thalamus = thalamus
        self.amygdala = amygdala
        self.neuromodulation = neuromodulation
        self.hippocampus = hippocampus
        self.posterior_cortex = posterior_cortex
        self.prefrontal = prefrontal
        self.basal_ganglia = basal_ganglia
        self.cerebellum = cerebellum
        self.motor = motor
        self.global_workspace = global_workspace

    @classmethod
    def from_subsystems(cls, subsystems: dict, **overrides) -> "Brain":
        """Convenience constructor: instantiate from a subsystems mapping.

        `subsystems` should contain keys matching the `__init__` parameter
        names (for example, `sensory_systems`, `thalamus`, `amygdala`,
        ...). Any values in `overrides` will be merged, allowing callers to
        substitute a single component without reconstructing the whole
        mapping.
        """
        merged = {**subsystems, **overrides}
        return cls(
            merged["sensory_systems"],
            merged.get("thalamus"),
            merged.get("amygdala"),
            merged.get("neuromodulation"),
            merged.get("hippocampus"),
            merged.get("posterior_cortex"),
            merged.get("prefrontal"),
            merged.get("basal_ganglia"),
            merged.get("cerebellum"),
            merged.get("motor"),
            merged.get("global_workspace", None),
        )

    @classmethod
    def _check_schema(cls) -> None:
        if cls.SCHEMA_VERSION != _signals.SCHEMA_VERSION:
            raise RuntimeError(
                f"{cls.__name__} was written against signal schema "
                f"v{cls.SCHEMA_VERSION}, but brain_model.core.signals is at "
                f"v{_signals.SCHEMA_VERSION}. See docs/interfaces/CHANGELOG.md "
                f"for what changed and how to migrate."
            )

    @property
    def subsystems(self) -> dict[str, nn.Module]:
        """Named subsystems, for benchmarks and parameter accounting.

        Sensory encoders are flattened in per modality, since the
        parameter-efficiency question in benchmarks/README.md wants a
        per-subsystem breakdown rather than one lump for all of sensing.
        """
        out: dict[str, nn.Module] = {
            f"sensory.{name}": mod for name, mod in self.sensory_systems.items()
        }
        for name in (
            "thalamus",
            "amygdala",
            "neuromodulation",
            "hippocampus",
            "posterior_cortex",
            "prefrontal",
            "basal_ganglia",
            "cerebellum",
            "motor",
            "global_workspace",
        ):
            mod = getattr(self, name)
            if mod is not None:
                out[name] = mod
        return out

    def parameter_counts(self) -> dict[str, int]:
        """Trainable parameters per subsystem.

        The whole-system benchmark in benchmarks/README.md asks whether a
        modular brain can match a monolith with fewer parameters spread very
        differently; that question needs the distribution, not the total.
        """
        return {
            name: sum(p.numel() for p in mod.parameters() if p.requires_grad)
            for name, mod in self.subsystems.items()
        }

    @abstractmethod
    def step(
        self,
        raw_inputs: dict[str, torch.Tensor],
        goal_input: torch.Tensor | None = None,
        feedback: torch.Tensor | None = None,
        reward: torch.Tensor | None = None,
    ) -> MotorCommand:
        """One full pass through the system."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear recurrent/episodic state between independent episodes."""
        ...
