"""Implementations of CerebellumSystem (see brain_model/core/interfaces.py).

`IMPLEMENTATIONS` is the enumeration point: adding an implementation
means adding a file, an import here, and one entry in the list. Nothing
else in the repo needs to change, and no other contributor's file is
touched. Benchmarks and tests iterate over this list rather than
hard-coding class names, so a new entry is picked up automatically.

Stubs stay listed but are excluded from IMPLEMENTATIONS -- they are
open invitations, not things that can be constructed.
"""
from __future__ import annotations

from brain_model.subsystems.cerebellum.forward_model import ForwardModelCerebellum
from brain_model.subsystems.cerebellum.mixture_of_experts import MixtureOfExpertsCerebellum

IMPLEMENTATIONS = [
    ForwardModelCerebellum,
    MixtureOfExpertsCerebellum,
]

__all__ = [
    "ForwardModelCerebellum",
    "MixtureOfExpertsCerebellum",
    "IMPLEMENTATIONS",
]
