"""Implementations of NeuromodulationSystem (see brain_model/core/interfaces.py).

`IMPLEMENTATIONS` is the enumeration point: adding an implementation
means adding a file, an import here, and one entry in the list. Nothing
else in the repo needs to change, and no other contributor's file is
touched. Benchmarks and tests iterate over this list rather than
hard-coding class names, so a new entry is picked up automatically.

Stubs stay listed but are excluded from IMPLEMENTATIONS -- they are
open invitations, not things that can be constructed.
"""
from __future__ import annotations

from brain_model.subsystems.neuromodulation.named_scalar import NamedScalarNeuromodulation
from brain_model.subsystems.neuromodulation.learned_channels import LearnedChannelNeuromodulation

IMPLEMENTATIONS = [
    NamedScalarNeuromodulation,
]

# Not constructible yet -- see each file for what implementing it takes.
STUBS = [
    LearnedChannelNeuromodulation,
]

__all__ = [
    "NamedScalarNeuromodulation",
    "LearnedChannelNeuromodulation",
    "IMPLEMENTATIONS",
    "STUBS",
]
