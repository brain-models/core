"""Implementations of ThalamusSystem (see brain_model/core/interfaces.py).

`IMPLEMENTATIONS` is the enumeration point: adding an implementation
means adding a file, an import here, and one entry in the list. Nothing
else in the repo needs to change, and no other contributor's file is
touched. Benchmarks and tests iterate over this list rather than
hard-coding class names, so a new entry is picked up automatically.

Stubs stay listed but are excluded from IMPLEMENTATIONS -- they are
open invitations, not things that can be constructed.
"""
from __future__ import annotations

from brain_model.subsystems.thalamus.soft_gain import SoftGainThalamus
from brain_model.subsystems.thalamus.hard_routing import HardRoutingThalamus

IMPLEMENTATIONS = [
    SoftGainThalamus,
    HardRoutingThalamus,
]

STUBS = []

__all__ = [
    "SoftGainThalamus",
    "HardRoutingThalamus",
    "IMPLEMENTATIONS",
    "STUBS",
]
