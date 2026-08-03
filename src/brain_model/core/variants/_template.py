"""
Template for a signal/interface variant. Copy this file, rename it after
the conjecture, and fill in the VARIANT block.

Delete this docstring and write a real one: what the variant claims, and
what evidence would settle it.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

VARIANT = {
    # Short slug, matching the filename.
    "name": "template",
    # Canonical types in signals.py / interfaces.py this stands opposite to.
    "alternative_to": [],
    # One sentence: the claim, and whose. Cite it if it comes from a paper.
    "conjecture": "",
    # proposed | implemented | benchmarked | promoted | retired
    "status": "proposed",
    # Canonical SCHEMA_VERSION this was written against.
    "since_schema": 1,
    # What result would make this the canonical type, or kill it. Be
    # specific enough that someone else could run it.
    "decided_by": "",
    # Implementations and architectures using it, once they exist.
    "used_by": [],
}


@dataclass
class TemplateSignal:
    """Replace with the variant type. Document shapes as `(B, ...)`, and say
    explicitly how this differs from the canonical type it replaces --
    a reader arriving here has already read the canonical one."""

    placeholder: torch.Tensor
