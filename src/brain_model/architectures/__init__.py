"""Whole-system wirings. One file per architecture.

An architecture composes the same set of subsystems in a different order,
or puts something different on the critical path. Unlike a subsystem
implementation, a wiring is a claim about the decomposition itself, so
these live in-tree rather than in contrib: the value comes from having them
side by side and runnable on the same benchmark.

They are also small -- the reference wiring is ~150 lines, most of it
comments explaining why each edge exists.

`ARCHITECTURES` is the enumeration point, same convention as a subsystem
package's IMPLEMENTATIONS.
"""
from __future__ import annotations

from brain_model.architectures.feedforward_loop import FeedforwardLoopBrain
from brain_model.architectures.workspace_centric import WorkspaceCentricBrain

ARCHITECTURES = [
    FeedforwardLoopBrain,
    WorkspaceCentricBrain,
]

__all__ = ["FeedforwardLoopBrain", "WorkspaceCentricBrain", "ARCHITECTURES"]
