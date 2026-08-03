"""brain-model: an open, modular, brain-inspired end-to-end system.

See docs/ARCHITECTURE.md for the block diagram, class diagram, and the
research thesis behind this decomposition; CONTRIBUTING.md for how to add
a subsystem implementation, an architecture, or a signal variant.

Only the abstract contract is re-exported here. Architectures are imported
explicitly from `brain_model.architectures` and ready-to-run brains from
`brain_model.preparations`, so that importing the package does not commit
you to one wiring.
"""
from brain_model.brain import Brain
from brain_model.core.signals import SCHEMA_VERSION

__all__ = ["Brain", "SCHEMA_VERSION"]
