"""Signal and interface variants -- alternatives to the canonical contracts
in `signals.py` / `interfaces.py`, coexisting with them under their own
names so that no conjecture has to break existing architectures.

See README.md in this folder for when to write one and how to name it.

Variants are imported explicitly by the architectures that use them; this
module only enumerates them, so that tooling and docs can list what
alternatives are live without importing every one.
"""
from __future__ import annotations

VARIANT_MODULES = [
    "brain_model.core.variants.control_only_wm",
]


def load_variants() -> dict[str, dict]:
    """Return {variant name -> VARIANT metadata} for every live variant.

    Used by docs and benchmark reporting to answer "what alternative
    contracts exist, and what would settle each one".
    """
    import importlib

    out = {}
    for path in VARIANT_MODULES:
        meta = getattr(importlib.import_module(path), "VARIANT", None)
        if meta is not None:
            out[meta["name"]] = meta
    return out
