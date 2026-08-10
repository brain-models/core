"""Implementations of SensorySubsystem (see brain_model/core/interfaces.py).

`IMPLEMENTATIONS` is the enumeration point: adding an implementation
means adding a file, an import here, and one entry in the list. Nothing
else in the repo needs to change, and no other contributor's file is
touched. Benchmarks and tests iterate over this list rather than
hard-coding class names, so a new entry is picked up automatically.

Stubs stay listed but are excluded from IMPLEMENTATIONS -- they are
open invitations, not things that can be constructed.
"""
from __future__ import annotations

from brain_model.subsystems.sensory.mlp_encoders import (
    MLPVisionEncoder,
    MLPAudioEncoder,
    MLPSomatosensoryEncoder,
)
from brain_model.subsystems.sensory.cnn_encoder import VGGCNNEncoder
from brain_model.subsystems.sensory.vit_encoder import SimpleViT
from brain_model.subsystems.sensory.mel_spec import MelSpecAudioEncoder

IMPLEMENTATIONS = [
    MLPVisionEncoder,
    VGGCNNEncoder,
    SimpleViT,
    MLPAudioEncoder,
    MelSpecAudioEncoder,
    MLPSomatosensoryEncoder,
]

__all__ = [
    "MLPVisionEncoder",
    "VGGCNNEncoder",
    "SimpleViT",
    "MLPAudioEncoder",
    "MelSpecAudioEncoder",
    "MLPSomatosensoryEncoder",
    "IMPLEMENTATIONS",
]
