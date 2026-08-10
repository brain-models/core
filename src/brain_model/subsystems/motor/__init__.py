"""Implementations of MotorSystem (see brain_model/core/interfaces.py).

`IMPLEMENTATIONS` is the enumeration point: adding an implementation
means adding a file, an import here, and one entry in the list. Nothing
else in the repo needs to change, and no other contributor's file is
touched. Benchmarks and tests iterate over this list rather than
hard-coding class names, so a new entry is picked up automatically.

Stubs stay listed but are excluded from IMPLEMENTATIONS -- they are
open invitations, not things that can be constructed.
"""
from __future__ import annotations

from brain_model.subsystems.motor.linear import LinearMotorSystem
from brain_model.subsystems.motor.speech_decoder import SpeechDecoder
from brain_model.subsystems.motor.speech_synth import SpeechSynthHead
from brain_model.subsystems.motor.text_decoder import TextAnswerHead

IMPLEMENTATIONS = [
    LinearMotorSystem,
]

# SpeechDecoder, SpeechSynthHead and TextAnswerHead are output heads, not
# MotorSystem implementations, so they are exported but stay out of
# IMPLEMENTATIONS -- which enumerates things that can fill the motor slot.
__all__ = [
    "LinearMotorSystem",
    "SpeechDecoder",
    "SpeechSynthHead",
    "TextAnswerHead",
    "IMPLEMENTATIONS",
]
