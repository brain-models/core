"""
Motor / execution layer: converts a selected action + cerebellar
correction into final actuator commands.

Reference (full entry in docs/ARCHITECTURE.md#references):
  Wolpert & Kawato (1998), Neural Networks 11:1317 -- paired forward and
    inverse models; this layer is the inverse-model half, kept separate
    from the Cerebellum's forward model.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import MotorSystem
from brain_model.core.signals import CerebellarCorrection, MotorCommand, SelectedAction


class LinearMotorSystem(MotorSystem):
    def __init__(self, action_dim: int, actuator_dim: int, speech_dim: int = 0):
        super().__init__()
        if speech_dim < 0 or speech_dim > actuator_dim:
            raise ValueError("speech_dim must be between 0 and actuator_dim")
        self.project = nn.Linear(action_dim, actuator_dim)
        self.speech_dim = speech_dim

    def forward(
        self, selected: SelectedAction, correction: CerebellarCorrection
    ) -> MotorCommand:
        base_command = self.project(selected.action)
        command = base_command + correction.correction
        return MotorCommand.from_command(command, speech_dim=self.speech_dim)
