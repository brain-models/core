"""
Motor / execution layer: converts a selected action + cerebellar
correction into final actuator commands.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import MotorSystem
from mind_model.core.signals import CerebellarCorrection, MotorCommand, SelectedAction


class LinearMotorSystem(MotorSystem):
    def __init__(self, action_dim: int, actuator_dim: int):
        super().__init__()
        self.project = nn.Linear(action_dim, actuator_dim)

    def forward(
        self, selected: SelectedAction, correction: CerebellarCorrection
    ) -> MotorCommand:
        base_command = self.project(selected.action)
        # correction is defined in actuator-dim space (see CerebellarCorrection)
        return MotorCommand(command=base_command + correction.correction)
