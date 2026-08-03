"""
Cerebellum: forward-model based error correction and timing refinement.

Reference implementation: a small supervised forward model predicting
expected feedback from the efference copy; the correction is the residual
between predicted and actual feedback (when available), or zero-centered
predicted error in predictive-only mode (no feedback yet). Generic over
"what" is being corrected -- see CerebellarCorrection docstring for the
single-vs-many-correctors open question.

References (full entries in docs/ARCHITECTURE.md#references):
  Wolpert, Miall & Kawato (1998), Trends Cogn. Sci. 2:338 -- the cerebellum
    as an internal forward model.
  Wolpert & Kawato (1998), Neural Networks 11:1317 -- multiple paired
    forward/inverse models; the source of the one-vs-many open question.
  Ito (2008), Nat. Rev. Neurosci. 9:304 -- internal models correcting
    cognitive, not only motor, computation; why this module is generic over
    what it corrects.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import CerebellumSystem
from brain_model.core.signals import CerebellarCorrection


class ForwardModelCerebellum(CerebellumSystem):
    def __init__(self, dim: int, hidden_dim: int = 64):
        super().__init__()
        self.forward_model = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, dim)
        )
        self.error_head = nn.Linear(dim, 1)

    def forward(
        self, efference_copy: torch.Tensor, feedback: torch.Tensor | None
    ) -> CerebellarCorrection:
        predicted_feedback = self.forward_model(efference_copy)
        if feedback is not None:
            correction = feedback - predicted_feedback
        else:
            # Predictive-only mode: correction is the model's own anticipated
            # adjustment relative to the efference copy.
            correction = predicted_feedback - efference_copy
        predicted_error = self.error_head(correction.abs())
        return CerebellarCorrection(correction=correction, predicted_error=predicted_error)
