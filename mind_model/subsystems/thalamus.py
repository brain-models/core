"""
Thalamus: relay + gating hub.

Reference implementation: soft gain gating via cross-attention between a
top-down "salience query" (attention_control, from PFC) and each
modality's embedding. See ThalamusSystem docstring for the
hard-routing-vs-soft-gain open question -- HardRoutingThalamus below is a
stub for the alternative, left for someone to implement/benchmark.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import ThalamusSystem
from mind_model.core.signals import GatedSensoryState, SensoryEmbedding


class SoftGainThalamus(ThalamusSystem):
    """Computes a scalar gain per modality via a learned compatibility score
    between attention_control and each modality embedding, then softmax
    normalizes gains across modalities (competitive gating).
    """

    def __init__(self, control_dim: int, modality_dims: dict[str, int]):
        super().__init__()
        self.scorers = nn.ModuleDict(
            {
                modality: nn.Bilinear(control_dim, dim, 1)
                for modality, dim in modality_dims.items()
            }
        )

    def forward(
        self,
        embeddings: dict[str, SensoryEmbedding],
        attention_control: torch.Tensor,
    ) -> GatedSensoryState:
        modalities = list(embeddings.keys())
        raw_scores = torch.cat(
            [
                self.scorers[m](attention_control, embeddings[m].embedding)
                for m in modalities
            ],
            dim=-1,
        )  # (B, num_modalities)
        gains = torch.softmax(raw_scores, dim=-1)  # competitive normalization

        modality_weights = {
            m: gains[:, i : i + 1] for i, m in enumerate(modalities)
        }
        gated_embeddings = {
            m: embeddings[m].embedding * modality_weights[m] for m in modalities
        }
        return GatedSensoryState(
            modality_weights=modality_weights, gated_embeddings=gated_embeddings
        )


class HardRoutingThalamus(ThalamusSystem):
    """STUB: alternative wiring -- top-1 (or top-k) modality routing instead
    of soft gain. Left unimplemented deliberately: a good first PR for
    someone picking up the "hard vs soft gating" open question.
    """

    def __init__(self, control_dim: int, modality_dims: dict[str, int], top_k: int = 1):
        super().__init__()
        self.top_k = top_k
        raise NotImplementedError(
            "Implement top-k hard routing and benchmark against "
            "SoftGainThalamus on a distraction/interference task "
            "(see benchmarks/README.md)."
        )
