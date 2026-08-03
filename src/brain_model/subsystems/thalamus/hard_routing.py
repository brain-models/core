"""
HardRoutingThalamus: top-k modality routing instead of soft gain.

This implementation is a concrete version of the hard-routing side of the
open question in `src/brain_model/subsystems/thalamus/README.md`. It chooses
only the top-k modalities according to a learned compatibility score and
zeros out the rest.

References (full entries in docs/ARCHITECTURE.md#references):
  Shazeer et al. (2017), ICLR -- sparsely-gated top-k routing, the ML
    precedent for this alternative.
  Halassa & Kastner (2017), Nat. Neurosci. 20:1669 -- thalamic contribution
    to distributed cognitive control.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import ThalamusSystem
from brain_model.core.signals import GatedSensoryState, SalienceTag, SensoryEmbedding


class HardRoutingThalamus(ThalamusSystem):
    def __init__(self, control_dim: int, modality_dims: dict[str, int], top_k: int = 1):
        super().__init__()
        self.top_k = max(1, top_k)
        self.scorers = nn.ModuleDict(
            {
                modality: nn.Bilinear(control_dim, dim, 1)
                for modality, dim in modality_dims.items()
            }
        )
        self.affective_scorers = nn.ModuleDict(
            {modality: nn.Linear(2, 1) for modality in modality_dims}
        )

    def forward(
        self,
        embeddings: dict[str, SensoryEmbedding],
        attention_control: torch.Tensor,
        affective_bias: SalienceTag | None = None,
    ) -> GatedSensoryState:
        modalities = list(embeddings.keys())
        raw_scores = torch.cat(
            [
                self.scorers[m](attention_control, embeddings[m].embedding)
                for m in modalities
            ],
            dim=-1,
        )  # (B, num_modalities)

        if affective_bias is not None:
            affect = torch.cat(
                [affective_bias.valence, affective_bias.arousal], dim=-1
            )
            raw_scores = raw_scores + torch.cat(
                [self.affective_scorers[m](affect) for m in modalities], dim=-1
            )

        k = min(self.top_k, len(modalities))
        topk_scores, topk_indices = raw_scores.topk(k, dim=-1)
        mask = torch.zeros_like(raw_scores)
        mask.scatter_(1, topk_indices, 1.0)

        modality_weights = {
            m: mask[:, i : i + 1] for i, m in enumerate(modalities)
        }
        gated_embeddings = {
            m: embeddings[m].embedding * modality_weights[m]
            for m in modalities
        }
        return GatedSensoryState(
            modality_weights=modality_weights, gated_embeddings=gated_embeddings
        )
