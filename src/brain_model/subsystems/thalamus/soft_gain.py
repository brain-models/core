"""
SoftGainThalamus: soft gain gating via a learned compatibility score
between a top-down attention_control vector (from PFC) and each modality's
embedding, softmax-normalized across modalities.

The soft-gain half of the hard-routing-vs-soft-gain open question; see
`hard_routing.py` for the alternative and ThalamusSystem for the question.

References (full entries in docs/ARCHITECTURE.md#references):
  Sherman & Guillery (2002), Phil. Trans. R. Soc. B 357:1695 -- thalamus as
    a gated relay in the flow of information to cortex.
  Halassa & Kastner (2017), Nat. Neurosci. 20:1669 -- thalamic contribution
    to distributed cognitive control.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import ThalamusSystem
from brain_model.core.signals import GatedSensoryState, SalienceTag, SensoryEmbedding


class SoftGainThalamus(ThalamusSystem):
    """Computes a scalar gain per modality via a learned compatibility score
    between attention_control and each modality embedding, then softmax
    normalizes gains across modalities (competitive gating).

    An affective bias term (amygdala -> thalamus/TRN) is added to the
    scores before normalization, so a modality tagged as aversive or
    high-arousal on the previous step competes better for gain regardless
    of where top-down attention is pointed.
    """

    def __init__(self, control_dim: int, modality_dims: dict[str, int]):
        super().__init__()
        self.scorers = nn.ModuleDict(
            {
                modality: nn.Bilinear(control_dim, dim, 1)
                for modality, dim in modality_dims.items()
            }
        )
        # (valence, arousal) -> one score bias per modality.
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
            )  # (B, 2)
            raw_scores = raw_scores + torch.cat(
                [self.affective_scorers[m](affect) for m in modalities], dim=-1
            )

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
