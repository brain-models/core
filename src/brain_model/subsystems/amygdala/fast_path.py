"""
Amygdala: fast, coarse valence/arousal tagging on a low-latency path.

Reference implementation is deliberately shallow (1 hidden layer) relative
to PosteriorCortex -- the point is asymmetric latency/depth vs. the "slow
path", not accuracy. See AmygdalaSystem docstring for the fast-path-only
vs. fast+slow-path open question.

The output is an annotation carried *alongside* the gated sensory state,
never a replacement for it (see SalienceTag). Its influence is exerted
through modulatory edges -- thalamic gain, hippocampal encoding priority,
neuromodulator levels -- not by standing in for sensory content.

References (full entries in docs/ARCHITECTURE.md#references):
  LeDoux (2000), Annu. Rev. Neurosci. 23:155 -- subcortical fast route to
    the amygdala, the source of the "fast path" framing.
  Pessoa & Adolphs (2010), Nat. Rev. Neurosci. 11:773 -- the critique of a
    single low road; the direct source of the open question above.
  Quirk, Likhtik, Pelletier & Pare (2003), J. Neurosci. 23:8800 --
    prefrontal inhibition of central-nucleus output; the basis for the
    suppressive-only regulation gate below.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import AmygdalaSystem
from brain_model.core.signals import GatedSensoryState, SalienceTag


class FastPathAmygdala(AmygdalaSystem):
    def __init__(self, total_gated_dim: int, regulation_dim: int | None = None):
        super().__init__()
        # Deliberately shallow: 1 hidden layer, mirrors "low road" latency.
        self.net = nn.Sequential(nn.Linear(total_gated_dim, 32), nn.ReLU())
        self.valence_head = nn.Linear(32, 1)
        self.arousal_head = nn.Linear(32, 1)
        # vmPFC -> intercalated cells -> central nucleus. Omit regulation_dim
        # to ablate top-down emotion regulation entirely.
        self.regulation_gate = (
            nn.Linear(regulation_dim, 1) if regulation_dim is not None else None
        )

    def forward(
        self,
        gated_state: GatedSensoryState,
        regulation: torch.Tensor | None = None,
    ) -> SalienceTag:
        combined = torch.cat(list(gated_state.gated_embeddings.values()), dim=-1)
        h = self.net(combined)
        valence = torch.tanh(self.valence_head(h))
        arousal = torch.sigmoid(self.arousal_head(h))

        if regulation is not None and self.regulation_gate is not None:
            # Gate in (0, 1): prefrontal control can dampen the affective
            # response but never manufacture one, matching the inhibitory
            # anatomy of the extinction/reappraisal pathway.
            gate = torch.sigmoid(self.regulation_gate(regulation))
            valence = valence * gate
            arousal = arousal * gate

        return SalienceTag(valence=valence, arousal=arousal)
