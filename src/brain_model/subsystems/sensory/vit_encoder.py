from __future__ import annotations

import math
import torch
import torch.nn as nn

from brain_model.core.interfaces import SensorySubsystem
from brain_model.core.signals import SensoryEmbedding


class SimpleViT(SensorySubsystem):
    """Lightweight ViT-like encoder: patchify -> linear embed -> transformer.

    Not intended to reproduce pretrained ViT accuracy; provides a small
    transformer-based encoder for experiments without external deps.
    """

    modality = "visual"

    def __init__(self, img_size=(3, 64, 64), patch_size=16, embed_dim=128, depth=4, nhead=4, out_dim=64):
        super().__init__()
        C, H, W = img_size
        assert H % patch_size == 0 and W % patch_size == 0
        self.patch_size = patch_size
        n_patches = (H // patch_size) * (W // patch_size)
        patch_dim = C * patch_size * patch_size
        self.patch_proj = nn.Linear(patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead, dim_feedforward=embed_dim * 4)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.readout = nn.Linear(embed_dim, out_dim)

        # initialize
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> SensoryEmbedding:
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        p = self.patch_size
        # unfold into patches
        patches = x.unfold(2, p, p).unfold(3, p, p)  # B, C, n_h, n_w, p, p
        patches = patches.contiguous().view(B, C, -1, p, p)  # B, C, N, p, p
        patches = patches.permute(0, 2, 1, 3, 4).contiguous()  # B, N, C, p, p
        patches = patches.view(B, patches.shape[1], -1)  # B, N, patch_dim
        x = self.patch_proj(patches)  # B, N, E
        x = x + self.pos_embed
        # transformer expects (S, B, E)
        x_t = self.transformer(x.permute(1, 0, 2))
        x_t = x_t.permute(1, 0, 2)  # B, N, E
        x_t = self.norm(x_t)
        pooled = x_t.mean(dim=1)  # B, E
        emb = self.readout(pooled)
        return SensoryEmbedding(modality=self.modality, embedding=emb)
