"""
Hippocampus: fast episodic encoding, indexing, retrieval, and replay.

Reference implementation: a fixed-capacity ring buffer of episode vectors
with cosine-similarity based soft retrieval (a minimal differentiable
neural dictionary / complementary-learning-systems-style memory).

See HippocampusSystem docstring for why write/forward/replay are kept as
separate methods.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mind_model.core.interfaces import HippocampusSystem
from mind_model.core.signals import EpisodicRecall


class RingBufferHippocampus(HippocampusSystem):
    def __init__(self, episode_dim: int, capacity: int = 10_000, top_k: int = 8):
        super().__init__()
        self.episode_dim = episode_dim
        self.capacity = capacity
        self.top_k = top_k
        # Not nn.Parameter: episodic store is not learned via backprop,
        # it's written directly (mirrors fast, one-shot hippocampal encoding
        # vs. slow synaptic-weight-based neocortical learning).
        self.register_buffer("memory", torch.zeros(capacity, episode_dim))
        self.register_buffer("timestamps", torch.zeros(capacity))
        self._write_ptr = 0
        self._filled = 0

    def write(self, episode: torch.Tensor, timestamp: float) -> None:
        if episode.dim() == 2:
            for row in episode:
                self.write(row, timestamp)
            return
        idx = self._write_ptr % self.capacity
        self.memory[idx] = episode.detach()
        self.timestamps[idx] = timestamp
        self._write_ptr += 1
        self._filled = min(self._filled + 1, self.capacity)

    def forward(self, query_state: torch.Tensor) -> EpisodicRecall:
        if self._filled == 0:
            b = query_state.shape[0]
            return EpisodicRecall(
                retrieved=torch.zeros(b, self.episode_dim, device=query_state.device),
                similarity=torch.zeros(b, self.top_k, device=query_state.device),
            )
        store = self.memory[: self._filled]  # (M, D)
        sims = torch.nn.functional.cosine_similarity(
            query_state.unsqueeze(1), store.unsqueeze(0), dim=-1
        )  # (B, M)
        k = min(self.top_k, self._filled)
        top_sims, top_idx = torch.topk(sims, k=k, dim=-1)
        weights = torch.softmax(top_sims, dim=-1)  # (B, k)
        top_episodes = store[top_idx]  # (B, k, D)
        retrieved = torch.einsum("bk,bkd->bd", weights, top_episodes)
        return EpisodicRecall(retrieved=retrieved, similarity=top_sims)

    def replay(self, batch_size: int) -> torch.Tensor:
        """Uniform random replay. OPEN QUESTION: prioritized replay weighted
        by salience/surprise (as CLS-inspired models suggest) vs. uniform --
        worth an ablation."""
        if self._filled == 0:
            return torch.zeros(0, self.episode_dim)
        idx = torch.randint(0, self._filled, (min(batch_size, self._filled),))
        return self.memory[idx]
