"""
Hippocampus: fast episodic encoding, indexing, retrieval, and replay.

Reference implementation: a fixed-capacity ring buffer of episode vectors
with cosine-similarity based soft retrieval (a minimal differentiable
neural dictionary / complementary-learning-systems-style memory).

See HippocampusSystem docstring for why write/forward/replay are kept as
separate methods.

Two modulatory inputs are wired in: acetylcholine sets the
encoding-vs-retrieval balance at recall time, and an amygdala-driven
priority sets encoding strength at write time.

References (full entries in docs/ARCHITECTURE.md#references):
  McClelland, McNaughton & O'Reilly (1995), Psych. Rev. 102:419 --
    complementary learning systems; the fast-episodic (here) vs.
    slow-statistical (PosteriorCortex) split.
  Hasselmo (2006), Curr. Opin. Neurobiol. 16:710 -- acetylcholine setting
    the balance between encoding and consolidation/retrieval; the basis
    for the ACh-scaled retrieval temperature below.
  McGaugh (2004), Annu. Rev. Neurosci. 27:1 -- basolateral amygdala
    modulation of memory consolidation; the basis for write priority.
  Kumaran, Hassabis & McClelland (2016), Trends Cogn. Sci. 20:512 -- CLS
    updated for machine-learning agents.
  Olafsdottir, Bush & Barry (2018), Curr. Biol. 28:R37 -- hippocampal
    replay in memory and planning.
  Schaul et al. (2016), ICLR -- prioritized experience replay; the
    comparison point for the uniform replay implemented below.
  Graves et al. (2016), Nature 538:471 -- differentiable read/write to an
    external memory, a richer alternative to this ring buffer.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import HippocampusSystem
from brain_model.core.signals import EpisodicRecall, NeuromodulatorState


class RingBufferHippocampus(HippocampusSystem):
    def __init__(
        self,
        episode_dim: int,
        capacity: int = 10_000,
        top_k: int = 8,
        priority_weight: float = 0.5,
        ach_temperature_scale: float = 1.0,
    ):
        super().__init__()
        self.episode_dim = episode_dim
        self.capacity = capacity
        self.top_k = top_k
        # How much an episode's encoding priority boosts its retrieval score,
        # and how strongly acetylcholine flattens retrieval.
        self.priority_weight = priority_weight
        self.ach_temperature_scale = ach_temperature_scale
        # Not nn.Parameter: episodic store is not learned via backprop,
        # it's written directly (mirrors fast, one-shot hippocampal encoding
        # vs. slow synaptic-weight-based cortical learning).
        self.register_buffer("memory", torch.zeros(capacity, episode_dim))
        self.register_buffer("timestamps", torch.zeros(capacity))
        self.register_buffer("priorities", torch.ones(capacity))
        self._write_ptr = 0
        self._filled = 0

    def write(
        self,
        episode: torch.Tensor,
        timestamp: float,
        priority: torch.Tensor | float = 1.0,
    ) -> None:
        if episode.dim() == 2:
            for i, row in enumerate(episode):
                row_priority = (
                    priority[i] if isinstance(priority, torch.Tensor) and priority.dim() > 0
                    else priority
                )
                self.write(row, timestamp, row_priority)
            return
        idx = self._write_ptr % self.capacity
        self.memory[idx] = episode.detach()
        self.timestamps[idx] = timestamp
        self.priorities[idx] = float(
            priority.detach().reshape(-1)[0] if isinstance(priority, torch.Tensor) else priority
        )
        self._write_ptr += 1
        self._filled = min(self._filled + 1, self.capacity)

    def forward(
        self,
        query_state: torch.Tensor,
        neuromodulators: NeuromodulatorState | None = None,
    ) -> EpisodicRecall:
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
        # Strongly-encoded (e.g. emotionally arousing) episodes are
        # preferentially retrieved -- the amygdala -> hippocampus edge.
        scores = sims + self.priority_weight * self.priorities[: self._filled].unsqueeze(0)

        k = min(self.top_k, self._filled)
        top_scores, top_idx = torch.topk(scores, k=k, dim=-1)

        # High acetylcholine = encoding mode: recurrent retrieval is
        # suppressed, so the readout flattens towards an uninformative
        # average rather than a sharp recall (Hasselmo).
        temperature = torch.ones(1, 1, device=query_state.device)
        if neuromodulators is not None:
            temperature = 1.0 + self.ach_temperature_scale * neuromodulators.acetylcholine
        weights = torch.softmax(top_scores / temperature, dim=-1)  # (B, k)

        top_episodes = store[top_idx]  # (B, k, D)
        retrieved = torch.einsum("bk,bkd->bd", weights, top_episodes)
        # `similarity` stays the raw cosine similarity, not the
        # priority-boosted score, so downstream analysis sees the actual
        # match quality rather than the modulated ranking.
        return EpisodicRecall(
            retrieved=retrieved, similarity=torch.gather(sims, 1, top_idx)
        )

    def replay(self, batch_size: int) -> torch.Tensor:
        """Uniform random replay. OPEN QUESTION: prioritized replay weighted
        by salience/surprise (as CLS-inspired models suggest) vs. uniform --
        worth an ablation. `self.priorities` now records per-episode
        encoding strength, so that ablation is a one-line change here."""
        if self._filled == 0:
            return torch.zeros(0, self.episode_dim)
        idx = torch.randint(0, self._filled, (min(batch_size, self._filled),))
        return self.memory[idx]
