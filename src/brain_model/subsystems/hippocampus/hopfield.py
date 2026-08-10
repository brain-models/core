"""
HopfieldHippocampus: retrieval as a modern Hopfield network update.

Ramsauer et al. (2020) show that one step of the continuous modern-Hopfield
energy-minimisation update is exactly one step of attention:

    retrieved = softmax(beta * Q K^T) V

which is what `RingBufferHippocampus` already computes (Q = query, K = V =
the stored episodes themselves, `beta` = the inverse of the ACh-scaled
temperature). So this is not a different retrieval mechanism from the ring
buffer -- it is the same mechanism made explicit as a Hopfield update, plus
two things a single softmax pass does not give you:

1. **Separate key and value projections** (`key_proj`, `value_proj`), the
   same addition as `LearnedKeyHippocampus`, but here it falls directly out
   of the Hopfield formulation rather than being a generic "learn a metric"
   move.
2. **Multiple update steps.** Feeding the retrieved vector back in as the
   next query and repeating the update converges towards a fixed point of
   the energy landscape -- an attractor state in the classical Hopfield
   sense (Hopfield, 1982), rather than a single blend of the current top
   matches. `n_steps=1` recovers plain content-addressable retrieval, the
   same computation as the ring buffer with learned keys; `n_steps>1` is the
   behaviour this implementation actually adds, and the thing to ablate
   against `n_steps=1` to see whether iterating buys anything on a given
   task.

The update runs over the *entire* stored memory, not a top-k subset, because
restricting it first would depart from the Hopfield formulation being
implemented; `top_k` only limits what similarity scores are reported for
inspection and comparability with the other hippocampus implementations.

Storage is unchanged from RingBufferHippocampus: episodes are written
verbatim, not learned.

References (full entries in docs/ARCHITECTURE.md#references):
  Ramsauer et al. (2020), arXiv:2008.02217 ("Hopfield Networks is All You
    Need") -- modern continuous Hopfield networks as one step of attention,
    and iterating the update to a fixed point.
  Hopfield (1982), PNAS 79:2554 -- classical associative memory as an
    energy-minimising attractor network; the origin of "iterate to a fixed
    point" used here.
  McClelland, McNaughton & O'Reilly (1995), Psych. Rev. 102:419 --
    complementary learning systems; motivates unlearned, verbatim storage.
  Hasselmo (2006), Curr. Opin. Neurobiol. 16:710 -- acetylcholine setting
    the encoding/retrieval balance; folded in here as the Hopfield inverse
    temperature, same mechanism as RingBufferHippocampus.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import HippocampusSystem
from brain_model.core.signals import EpisodicRecall, NeuromodulatorState


class HopfieldHippocampus(HippocampusSystem):
    def __init__(
        self,
        episode_dim: int,
        key_dim: int | None = None,
        capacity: int = 10_000,
        top_k: int = 8,
        n_steps: int = 1,
        beta: float = 1.0,
        priority_weight: float = 0.5,
        ach_temperature_scale: float = 1.0,
    ):
        super().__init__()
        self.episode_dim = episode_dim
        self.key_dim = key_dim or episode_dim
        self.capacity = capacity
        self.top_k = top_k
        self.n_steps = max(1, n_steps)
        self.beta = beta
        self.priority_weight = priority_weight
        self.ach_temperature_scale = ach_temperature_scale

        self.query_proj = nn.Linear(episode_dim, self.key_dim)
        self.key_proj = nn.Linear(episode_dim, self.key_dim)
        self.value_proj = nn.Linear(episode_dim, episode_dim)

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
        # Identical to RingBufferHippocampus.write -- storage discipline is
        # not part of what this implementation varies.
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
        store = self.memory[: self._filled]     # (M, D)
        keys = self.key_proj(store)              # (M, K)
        values = self.value_proj(store)          # (M, D)

        temperature = torch.ones(1, 1, device=query_state.device)
        if neuromodulators is not None:
            temperature = 1.0 + self.ach_temperature_scale * neuromodulators.acetylcholine
        beta = self.beta / temperature

        q = self.query_proj(query_state)          # (B, K); updated each step
        retrieved = query_state.new_zeros(query_state.shape[0], self.episode_dim)
        for _ in range(self.n_steps):
            logits = beta * (q @ keys.T)                                          # (B, M)
            logits = logits + self.priority_weight * self.priorities[: self._filled].unsqueeze(0)
            weights = torch.softmax(logits, dim=-1)                                 # full-memory Hopfield update
            retrieved = weights @ values                                             # (B, D)
            q = self.query_proj(retrieved)                                             # feed back in for the next step

        # Similarity is reported in the learned key space, restricted to
        # top-k, so it reads comparably to the other implementations even
        # though the update itself ran over the full memory.
        final_sims = torch.nn.functional.cosine_similarity(
            self.query_proj(query_state).unsqueeze(1), keys.unsqueeze(0), dim=-1
        )
        top_k_n = min(self.top_k, self._filled)
        top_sims, _ = torch.topk(final_sims, k=top_k_n, dim=-1)
        return EpisodicRecall(retrieved=retrieved, similarity=top_sims)

    def replay(self, batch_size: int) -> torch.Tensor:
        """Uniform random replay -- identical policy to RingBufferHippocampus."""
        if self._filled == 0:
            return torch.zeros(0, self.episode_dim)
        idx = torch.randint(0, self._filled, (min(batch_size, self._filled),))
        return self.memory[idx]
