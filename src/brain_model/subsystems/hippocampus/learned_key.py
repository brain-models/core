"""
LearnedKeyHippocampus: associative retrieval over a learned key space.

`RingBufferHippocampus` retrieves by raw cosine similarity between the
query and stored episodes -- a fixed, untrained metric; that implementation
is left exactly as it is (see its own docstring: storage stays a lookup
table, not something backprop touches). This implementation changes exactly
one thing: `query_proj` and `key_proj` map queries and stored episodes into
a shared, *learned* comparison space before similarity is computed, so what
counts as "similar" is fit to the task rather than fixed to the geometry
the encoders happened to produce.

Storage is still unchanged: episodes are written verbatim into the ring
buffer, not learned via backprop -- only the comparison is learned. This
keeps the fast, one-shot write property (McClelland et al. 1995) that
motivates a hippocampus-like memory in the first place, while giving the
retrieval side something to fit.

References (full entries in docs/ARCHITECTURE.md#references):
  McClelland, McNaughton & O'Reilly (1995), Psych. Rev. 102:419 --
    complementary learning systems; motivates writing raw, unlearned
    episodes rather than a compressed learned representation.
  Kumaran, Hassabis & McClelland (2016), Trends Cogn. Sci. 20:512 -- CLS
    updated for machine-learning agents, including learned key spaces for
    episodic retrieval -- the direct precedent for this implementation.
  Hasselmo (2006), Curr. Opin. Neurobiol. 16:710 -- acetylcholine setting
    the encoding/retrieval balance; same mechanism as RingBufferHippocampus.
  McGaugh (2004), Annu. Rev. Neurosci. 27:1 -- amygdala-modulated write
    priority; same mechanism as RingBufferHippocampus.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import HippocampusSystem
from brain_model.core.signals import EpisodicRecall, NeuromodulatorState


class LearnedKeyHippocampus(HippocampusSystem):
    def __init__(
        self,
        episode_dim: int,
        key_dim: int | None = None,
        capacity: int = 10_000,
        top_k: int = 8,
        priority_weight: float = 0.5,
        ach_temperature_scale: float = 1.0,
    ):
        super().__init__()
        self.episode_dim = episode_dim
        self.key_dim = key_dim or episode_dim
        self.capacity = capacity
        self.top_k = top_k
        self.priority_weight = priority_weight
        self.ach_temperature_scale = ach_temperature_scale

        # Two separate projections, not one shared one: a query ("what I'm
        # looking for") and a stored episode ("what I once saw") play
        # different roles, and tying them would force retrieval to be
        # symmetric, which there is no reason to expect.
        self.query_proj = nn.Linear(episode_dim, self.key_dim)
        self.key_proj = nn.Linear(episode_dim, self.key_dim)

        # Not nn.Parameter: identical storage discipline to
        # RingBufferHippocampus -- see that file for the rationale.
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
        # .clone(), not a bare slice: `store` participates in this step's
        # autograd graph (via key_proj below), and `write()` mutates
        # `self.memory` in place later in the *same* step (see
        # FeedforwardLoopBrain.step) -- without the clone, backward() sees a
        # buffer whose version has moved past what the graph was saved
        # against and raises. RingBufferHippocampus never hits this because
        # its retrieval path is untrained (no gradient flows through
        # `store`), so nothing needed the version to be stable.
        store = self.memory[: self._filled].clone()  # (M, D)

        q = self.query_proj(query_state)          # (B, K) -- the learned addition
        k = self.key_proj(store)                  # (M, K)
        sims = torch.nn.functional.cosine_similarity(
            q.unsqueeze(1), k.unsqueeze(0), dim=-1
        )  # (B, M), now measured in the learned key space

        scores = sims + self.priority_weight * self.priorities[: self._filled].unsqueeze(0)
        top_k_n = min(self.top_k, self._filled)
        top_scores, top_idx = torch.topk(scores, k=top_k_n, dim=-1)

        temperature = torch.ones(1, 1, device=query_state.device)
        if neuromodulators is not None:
            temperature = 1.0 + self.ach_temperature_scale * neuromodulators.acetylcholine
        weights = torch.softmax(top_scores / temperature, dim=-1)

        # Retrieval returns the raw stored episode, not its key projection --
        # the key space is only for *finding* an episode, matching
        # content-addressable memory rather than compressing what is recalled.
        top_episodes = store[top_idx]  # (B, k, D)
        retrieved = torch.einsum("bk,bkd->bd", weights, top_episodes)
        return EpisodicRecall(
            retrieved=retrieved, similarity=torch.gather(sims, 1, top_idx)
        )

    def replay(self, batch_size: int) -> torch.Tensor:
        """Uniform random replay -- identical policy to RingBufferHippocampus.
        See that file's docstring for the prioritized-replay open question,
        which applies equally here."""
        if self._filled == 0:
            return torch.zeros(0, self.episode_dim)
        idx = torch.randint(0, self._filled, (min(batch_size, self._filled),))
        return self.memory[idx]
