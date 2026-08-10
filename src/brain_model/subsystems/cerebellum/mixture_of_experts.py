"""
MixtureOfExpertsCerebellum: many small correctors, sparsely and dynamically
routed -- instead of one corrector sized to handle everything.

Motivation, stated precisely because the obvious analogy is close but not
exact. Cerebellar granule cells outnumber the rest of the brain's neurons
combined (~69B of the brain's ~86B, against ~16B in cortex -- Azevedo et al.
2009), organised into a very large number of near-identical, narrowly-tuned
microzones, each wired to a specific input/output channel (Apps & Garwicz,
2005). `ForwardModelCerebellum` is one corrector sized to handle everything,
which cannot reflect that structure no matter how wide it is made -- the
biological ratio comes from *replication of a simple unit*, not from one
unit being complex (see `ForwardModelCerebellum`'s parameter count next to
`GRUWorldModel`'s or `SlotBasedPrefrontal`'s for the mismatch this motivates).

That much argues for many small correctors. Whether they should be
*mixture-of-experts* sparse -- a shared pool, with a learned router
choosing which few contribute per input, as in Shazeer et al. (2017) and,
concretely, Mixtral's top-2-of-8 (Jiang et al., 2024) -- is a real
architectural choice, not a re-statement of the same idea:

  * Real cerebellar microzones are not competing for a dynamically routed
    allocation. Each is hardwired to its own channel and is (as far as is
    known) always active for that channel -- closer to a fixed modular
    ensemble than to a shared pool with input-dependent routing.
  * Sparse MoE routing is nonetheless worth having *as its own testable
    conjecture*: does letting the network learn which few correction
    specialists apply to a given efference copy outperform either one
    corrector for everything, or a fixed one-corrector-per-channel split
    that never adapts its own allocation?

This implementation is deliberately the MoE reading, not the
fixed-modular-ensemble reading, so the two stay distinguishable and each is
separately falsifiable. Each expert sees the *whole* efference copy (as in
standard MoE) rather than a hand-assigned slice of it, since this interface
carries no channel labels to slice by (`CerebellumSystem.forward` takes one
flat `(B, D)` tensor -- see the "known limitation" note below).

**Not compute-efficient by construction.** Every expert runs on every
example and the unselected ones are masked out afterward, rather than
gathering only the selected examples per expert. That is the simple,
inspectable version, appropriate at this repo's scale; a production sparse
dispatch would gather-and-scatter to actually skip the unselected experts'
compute. Swap the loop in `forward` for indexed dispatch if this is ever
run at a scale where that matters.

**Known limitation, stated plainly.** No channel/subsystem labels reach
this interface, so "expert" here means "a member of a shared pool the
router chooses among," not "the corrector for hippocampus" or "the
corrector for motor" -- that more literal per-subsystem reading would need
`CerebellumSystem.forward` to receive labelled per-subsystem efference
copies rather than one flat vector, which is a schema change (a tier-3
promotion, see docs/rfcs/) and is left as a noted next step, not done here.

References (full entries in docs/ARCHITECTURE.md#references):
  Azevedo et al. (2009), J. Comp. Neurol. 513:532 -- cerebellar vs.
    cortical neuron counts; the ratio this implementation is a response to.
  Apps & Garwicz (2005), Nat. Rev. Neurosci. 6:297 -- cerebellar
    microzone/module organisation; the neuroscience grounding for "many
    narrow parallel units" rather than "one wide unit."
  Shazeer et al. (2017), ICLR -- sparsely-gated mixture-of-experts; the
    top-k routing mechanism used here (already the precedent cited by
    HardRoutingThalamus for the same routing idea elsewhere in this repo).
  Jiang et al. (2024), arXiv:2401.04088 ("Mixtral of Experts") -- a widely
    known top-2-of-8 sparse MoE instantiation; the default expert count and
    top-k below match it for a legible reference point, not because 8 or 2
    are independently motivated.
  Wolpert, Miall & Kawato (1998), Trends Cogn. Sci. 2:338 -- the cerebellum
    as an internal forward model; unchanged from ForwardModelCerebellum.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.core.interfaces import CerebellumSystem
from brain_model.core.signals import CerebellarCorrection


class MixtureOfExpertsCerebellum(CerebellumSystem):
    def __init__(
        self,
        dim: int,
        n_experts: int = 8,
        top_k: int = 2,
        expert_hidden_dim: int = 16,
    ):
        super().__init__()
        self.dim = dim
        self.n_experts = n_experts
        self.top_k = min(top_k, n_experts)
        # Each expert is deliberately much smaller than ForwardModelCerebellum's
        # single hidden_dim=64 -- the point is many narrow specialists, not
        # one wide generalist repeated n_experts times.
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, expert_hidden_dim), nn.ReLU(inplace=True),
                nn.Linear(expert_hidden_dim, dim),
            )
            for _ in range(n_experts)
        ])
        self.router = nn.Linear(dim, n_experts)
        self.error_head = nn.Linear(dim, 1)

        # Exposed for inspection/training, not part of CerebellarCorrection:
        # the standard load-balancing auxiliary loss (Shazeer et al. 2017),
        # penalising the router for sending everything to a few experts.
        # Nothing in this repo wires it into a training loop automatically --
        # a caller that wants it adds `+ aux_weight * cerebellum.last_load_balance_loss`
        # to its own loss.
        self.last_load_balance_loss: torch.Tensor | None = None
        self.last_gate_weights: torch.Tensor | None = None  # (B, n_experts), for inspection

    def forward(
        self, efference_copy: torch.Tensor, feedback: torch.Tensor | None
    ) -> CerebellarCorrection:
        b = efference_copy.shape[0]
        gate_logits = self.router(efference_copy)                  # (B, n_experts)
        gate_probs = torch.softmax(gate_logits, dim=-1)

        top_vals, top_idx = torch.topk(gate_logits, k=self.top_k, dim=-1)  # (B, top_k)
        top_weights = torch.softmax(top_vals, dim=-1)
        sparse_weights = torch.zeros(b, self.n_experts, device=efference_copy.device)
        sparse_weights.scatter_(1, top_idx, top_weights)
        self.last_gate_weights = sparse_weights.detach()

        expert_out = torch.stack([e(efference_copy) for e in self.experts], dim=1)  # (B, n_experts, D)
        predicted_feedback = torch.einsum("be,bed->bd", sparse_weights, expert_out)

        # Switch-Transformer-style load-balance loss: n_experts * sum_e
        # (fraction of examples routed to e) * (mean router probability for e).
        # Minimised when routing is uniform across experts.
        chosen_mask = (sparse_weights > 0).float()
        fraction_dispatched = chosen_mask.mean(dim=0)          # (n_experts,)
        mean_gate_prob = gate_probs.mean(dim=0)                 # (n_experts,)
        self.last_load_balance_loss = self.n_experts * (fraction_dispatched * mean_gate_prob).sum()

        if feedback is not None:
            correction = feedback - predicted_feedback
        else:
            correction = predicted_feedback - efference_copy
        predicted_error = self.error_head(correction.abs())
        return CerebellarCorrection(correction=correction, predicted_error=predicted_error)
