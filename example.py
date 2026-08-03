"""
Smoke test: run every architecture on random dummy input and check the
wiring holds together. Not a training script and not a benchmark -- the
numbers it prints are meaningless by construction.

All three brains use identical subsystems and differ only in whether
prefrontal cortex reads the posterior-cortex latent directly, through a
capacity-limited workspace, or through a parameter-free bypass. That is
the is-the-bottleneck-necessary question in docs/ARCHITECTURE.md; settling
it needs a real task, see benchmarks/README.md.

    pip install -e .
    python example.py
"""
from __future__ import annotations

import time
import torch

from brain_model.preparations import Dims, tiny_reference_brain, tiny_workspace_brain


def run(brain, dims: Dims, steps: int = 5, batch_size: int = 4) -> tuple[float, dict[str, int]]:
    """Run `steps` forward steps and return average forward time and param counts."""
    brain.reset()

    # Reuse the same random inputs for timing stability
    raw_inputs = {
        "visual": torch.randn(batch_size, 3, 64, 64),
        "auditory": torch.randn(batch_size, 512),
        "somatosensory": torch.randn(batch_size, 6, 16),
    }

    # Warmup
    _ = brain.step(raw_inputs, reward=torch.randn(batch_size, 1))

    start = time.time()
    last_command = None
    for t in range(steps):
        last_command = brain.step(raw_inputs, reward=torch.randn(batch_size, 1))
    elapsed = time.time() - start
    avg_time = elapsed / steps

    # Print a small per-step summary
    if last_command is not None:
        print(
            f"  last step: motor command shape = {tuple(last_command.command.shape)}, "
            f"mean = {last_command.command.mean().item():.4f}"
        )

    counts = brain.parameter_counts()
    total = sum(counts.values())
    print(f"  {total:,} parameters across {len(counts)} subsystems")
    print(f"  avg forward time per step: {avg_time*1000:.2f} ms")
    return avg_time, counts


if __name__ == "__main__":
    dims = Dims()

    builds = [
        ("MLP (default)", lambda d: tiny_reference_brain(d)),
        ("CNN (VGGCNNEncoder)", lambda d: tiny_reference_brain(d, vision_encoder="cnn")),
        ("ViT (SimpleViT)", lambda d: tiny_reference_brain(d, vision_encoder="vit")),
    ]

    for name, build in builds:
        torch.manual_seed(0)  # identical initialisation for every wiring
        print(f"\n{name}")
        brain = build(dims)
        run(brain, dims)
