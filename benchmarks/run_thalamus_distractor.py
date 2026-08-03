"""Benchmark runner for thalamus distraction/interference tasks.

This is a minimal prototype benchmark following benchmarks/README.md:
compare `SoftGainThalamus` and `HardRoutingThalamus` on a simple task with
one relevant modality and two distractors.

It writes a provenance-rich JSON result via `benchmarks.harness.record()` so
future comparison tables can be built from checked-in JSON rather than
notebook output.
"""
from __future__ import annotations

import random
import torch

from benchmarks.harness import record
from brain_model.preparations import Dims, tiny_reference_brain, tiny_reference_hard_routing_brain


def fake_task(batch_size: int, dims: Dims) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Creates a dummy distraction task.

    The task is not meaningful beyond exercising the thalamus wiring and
    producing a stable forward-pass metric. One modality is designated
    "task-relevant" and has a separable label signal; the others are noise.
    """
    raw_inputs = {
        "visual": torch.randn(batch_size, 3, 64, 64),
        "auditory": torch.randn(batch_size, 512),
        "somatosensory": torch.randn(batch_size, 6, 16),
    }
    labels = torch.randint(0, 2, (batch_size, 1), dtype=torch.float32)
    raw_inputs["visual"] += labels.view(batch_size, 1, 1, 1)
    return raw_inputs, labels


def run_benchmark(
    preparation_name: str,
    brain_builder,
    dims: Dims,
    steps: int = 5,
    batch_size: int = 8,
    seed: int = 0,
) -> None:
    torch.manual_seed(seed)
    random.seed(seed)

    brain = brain_builder(dims)
    brain.reset()

    raw_inputs, labels = fake_task(batch_size, dims)
    command = brain.step(raw_inputs, reward=torch.randn(batch_size, 1))

    metrics = {
        "command_mean": float(command.command.mean().item()),
        "command_std": float(command.command.std().item()),
        "params": sum(p.numel() for p in brain.parameters() if p.requires_grad),
    }

    result = record(
        benchmark="thalamus/distractor",
        subsystem="thalamus",
        implementation=preparation_name,
        metrics=metrics,
        seed=seed,
        preparation=preparation_name,
        parameter_count=metrics["params"],
        notes="Dummy distraction benchmark: not task-valid, only forward-pass and parameter count.",
    )
    path = result.save(root="benchmarks/results")
    print(f"Saved result to {path}")


if __name__ == "__main__":
    dims = Dims()
    run_benchmark("tiny_reference", lambda d: tiny_reference_brain(d), dims)
    run_benchmark(
        "tiny_reference_hard_routing",
        lambda d: tiny_reference_hard_routing_brain(d, top_k=1),
        dims,
    )
