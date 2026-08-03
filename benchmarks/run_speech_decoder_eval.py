"""Benchmark runner for speech-decoded image+text evaluation.

This script is intentionally lightweight and uses a synthetic image+label
task to exercise the speech subspace of the motor output. The goal is to
show how the decoded speech part can be scored with text-match metrics.
"""
from __future__ import annotations

import random

import torch

from benchmarks.harness import record
from brain_model.evaluation.speech import simple_text_metrics
from brain_model.preparations import Dims, tiny_reference_brain
from brain_model.subsystems.motor.speech_decoder import SpeechDecoder


LABELS = ["cat", "dog", "red", "blue"]


def synthetic_visual_task(batch_size: int, dims: Dims) -> tuple[dict[str, torch.Tensor], list[str]]:
    raw_inputs = {
        "visual": torch.randn(batch_size, 3, 64, 64),
        "auditory": torch.zeros(batch_size, 512),
        "somatosensory": torch.zeros(batch_size, 6, 16),
    }
    labels: list[str] = []
    for i in range(batch_size):
        label = random.choice(LABELS)
        labels.append(label)
        if label == "cat":
            raw_inputs["visual"][i, 0, :16, :16] += 1.0
        elif label == "dog":
            raw_inputs["visual"][i, 1, 0:16, :16] += 1.0
        elif label == "red":
            raw_inputs["visual"][i, 0, :, :] += 0.5
        elif label == "blue":
            raw_inputs["visual"][i, 2, :, :] += 0.5
    return raw_inputs, labels


def run_benchmark(
    preparation_name: str,
    brain_builder,
    dims: Dims,
    steps: int = 1,
    batch_size: int = 8,
    seed: int = 0,
) -> None:
    torch.manual_seed(seed)
    random.seed(seed)

    brain = brain_builder(dims)
    brain.reset()
    decoder = SpeechDecoder(speech_dim=dims.speech)

    raw_inputs, references = synthetic_visual_task(batch_size, dims)
    command = brain.step(raw_inputs, reward=torch.randn(batch_size, 1))
    if command.speech_command is None:
        raise RuntimeError("Speech subspace is not configured in MotorCommand")

    predictions = decoder.decode(command.speech_command)
    metrics = simple_text_metrics(predictions, references)
    metrics["params"] = sum(p.numel() for p in brain.parameters() if p.requires_grad)
    metrics["speech_dim"] = dims.speech

    print(f"References: {references}")
    print(f"Predictions: {predictions}")
    print(f"Metrics: {metrics}")

    result = record(
        benchmark="speech/decoder_image_text",
        subsystem="system",
        implementation=preparation_name,
        metrics=metrics,
        seed=seed,
        preparation=preparation_name,
        parameter_count=metrics["params"],
        notes=(
            "Synthetic image+text benchmark. Uses speech decoder to map the motor "
            "speech subspace into token strings, then scores exact match and "
            "token F1 against a small synthetic vocabulary."
        ),
    )
    path = result.save(root="benchmarks/results")
    print(f"Saved result to {path}")


if __name__ == "__main__":
    dims = Dims()
    run_benchmark("tiny_reference", lambda d: tiny_reference_brain(d), dims)
