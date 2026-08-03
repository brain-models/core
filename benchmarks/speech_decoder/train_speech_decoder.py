"""Train a simple speech-decoder head on a lightweight synthetic task.

This script is intentionally minimal and fits the current repository's
prototype nature: it uses the existing tiny reference brain, a small
speech decoder head, and a synthetic image-to-text target so the training
loop is end to end without needing a large external dataset.

Run from the repository root:
    ~/.venv/brain-model/bin/python benchmarks/speech_decoder/train_speech_decoder.py
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn as nn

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


def build_targets(labels: list[str], vocab: list[str], max_tokens: int = 8) -> torch.Tensor:
    targets = []
    for label in labels:
        token_ids = []
        for token in [label]:
            if token in vocab:
                token_ids.append(vocab.index(token))
            else:
                token_ids.append(0)
        while len(token_ids) < max_tokens:
            token_ids.append(vocab.index("<pad>"))
        targets.append(token_ids[:max_tokens])
    return torch.tensor(targets, dtype=torch.long)


def main() -> None:
    random.seed(0)
    torch.manual_seed(0)

    dims = Dims()
    brain = tiny_reference_brain(dims, vision_encoder="mlp")
    brain.eval()
    for parameter in brain.parameters():
        parameter.requires_grad_(False)
    decoder = SpeechDecoder(speech_dim=dims.speech, max_tokens=1)
    decoder.train()
    optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(10):
        optimizer.zero_grad(set_to_none=True)
        brain.reset()
        raw_inputs, labels = synthetic_visual_task(batch_size=16, dims=dims)

        with torch.no_grad():
            command = brain.step(raw_inputs, reward=torch.zeros(16, 1))

        if command.speech_command is None:
            raise RuntimeError("Speech subspace is not configured in MotorCommand")

        speech = command.speech_command.detach()
        logits = decoder(speech)
        targets = build_targets(labels, decoder.vocab, max_tokens=1)
        loss = criterion(logits[:, 0, :], targets[:, 0])
        loss.backward()
        optimizer.step()

        print(f"epoch {epoch + 1:02d} loss={loss.item():.4f}")

    with torch.no_grad():
        brain.reset()
        raw_inputs, labels = synthetic_visual_task(batch_size=4, dims=dims)
        command = brain.step(raw_inputs, reward=torch.zeros(4, 1))
        predictions = decoder.decode(command.speech_command.detach())

    print("labels:", labels)
    print("predictions:", predictions)

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speech_decoder_training_demo.txt").write_text(
        "\n".join([f"label={labels[i]} pred={predictions[i]}" for i in range(len(labels))])
    )


if __name__ == "__main__":
    main()
