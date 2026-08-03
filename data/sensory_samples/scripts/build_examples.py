"""Build small synthetic sensory dataset and synthetic motor targets.

Produces `processed/train.npz` and `processed/test.npz` with keys
`visual`, `auditory`, `somatosensory`, `motor`.

Run:
    python data/sensory_samples/scripts/build_examples.py

This script is intentionally dependency-light (numpy + torch).
"""
from __future__ import annotations

import os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(__file__))
OUT_DIR = os.path.join(ROOT, "processed")
os.makedirs(OUT_DIR, exist_ok=True)

# Conventions (match preparations defaults)
IMG_C, IMG_H, IMG_W = 3, 64, 64
AUDIO_S = 512
SOM_N, SOM_T = 6, 16
ACTUATOR_D = 32

def make_split(n_samples: int, seed: int = 0):
    rng = np.random.RandomState(seed)
    visual = rng.randn(n_samples, IMG_C, IMG_H, IMG_W).astype(np.float32)
    auditory = rng.randn(n_samples, AUDIO_S).astype(np.float32)
    somato = rng.randn(n_samples, SOM_N, SOM_T).astype(np.float32)

    # Synthetic ground-truth motor: linear projection from concatenated
    # pooled features. We'll pool visual by spatial mean, somato by time mean.
    vis_pooled = visual.mean(axis=(2, 3))  # (N, C)
    som_pooled = somato.mean(axis=2)  # (N, N_sensors)
    concat = np.concatenate([vis_pooled, auditory, som_pooled], axis=1)

    # Random linear map + tanh nonlinearity produces targets in [-1,1]
    W = rng.randn(concat.shape[1], ACTUATOR_D).astype(np.float32)
    b = rng.randn(ACTUATOR_D).astype(np.float32)
    motor = np.tanh(concat.dot(W) + b)

    return {
        "visual": visual,
        "auditory": auditory,
        "somatosensory": somato,
        "motor": motor,
    }


def main():
    train = make_split(256, seed=0)
    test = make_split(64, seed=1)
    np.savez_compressed(os.path.join(OUT_DIR, "train.npz"), **train)
    np.savez_compressed(os.path.join(OUT_DIR, "test.npz"), **test)
    print("Wrote:")
    print(" ", os.path.join(OUT_DIR, "train.npz"))
    print(" ", os.path.join(OUT_DIR, "test.npz"))


if __name__ == "__main__":
    main()
