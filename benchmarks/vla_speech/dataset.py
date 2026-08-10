"""
Build and load the image + spoken-question dataset.

The design property that matters: **every image is asked both questions, with
different correct answers.** A model that ignores the audio and answers from
the image alone can therefore score at most about 50%, which is what makes
the question-ablation gate informative. If each image had a single question,
a strong vision-only model would look like a working VLA.

Splits are by *image*, so no image appears in two splits, and the test split
additionally uses a voice never heard in training. Two different kinds of
generalisation, separated on purpose.

What gets checked in: `features.npz` and `manifest.json`. Rendered WAVs are
not -- they are a build artifact, regenerable with `--build`, and keeping
them out means training never needs a speech synthesiser. See audio.py.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from benchmarks.vla_speech.audio import load_wav, log_mel, render
from benchmarks.vla_speech.pipeline_test_dummy.config import (
    ANSWERS, COLOURS, QUESTIONS, RATES, SHAPES, VOICE_ANSWER, VOICE_HELDOUT,
    VOICES_TRAIN, CONFIG, Config,
)


# --- images ------------------------------------------------------------------

RGB = {
    "red": (0.85, 0.15, 0.15),
    "blue": (0.15, 0.25, 0.85),
    "green": (0.15, 0.70, 0.25),
    "yellow": (0.90, 0.80, 0.10),
}


def _draw(colour: str, shape: str, size: int, rng: np.random.Generator) -> np.ndarray:
    """A shape of a colour on a dark noisy ground, with position/scale jitter."""
    img = rng.normal(0.08, 0.03, size=(3, size, size)).astype(np.float32)
    r = rng.integers(size // 5, size // 3)                       # radius
    cy = rng.integers(r + 1, size - r - 1)
    cx = rng.integers(r + 1, size - r - 1)
    ys, xs = np.mgrid[0:size, 0:size]

    if shape == "circle":
        mask = (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r
    elif shape == "square":
        mask = (np.abs(ys - cy) <= r) & (np.abs(xs - cx) <= r)
    elif shape == "triangle":
        # upward triangle: widens as we descend from the apex
        dy = ys - (cy - r)
        mask = (dy >= 0) & (dy <= 2 * r) & (np.abs(xs - cx) <= dy / 2)
    else:
        raise ValueError(f"unknown shape {shape!r}")

    for c, v in enumerate(RGB[colour]):
        img[c][mask] = v
    return np.clip(img, 0.0, 1.0)


# --- build -------------------------------------------------------------------

def build(cfg: Config) -> Path:
    """Render audio, extract features, and write the dataset. Needs macOS."""
    rng = np.random.default_rng(cfg.seed)
    wav_dir = cfg.data_dir / "wav"
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    # 1. images, each with a (colour, shape) label pair
    combos = [(c, s) for c in COLOURS for s in SHAPES]
    picks = [combos[i % len(combos)] for i in range(cfg.n_images)]
    rng.shuffle(picks)
    images = np.stack([_draw(c, s, cfg.image_size, rng) for c, s in picks])

    n_tr, n_va, n_te = cfg.split_images
    assert n_tr + n_va + n_te == cfg.n_images, "splits must cover every image"
    split_of = ["train"] * n_tr + ["val"] * n_va + ["test"] * n_te

    # 2. question audio. Train/val get the training voices with rate jitter;
    #    test gets the held-out voice only.
    q_feats: list[np.ndarray] = []
    entries: list[dict] = []
    for img_idx, ((colour, shape), split) in enumerate(zip(picks, split_of)):
        for question, kind in QUESTIONS.items():
            answer = colour if kind == "colour" else shape
            if split == "test":
                renders = [(VOICE_HELDOUT, RATES[0])]
            else:
                renders = [(v, r) for v in VOICES_TRAIN for r in RATES]
            for voice, rate in renders:
                slug = f"q{img_idx:02d}_{kind}_{voice}_{rate}"
                wav = render(question, wav_dir / f"{slug}.wav", voice=voice, rate=rate)
                mel = log_mel(load_wav(wav), cfg.n_mels, cfg.question_frames)
                entries.append({
                    "feat_idx": len(q_feats), "image_idx": img_idx, "split": split,
                    "question": question, "kind": kind, "answer": answer,
                    "voice": voice, "rate": rate,
                })
                q_feats.append(mel.numpy())

    # 3. answer audio: one canonical voice for synthesis targets, all voices
    #    for pretraining the ASR (so the decoder is voice-robust).
    answer_target = {}
    asr_feats, asr_labels = [], []
    for answer in ANSWERS:
        for voice in VOICES_TRAIN + [VOICE_HELDOUT]:
            wav = render(answer, wav_dir / f"a_{answer}_{voice}.wav", voice=voice)
            mel = log_mel(load_wav(wav), cfg.n_mels, cfg.answer_frames)
            asr_feats.append(mel.numpy())
            asr_labels.append(ANSWERS.index(answer))
            if voice == VOICE_ANSWER:
                answer_target[answer] = mel.numpy()

    # 4. normalisation stats from the training split only -- computing them
    #    over everything would leak test statistics into training.
    train_idx = [e["feat_idx"] for e in entries if e["split"] == "train"]
    stack = np.stack([q_feats[i] for i in train_idx])
    mean, std = float(stack.mean()), float(stack.std() + 1e-6)

    np.savez_compressed(
        cfg.data_dir / "features.npz",
        images=images.astype(np.float32),
        question_mel=np.stack(q_feats).astype(np.float32),
        answer_target=np.stack([answer_target[a] for a in ANSWERS]).astype(np.float32),
        asr_mel=np.stack(asr_feats).astype(np.float32),
        asr_label=np.array(asr_labels, dtype=np.int64),
    )
    manifest = {
        "config": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in asdict(cfg).items()},
        "answers": ANSWERS, "questions": list(QUESTIONS),
        "voices_train": VOICES_TRAIN, "voice_heldout": VOICE_HELDOUT,
        "voice_answer": VOICE_ANSWER,
        "norm": {"mean": mean, "std": std},
        "entries": entries,
        "counts": {
            "images": cfg.n_images,
            "unique_pairs": cfg.n_images * len(QUESTIONS),
            "rendered_question_clips": len(q_feats),
            "rendered_answer_clips": len(asr_feats),
            **{f"{s}_samples": sum(1 for e in entries if e["split"] == s)
               for s in ("train", "val", "test")},
        },
    }
    (cfg.data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return cfg.data_dir


# --- load --------------------------------------------------------------------

class Split:
    """Tensors for one split, ready to index into batches."""

    def __init__(self, images, mel, answer_idx, answer_mel, meta):
        self.images, self.mel = images, mel
        self.answer_idx, self.answer_mel = answer_idx, answer_mel
        self.meta = meta

    def __len__(self) -> int:
        return self.images.shape[0]


def load(cfg: Config) -> tuple[dict[str, Split], dict]:
    npz = np.load(cfg.data_dir / "features.npz")
    manifest = json.loads((cfg.data_dir / "manifest.json").read_text())
    mean, std = manifest["norm"]["mean"], manifest["norm"]["std"]

    images = torch.from_numpy(npz["images"])
    q_mel = (torch.from_numpy(npz["question_mel"]) - mean) / std
    a_target = (torch.from_numpy(npz["answer_target"]) - mean) / std
    index = {a: i for i, a in enumerate(manifest["answers"])}

    splits: dict[str, Split] = {}
    for name in ("train", "val", "test"):
        rows = [e for e in manifest["entries"] if e["split"] == name]
        feat = torch.tensor([r["feat_idx"] for r in rows])
        img = torch.tensor([r["image_idx"] for r in rows])
        ans = torch.tensor([index[r["answer"]] for r in rows])
        splits[name] = Split(
            images=images[img], mel=q_mel[feat],
            answer_idx=ans, answer_mel=a_target[ans], meta=rows,
        )

    asr = (torch.from_numpy(npz["asr_mel"]) - mean) / std
    manifest["_asr"] = (asr, torch.from_numpy(npz["asr_label"]))
    return splits, manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true", help="render audio and write features")
    args = ap.parse_args()
    cfg = CONFIG
    if args.build:
        out = build(cfg)
        manifest = json.loads((out / "manifest.json").read_text())
        print(f"wrote {out}")
        for k, v in manifest["counts"].items():
            print(f"  {k:26s} {v}")
    else:
        splits, manifest = load(cfg)
        for name, s in splits.items():
            print(f"{name:5s} n={len(s):3d}  images={tuple(s.images.shape)}  "
                  f"mel={tuple(s.mel.shape)}  target={tuple(s.answer_mel.shape)}")


if __name__ == "__main__":
    main()
