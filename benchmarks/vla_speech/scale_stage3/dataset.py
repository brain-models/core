"""
Build and load the image + text-question compositional VQA dataset.

**Not the original CLEVR download.** Johnson et al. (2017)'s CLEVR is a
~18GB release of rendered Blender scenes; pulling it requires a stable
external download and a decision about which HuggingFace/TFDS mirror is
actually current, neither of which this repo commits to without verifying
first. What CLEVR is *for* in this benchmark -- synthetic scenes with
unambiguous, programmatically-computed ground truth, testing compositional
image+language reasoning rather than world knowledge -- is fully
reproducible with a much smaller, self-contained generator: multi-object
scenes (colour x shape x size), three question templates (attribute
lookup, counting, existence), and answers computed directly from the scene
description, so there is never a labelling question.

**To swap in the real CLEVR release later**: replace `_generate_scene` +
`_generate_questions` below with a loader over CLEVR's `scenes.json` +
`questions.json` (its answers are already a small closed vocabulary, same
shape as `ANSWERS` here), keep `Split`/`load()`/the tokenizer as they are,
and widen `QUESTION_VOCAB` to CLEVR's actual question vocabulary. Nothing
in model.py, train.py, or evaluate.py refers to how the scene was rendered.

Design property carried over from stage 1: **every scene is asked more
than one question, of different kinds**, so a model that only looks at the
image (never using the question) cannot do well on questions whose answers
differ per-question for the same scene (count vs. existence vs. attribute
lookup) -- the same purpose stage 1's colour/shape question pair served.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from benchmarks.vla_speech.scale_stage3.config import (
    ANSWERS, COLOURS, COUNT_WORDS, QUESTION_MAX_LEN, QUESTION_VOCAB,
    SHAPES, SIZES, YES_NO, CONFIG, Config,
)

RGB = {
    "red": (0.85, 0.15, 0.15), "blue": (0.15, 0.25, 0.85),
    "green": (0.15, 0.70, 0.25), "yellow": (0.90, 0.80, 0.10),
    "purple": (0.55, 0.20, 0.75), "cyan": (0.15, 0.75, 0.80),
}
SIZE_RADIUS = {"small": (0.06, 0.09), "large": (0.11, 0.15)}  # fraction of canvas


# --- scene generation --------------------------------------------------------

def _draw_object(img: np.ndarray, colour: str, shape: str, cx: float, cy: float, r: float) -> None:
    size = img.shape[1]
    cy_px, cx_px, r_px = cy * size, cx * size, r * size
    ys, xs = np.mgrid[0:size, 0:size]
    if shape == "circle":
        mask = (ys - cy_px) ** 2 + (xs - cx_px) ** 2 <= r_px * r_px
    elif shape == "square":
        mask = (np.abs(ys - cy_px) <= r_px) & (np.abs(xs - cx_px) <= r_px)
    elif shape == "triangle":
        dy = ys - (cy_px - r_px)
        mask = (dy >= 0) & (dy <= 2 * r_px) & (np.abs(xs - cx_px) <= dy / 2)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    for c, v in enumerate(RGB[colour]):
        img[c][mask] = v


def _generate_scene(cfg: Config, rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """A noisy background with 3-6 non-overlapping objects, placed on a grid
    of cells with jitter -- avoids an expensive explicit overlap check while
    still preventing objects from occluding each other."""
    img = rng.normal(0.08, 0.03, size=(3, cfg.image_size, cfg.image_size)).astype(np.float32)
    n = rng.integers(cfg.min_objects, cfg.max_objects + 1)
    grid = int(np.ceil(np.sqrt(cfg.max_objects))) + 1
    cells = [(r, c) for r in range(grid) for c in range(grid)]
    rng.shuffle(cells)

    objects = []
    for i in range(n):
        row, col = cells[i]
        cy = (row + 0.5) / grid + rng.uniform(-0.05, 0.05)
        cx = (col + 0.5) / grid + rng.uniform(-0.05, 0.05)
        colour = rng.choice(COLOURS)
        shape = rng.choice(SHAPES)
        size = rng.choice(SIZES)
        r = rng.uniform(*SIZE_RADIUS[size])
        _draw_object(img, colour, shape, cx, cy, r)
        objects.append({"colour": colour, "shape": shape, "size": size})
    return np.clip(img, 0.0, 1.0), objects


def _generate_questions(objects: list[dict], rng: np.random.Generator, n_wanted: int) -> list[dict]:
    """Attribute-lookup, counting, and existence templates -- each answer is
    computed directly from `objects`, so ground truth is never ambiguous.
    Attribute-lookup is only emitted when its (size, shape) pair is unique
    in the scene, since "the small circle" has no single referent otherwise.
    """
    questions: list[dict] = []

    unique_size_shape = [
        o for o in objects
        if sum(1 for o2 in objects if o2["size"] == o["size"] and o2["shape"] == o["shape"]) == 1
    ]
    if unique_size_shape:
        o = rng.choice(unique_size_shape)
        questions.append({
            "text": f"what color is the {o['size']} {o['shape']}",
            "answer": o["colour"], "kind": "attribute",
        })

    colour = rng.choice(COLOURS)
    count = sum(1 for o in objects if o["colour"] == colour)
    questions.append({
        "text": f"how many {colour} objects are there",
        "answer": COUNT_WORDS[min(count, len(COUNT_WORDS) - 1)], "kind": "count",
    })

    size, colour, shape = rng.choice(SIZES), rng.choice(COLOURS), rng.choice(SHAPES)
    exists = any(o["size"] == size and o["colour"] == colour and o["shape"] == shape for o in objects)
    questions.append({
        "text": f"is there a {size} {colour} {shape}",
        "answer": "yes" if exists else "no", "kind": "existence",
    })

    while len(questions) < n_wanted:
        questions.append(questions[rng.integers(0, len(questions))])
    return questions[:n_wanted]


def _tokenize(text: str) -> list[int]:
    index = {w: i for i, w in enumerate(QUESTION_VOCAB)}
    unk = index["<unk>"]
    ids = [index.get(w, unk) for w in text.split()]
    ids = ids[:QUESTION_MAX_LEN]
    return ids + [index["<pad>"]] * (QUESTION_MAX_LEN - len(ids))


# --- build -------------------------------------------------------------------

def build(cfg: Config) -> Path:
    """Generate scenes + questions and write features.npz + manifest.json.
    No external download, no macOS-only step -- runs anywhere torch runs."""
    rng = np.random.default_rng(cfg.seed)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    n_tr = int(cfg.n_scenes * cfg.split_scenes[0])
    n_va = int(cfg.n_scenes * cfg.split_scenes[1])
    split_of = ["train"] * n_tr + ["val"] * n_va + ["test"] * (cfg.n_scenes - n_tr - n_va)

    images, entries = [], []
    answer_index = {a: i for i, a in enumerate(ANSWERS)}
    for scene_idx, split in enumerate(split_of):
        img, objects = _generate_scene(cfg, rng)
        images.append(img)
        for q in _generate_questions(objects, rng, cfg.questions_per_scene):
            entries.append({
                "scene_idx": scene_idx, "split": split,
                "question": q["text"], "kind": q["kind"], "answer": q["answer"],
                "answer_idx": answer_index[q["answer"]],
                "tokens": _tokenize(q["text"]),
            })

    np.savez_compressed(
        cfg.data_dir / "features.npz",
        images=np.stack(images).astype(np.float32),
        tokens=np.array([e["tokens"] for e in entries], dtype=np.int64),
        scene_idx=np.array([e["scene_idx"] for e in entries], dtype=np.int64),
        answer_idx=np.array([e["answer_idx"] for e in entries], dtype=np.int64),
    )
    manifest = {
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "answers": ANSWERS, "question_vocab": QUESTION_VOCAB,
        "entries": entries,
        "counts": {
            "scenes": cfg.n_scenes,
            "questions": len(entries),
            **{f"{s}_samples": sum(1 for e in entries if e["split"] == s)
               for s in ("train", "val", "test")},
            **{f"{k}_questions": sum(1 for e in entries if e["kind"] == k)
               for k in ("attribute", "count", "existence")},
        },
    }
    (cfg.data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return cfg.data_dir


# --- load --------------------------------------------------------------------

class Split:
    def __init__(self, images, tokens, answer_idx, meta):
        self.images, self.tokens, self.answer_idx, self.meta = images, tokens, answer_idx, meta

    def __len__(self) -> int:
        return self.images.shape[0]


def load(cfg: Config) -> tuple[dict[str, Split], dict]:
    npz = np.load(cfg.data_dir / "features.npz")
    manifest = json.loads((cfg.data_dir / "manifest.json").read_text())

    images = torch.from_numpy(npz["images"])
    tokens = torch.from_numpy(npz["tokens"])
    answer_idx_all = torch.from_numpy(npz["answer_idx"])
    scene_idx_all = torch.from_numpy(npz["scene_idx"])

    splits: dict[str, Split] = {}
    for name in ("train", "val", "test"):
        rows = [i for i, e in enumerate(manifest["entries"]) if e["split"] == name]
        rows_t = torch.tensor(rows)
        splits[name] = Split(
            images=images[scene_idx_all[rows_t]],
            tokens=tokens[rows_t],
            answer_idx=answer_idx_all[rows_t],
            meta=[manifest["entries"][i] for i in rows],
        )
    return splits, manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--n-scenes", type=int, default=None)
    args = ap.parse_args()
    cfg = CONFIG
    if args.n_scenes is not None:
        cfg.n_scenes = args.n_scenes
    if args.build:
        out = build(cfg)
        manifest = json.loads((out / "manifest.json").read_text())
        print(f"wrote {out}")
        for k, v in manifest["counts"].items():
            print(f"  {k:26s} {v}")
    else:
        splits, manifest = load(cfg)
        for name, s in splits.items():
            print(f"{name:5s} n={len(s):4d}  images={tuple(s.images.shape)}  tokens={tuple(s.tokens.shape)}")


if __name__ == "__main__":
    main()
