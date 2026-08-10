"""
Train the brain to answer the question about the scene.

Loss is **cross-entropy over the closed answer vocabulary**, directly on
`TextAnswerHead`'s logits -- unlike stage 1, there is no frozen output
apparatus to train through, since there is no acoustic intermediate to
decode. This makes stage 3's training loop simpler than stage 1's, not
harder, despite the larger model: no apparatus pretraining step, no
auxiliary loss weighting to sweep.

Runs unmodified on CPU, CUDA, or Apple Silicon MPS -- see runtime.py. Same
`--env`/`--device` split as stage 1: this file has no GCP-specific code.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn

from benchmarks.vla_speech.scale_stage3.config import ANSWERS, CONFIG, QUESTION_VOCAB
from benchmarks.vla_speech.scale_stage3.dataset import Split, load
from benchmarks.vla_speech.scale_stage3.model import VLAScaleModel
from benchmarks.vla_speech.runtime import add_runtime_args, resolve_device, run_tag, seed_everything


def _to_device(split: Split, device: torch.device) -> Split:
    return Split(
        images=split.images.to(device), tokens=split.tokens.to(device),
        answer_idx=split.answer_idx.to(device), meta=split.meta,
    )


def train(
    cfg=CONFIG, verbose: bool = True,
    device: torch.device | None = None, environment: str = "local",
) -> dict:
    device = device or resolve_device("auto")
    tag = run_tag(environment, device)

    seed_everything(cfg.seed)
    splits, manifest = load(cfg)
    splits = {name: _to_device(s, device) for name, s in splits.items()}

    model = VLAScaleModel(cfg, question_vocab=QUESTION_VOCAB, answer_vocab=ANSWERS).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=cfg.lr)
    ce = nn.CrossEntropyLoss()
    tr, va = splits["train"], splits["val"]

    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": -1}
    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.ckpt_dir / f"{cfg.name}__{tag}.pt"
    history: list[dict] = []
    started = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        order = torch.randperm(len(tr), device=device)
        epoch_loss = 0.0
        grad_norm_sum, grad_norm_max = 0.0, 0.0
        n_batches = 0
        for start in range(0, len(tr), cfg.batch_size):
            sel = order[start:start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(tr.images[sel], tr.tokens[sel])
            loss = ce(logits, tr.answer_idx[sel])
            loss.backward()
            # Clipped, logged, not just clipped: the pre-clip norm is what
            # would show a spike right before a collapse like the one
            # documented in README.md -- clipping alone would hide that
            # signal by construction (the post-clip norm is capped by design).
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip_norm).item()
            grad_norm_sum += grad_norm
            grad_norm_max = max(grad_norm_max, grad_norm)
            n_batches += 1
            opt.step()
            epoch_loss += loss.item() * len(sel)
        epoch_loss /= len(tr)

        model.eval()
        # Batched, not one shot: a full split forward at stage-3 scale
        # (thousands of examples) can exceed GPU memory outright -- see
        # VLAScaleModel.forward_batched's docstring.
        val_logits = model.forward_batched(va.images, va.tokens, batch_size=cfg.batch_size)
        val_loss = ce(val_logits, va.answer_idx).item()
        val_acc = (val_logits.argmax(-1) == va.answer_idx).float().mean().item()
        history.append({"epoch": epoch, "train_loss": epoch_loss,
                        "val_loss": val_loss, "val_acc": val_acc,
                        "grad_norm_mean": grad_norm_sum / n_batches,
                        "grad_norm_max": grad_norm_max})

        # Select on accuracy, not loss -- stage 1's README documents why
        # this matters (a lower-loss checkpoint can still be a worse
        # classifier); the same gap can appear here in principle even
        # though cross-entropy tracks accuracy more directly than mel L1 did.
        better = (val_acc > best["val_acc"]) or (
            val_acc == best["val_acc"] and val_loss < best["val_loss"]
        )
        if better:
            best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch}
            torch.save({
                "model": model.state_dict(), "config_name": cfg.name,
                "epoch": epoch, "environment": environment, "device": device.type,
            }, ckpt_path)

        if verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
            print(f"epoch {epoch:4d}  train_ce={epoch_loss:.4f}  "
                  f"val_ce={val_loss:.4f}  val_acc={val_acc:.2f}  "
                  f"grad_norm(mean/max)={grad_norm_sum / n_batches:.2f}/{grad_norm_max:.2f}")

    elapsed = time.time() - started
    summary = {
        "environment": environment, "device": device.type,
        "best_epoch": best["epoch"], "best_val_loss": best["val_loss"],
        "best_val_acc": best.get("val_acc"),
        "train_seconds": round(elapsed, 1),
        "trainable_params": model.trainable_parameters(),
        "parameter_report": model.parameter_report(),
        "checkpoint": str(ckpt_path),
    }
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    (cfg.results_dir / f"train_history__{tag}.json").write_text(
        json.dumps({"summary": summary, "history": history}, indent=2) + "\n"
    )
    if verbose:
        print(f"\nenvironment={environment} device={device}")
        print(f"best val at epoch {best['epoch']} "
              f"(acc={best['val_acc']:.2f}, ce={best['val_loss']:.4f}) "
              f"in {elapsed:.1f}s -> {ckpt_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=None)
    add_runtime_args(ap)
    args = ap.parse_args()
    cfg = CONFIG
    if args.epochs is not None:
        cfg.epochs = args.epochs
    train(cfg, device=resolve_device(args.device), environment=args.env)


if __name__ == "__main__":
    main()
