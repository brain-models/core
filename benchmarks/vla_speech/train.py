"""
Train the brain to speak the answer.

Loss is **L1 on the spectrogram** -- the model's job is to produce the audio
of the right word, not to classify it. A small auxiliary cross-entropy through
the *frozen* ASR decoder is added on top, which pushes the generated mel
towards being decodable rather than merely close on average. Because the
decoder is frozen, that auxiliary term cannot be gamed by the pair agreeing
on a private code.

What this fixes relative to the original demo, concretely:

* the brain trains (it was `eval()` with `requires_grad_(False)` throughout)
* the speech latent is not detached
* one fixed dataset with real splits, instead of freshly-random batches
* the head is checkpointed, so evaluation scores the model that was trained

Runs unmodified on CPU, CUDA, or Apple Silicon MPS -- see runtime.py. This
file has no GCP-specific code and imports nothing cloud-related; a GCP job
just runs this same command with `--env gcp_vertex --device cuda`. See
benchmarks/vla_speech/gcp/ for the (separate, optional) submission tooling.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn as nn

from benchmarks.vla_speech.asr import pretrain_asr, pretrain_audio_encoder
from benchmarks.vla_speech.dataset import Split, load
from benchmarks.vla_speech.model import VLASpeechModel
from benchmarks.vla_speech.pipeline_test_dummy.config import CONFIG, QUESTIONS
from benchmarks.vla_speech.runtime import add_runtime_args, resolve_device, run_tag, seed_everything


def _to_device(split: Split, device: torch.device) -> Split:
    return Split(
        images=split.images.to(device), mel=split.mel.to(device),
        answer_idx=split.answer_idx.to(device), answer_mel=split.answer_mel.to(device),
        meta=split.meta,
    )


def build_frozen_apparatus(
    cfg, manifest, splits, device: torch.device
) -> tuple[nn.Module, dict[str, float]]:
    """Pretrain and freeze the ASR decoder and the audio encoder."""
    asr_mel, asr_label = manifest["_asr"]
    asr_mel, asr_label = asr_mel.to(device), asr_label.to(device)
    # Answer clips were written answer-major (for answer: for voice: ...), so
    # the target voice's rows are a fixed stride through the stack.
    voices = manifest["voices_train"] + [manifest["voice_heldout"]]
    v = voices.index(manifest["voice_answer"])
    target_rows = [a * len(voices) + v for a in range(len(manifest["answers"]))]
    asr, ceilings = pretrain_asr(
        asr_mel, asr_label, n_answers=len(manifest["answers"]),
        hidden=cfg.asr_hidden, epochs=cfg.asr_epochs, seed=cfg.seed,
        target_voice_rows=target_rows,
    )

    model = VLASpeechModel(cfg, asr=asr).to(device)
    q_list = list(QUESTIONS)
    train_split = splits["train"]
    q_idx = torch.tensor([q_list.index(r["question"]) for r in train_split.meta])
    enc_stats = pretrain_audio_encoder(
        model.audio_encoder, train_split.mel, q_idx,
        n_questions=len(q_list), epochs=cfg.enc_pretrain_epochs, seed=cfg.seed,
    )
    return model, {**ceilings, **enc_stats}


def train(
    cfg=CONFIG, verbose: bool = True,
    device: torch.device | None = None, environment: str = "local",
) -> dict:
    device = device or resolve_device("auto")
    tag = run_tag(environment, device)

    seed_everything(cfg.seed)
    splits, manifest = load(cfg)
    splits = {name: _to_device(s, device) for name, s in splits.items()}
    model, apparatus = build_frozen_apparatus(cfg, manifest, splits, device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=cfg.lr)
    l1, ce = nn.L1Loss(), nn.CrossEntropyLoss()
    tr, va = splits["train"], splits["val"]

    # Select on decoded accuracy, not mel L1. They diverge: L1 is dominated
    # by easy silent regions, so its best epoch can be hundreds of epochs
    # before the point where the audio actually becomes decodable.
    best = {"val_acc": -1.0, "val_loss": float("inf"), "epoch": -1}
    cfg.ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.ckpt_dir / f"{cfg.name}__{tag}.pt"
    history: list[dict] = []
    started = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        order = torch.randperm(len(tr), device=device)
        epoch_loss = 0.0
        for start in range(0, len(tr), cfg.batch_size):
            sel = order[start:start + cfg.batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(tr.images[sel], tr.mel[sel])
            loss = l1(pred, tr.answer_mel[sel])
            if cfg.aux_text_weight > 0:
                loss = loss + cfg.aux_text_weight * ce(model.asr(pred), tr.answer_idx[sel])
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(sel)
        epoch_loss /= len(tr)

        model.eval()
        with torch.no_grad():
            val_pred = model(va.images, va.mel)
            val_loss = l1(val_pred, va.answer_mel).item()
            val_acc = (model.asr(val_pred).argmax(-1) == va.answer_idx).float().mean().item()
        history.append({"epoch": epoch, "train_loss": epoch_loss,
                        "val_loss": val_loss, "val_acc": val_acc})

        better = (val_acc > best["val_acc"]) or (
            val_acc == best["val_acc"] and val_loss < best["val_loss"]
        )
        if better:
            best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch}
            torch.save({
                "model": model.state_dict(), "config_name": cfg.name,
                "epoch": epoch, "apparatus": apparatus,
                "environment": environment, "device": device.type,
            }, ckpt_path)

        if verbose and (epoch % 50 == 0 or epoch == cfg.epochs - 1):
            print(f"epoch {epoch:4d}  train_l1+aux={epoch_loss:.4f}  "
                  f"val_l1={val_loss:.4f}  val_acc={val_acc:.2f}")

    elapsed = time.time() - started
    summary = {
        **apparatus,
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
        print(f"frozen apparatus: {apparatus}")
        print(f"best val at epoch {best['epoch']} "
              f"(acc={best['val_acc']:.2f}, l1={best['val_loss']:.4f}) "
              f"in {elapsed:.1f}s -> {ckpt_path}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="dummy", choices=["dummy"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--aux", type=float, default=None,
                    help="weight on the decodability CE through the frozen ASR")
    add_runtime_args(ap)
    args = ap.parse_args()
    cfg = CONFIG
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.aux is not None:
        cfg.aux_text_weight = args.aux
    train(cfg, device=resolve_device(args.device), environment=args.env)


if __name__ == "__main__":
    main()
