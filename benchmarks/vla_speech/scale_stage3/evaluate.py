"""
Evaluate the trained model, and run the gates that decide whether the
pipeline is actually working.

Three of stage 1's five checks carry over unchanged in spirit; two don't
apply here and are dropped rather than faked:

1. **Fit gate (train)** -- train-split accuracy. Scored against 1.0 directly
   (not a fraction of some ceiling): unlike stage 1, there is no frozen
   decoder with its own error rate to be the ceiling -- this task's ground
   truth is exact by construction (see dataset.py), so a perfect classifier
   is reachable in principle.
2. **Test accuracy** -- held-out scenes.
3. **Question-ablated** -- test images paired with a shuffled (wrong)
   question. Must drop; if it doesn't, the model is answering from the
   image alone.
4. **Majority baseline** -- most common answer's share of the test split.

Dropped from stage 1: an "ASR ceiling" (no frozen decoder exists here) and
a held-out-voice generalisation split (no voices exist here) -- both were
speech-specific, not VQA-specific, so a stand-in would be reporting a
number for its own sake.
"""
from __future__ import annotations

import argparse
import json
import re

import torch
import torch.nn as nn

from benchmarks.harness import record
from benchmarks.vla_speech.scale_stage3.config import ANSWERS, CONFIG, QUESTION_VOCAB
from benchmarks.vla_speech.scale_stage3.dataset import Split, load
from benchmarks.vla_speech.scale_stage3.model import VLAScaleModel
from benchmarks.vla_speech.runtime import add_runtime_args, resolve_device, run_tag, seed_everything


def _to_device(split: Split, device: torch.device) -> Split:
    return Split(
        images=split.images.to(device), tokens=split.tokens.to(device),
        answer_idx=split.answer_idx.to(device), meta=split.meta,
    )


def _load_model(cfg, tag: str, device: torch.device) -> tuple[VLAScaleModel, dict]:
    ckpt_path = cfg.ckpt_dir / f"{cfg.name}__{tag}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {ckpt_path} -- run train.py with the same --env first"
        )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = VLAScaleModel(cfg, question_vocab=QUESTION_VOCAB, answer_vocab=ANSWERS).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def _accuracy(model, split) -> float:
    # Batched (see VLAScaleModel.forward_batched): a full-split forward at
    # stage-3 scale exhausted GPU memory outright on the first real run.
    logits = model.forward_batched(split.images, split.tokens)
    return (logits.argmax(-1) == split.answer_idx).float().mean().item()


def _majority(split) -> float:
    counts = torch.bincount(split.answer_idx, minlength=len(ANSWERS))
    return (counts.max() / counts.sum()).item()


def evaluate(
    cfg=CONFIG, write_readme: bool = False,
    device: torch.device | None = None, environment: str = "local",
    train_device: torch.device | None = None,
) -> dict:
    device = device or resolve_device("auto")
    train_device = train_device or device
    tag = run_tag(environment, train_device)

    seed_everything(cfg.seed)
    splits, manifest = load(cfg)
    splits = {name: _to_device(s, device) for name, s in splits.items()}
    model, ckpt = _load_model(cfg, tag, device)
    train_env_str = ckpt.get("environment", environment)
    train_device_str = ckpt.get("device", train_device.type)

    train_acc = _accuracy(model, splits["train"])
    test_acc = _accuracy(model, splits["test"])

    test = splits["test"]
    shuffled_tokens = test.tokens[torch.roll(torch.arange(len(test), device=device), shifts=1)]
    abl_logits = model.forward_batched(test.images, shuffled_tokens)
    abl_acc = (abl_logits.argmax(-1) == test.answer_idx).float().mean().item()

    gates = {
        "train_exact_match": train_acc,
        "test_exact_match": test_acc,
        "question_ablated_exact_match": abl_acc,
        "majority_baseline_test": _majority(test),
    }
    verdicts = {
        "fit_gate": _verdict(
            gates["train_exact_match"] >= 0.95,
            "reaches 95% train accuracy (a capacity and gradient-path check, "
            "not a generalisation claim)"),
        "question_dependency_gate": _verdict(
            gates["test_exact_match"] > gates["question_ablated_exact_match"] + 1e-9,
            "shuffling the question hurts"),
        "above_majority_gate": _verdict(
            gates["test_exact_match"] > gates["majority_baseline_test"],
            "beats answering with the most common word"),
    }

    result = record(
        benchmark="vla_speech/scale_stage3",
        subsystem="system",
        implementation=f"{cfg.name}__{tag}",
        metrics={k: v for k, v in gates.items() if isinstance(v, (int, float))},
        seed=cfg.seed,
        preparation=cfg.name,
        parameter_count=model.trainable_parameters(),
        environment=train_env_str,
        device=train_device_str,
        notes=(
            "STAGE 3 -- image + text question -> text answer, on a locally "
            "generated CLEVR-style compositional VQA dataset (see dataset.py "
            "for why this is not the original CLEVR download). DINOv2 vision "
            "is frozen; the text encoder, world model, hippocampus, basal "
            "ganglia, cerebellum, and answer head all train. "
            f"Trained on environment={train_env_str!r} device={train_device_str!r}; "
            f"evaluated on device={device.type!r}."
        ),
    )
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    path = result.save(root=cfg.results_dir)
    (cfg.results_dir / f"gates__{tag}.json").write_text(
        json.dumps({"gates": gates, "verdicts": verdicts,
                    "environment": train_env_str, "device": train_device_str,
                    "parameter_report": model.parameter_report()}, indent=2) + "\n"
    )

    _print(gates, verdicts, model.parameter_report(), model, tag)
    if write_readme:
        _update_readme(cfg, manifest, gates, verdicts, model.parameter_report(), model, tag)
        print(f"\nREADME numbers updated: {cfg.results_dir.parent / 'README.md'}")
    print(f"result JSON: {path}")
    return gates


def _verdict(passed: bool, why: str) -> str:
    return f"{'PASS' if passed else 'FAIL'} -- {why}"


def _print(gates, verdicts, params, model, tag: str) -> None:
    print(f"\n=== gates (run={tag}) ===")
    for k, v in gates.items():
        print(f"  {k:32s} {v:.3f}" if isinstance(v, float) else f"  {k:32s} {v}")
    print("\n=== verdicts ===")
    for k, v in verdicts.items():
        print(f"  {k:24s} {v}")
    print("\n=== parameters ===")
    for k, v in sorted(params.items(), key=lambda kv: -kv[1]):
        print(f"  {k:40s} {v:>10,}")
    print(f"  {'TOTAL trainable':40s} {model.trainable_parameters():>10,}")


def _update_readme(cfg, manifest, gates, verdicts, params, model, tag: str) -> None:
    readme = cfg.results_dir.parent / "README.md"
    counts = manifest["counts"]
    lines = [
        f"<!-- GENERATED:BEGIN -- written by evaluate.py --write-readme (run={tag}); "
        "do not edit by hand -->",
        "",
        f"_Numbers below are from run `{tag}`._",
        "",
        "### Dataset size",
        "",
        "| scenes | questions | train | val | test | attribute | count | existence |",
        "|---|---|---|---|---|---|---|---|",
        f"| {counts['scenes']} | {counts['questions']} | {counts['train_samples']} "
        f"| {counts['val_samples']} | {counts['test_samples']} "
        f"| {counts['attribute_questions']} | {counts['count_questions']} "
        f"| {counts['existence_questions']} |",
        "",
        "### Parameter count",
        "",
        "| component | params |",
        "|---|---|",
    ]
    for k, v in sorted(params.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{k}` | {v:,} |")
    lines += [
        f"| **total trainable** | **{model.trainable_parameters():,}** |",
        "",
        "### Evaluation",
        "",
        "| metric | value |",
        "|---|---|",
    ]
    for k, v in gates.items():
        lines.append(f"| {k} | {v:.3f} |" if isinstance(v, float) else f"| {k} | {v} |")
    lines += ["", "| gate | verdict |", "|---|---|"]
    for k, v in verdicts.items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "<!-- GENERATED:END -->"]
    block = "\n".join(lines)

    text = readme.read_text()
    pattern = re.compile(r"<!-- GENERATED:BEGIN.*?<!-- GENERATED:END -->", re.DOTALL)
    readme.write_text(pattern.sub(block, text) if pattern.search(text)
                      else text.rstrip() + "\n\n" + block + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-readme", action="store_true")
    add_runtime_args(ap)
    ap.add_argument("--train-device", default=None, choices=[None, "auto", "cpu", "cuda", "mps"])
    args = ap.parse_args()
    evaluate(CONFIG, write_readme=args.write_readme,
              device=resolve_device(args.device), environment=args.env,
              train_device=resolve_device(args.train_device) if args.train_device else None)


if __name__ == "__main__":
    main()
