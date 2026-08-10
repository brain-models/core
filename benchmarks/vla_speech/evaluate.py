"""
Evaluate the trained model, and run the gates that decide whether the
pipeline is actually working.

A single accuracy number cannot distinguish "the pipeline works" from "the
model found a shortcut", so five things are reported together and read
against each other:

1. **ASR ceiling** -- the frozen decoder's accuracy on genuine synthesised
   speech. Nothing downstream can exceed this, so it is the denominator.
2. **Overfit (train)** -- can it fit 90 samples at all? A low number here
   means the gradient path is broken; everything else is then moot.
3. **Test, held-out voice** -- generalisation to an unseen image *and* an
   unheard accent.
4. **Question-ablated** -- question audio shuffled against images. This
   *must* drop. If it does not, the spoken question is being ignored and the
   model is answering from the image alone.
5. **Majority baseline** -- the most common answer's share of the split, so a
   score can be read against guessing.

Text is recovered by decoding generated audio through the frozen ASR, so
these are measurements of the produced speech, not of a token head.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn as nn

from benchmarks.harness import record
from benchmarks.vla_speech.asr import MelASRDecoder
from benchmarks.vla_speech.audio import griffin_lim, write_wav
from benchmarks.vla_speech.dataset import load
from benchmarks.vla_speech.model import VLASpeechModel
from benchmarks.vla_speech.pipeline_test_dummy.config import CONFIG
from brain_model.evaluation.speech import simple_text_metrics


def _load_model(cfg, manifest) -> tuple[VLASpeechModel, dict]:
    ckpt = torch.load(cfg.ckpt_dir / f"{cfg.name}.pt", map_location="cpu", weights_only=False)
    asr = MelASRDecoder(cfg.n_mels, cfg.answer_frames, len(manifest["answers"]), cfg.asr_hidden)
    model = VLASpeechModel(cfg, asr=asr)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.audio_encoder.parameters():
        p.requires_grad_(False)
    for p in model.asr.parameters():
        p.requires_grad_(False)
    return model, ckpt


def _score(model, split, answers: list[str]) -> dict[str, float]:
    with torch.no_grad():
        pred_mel = model(split.images, split.mel)
        text = model.decode_text(pred_mel, answers)
        refs = [answers[i] for i in split.answer_idx.tolist()]
        metrics = simple_text_metrics(text, refs)
        metrics["mel_l1"] = nn.L1Loss()(pred_mel, split.answer_mel).item()
    return metrics


def _majority(split, answers: list[str]) -> float:
    counts = torch.bincount(split.answer_idx, minlength=len(answers))
    return (counts.max() / counts.sum()).item()


def evaluate(cfg=CONFIG, write_readme: bool = False, save_audio: bool = True) -> dict:
    torch.manual_seed(cfg.seed)
    splits, manifest = load(cfg)
    answers = manifest["answers"]
    model, ckpt = _load_model(cfg, manifest)
    apparatus = ckpt.get("apparatus", {})

    train_m = _score(model, splits["train"], answers)
    test_m = _score(model, splits["test"], answers)

    # Question ablation: same images, questions rotated so each image is asked
    # about something it was not paired with.
    test = splits["test"]
    shuffled = test.mel[torch.roll(torch.arange(len(test)), shifts=1)]
    with torch.no_grad():
        abl_text = model.decode_text(model(test.images, shuffled), answers)
    refs = [answers[i] for i in test.answer_idx.tolist()]
    abl_m = simple_text_metrics(abl_text, refs)

    gates = {
        "asr_ceiling_target_voice": apparatus.get("asr_ceiling_target_voice"),
        "asr_ceiling_all_voices": apparatus.get("asr_ceiling_all_voices"),
        "audio_encoder_question_acc": apparatus.get("audio_encoder_question_acc"),
        "train_exact_match": train_m["exact_match"],
        "test_exact_match": test_m["exact_match"],
        "test_token_f1": test_m["token_f1"],
        "test_mel_l1": test_m["mel_l1"],
        "question_ablated_exact_match": abl_m["exact_match"],
        "majority_baseline_test": _majority(test, answers),
    }
    # Scored against the ceiling, not against 1.0: the frozen decoder cannot
    # read its own target voice perfectly, so 1.0 was never reachable.
    ceiling = gates.get("asr_ceiling_target_voice") or 1.0
    gates["train_fraction_of_ceiling"] = gates["train_exact_match"] / ceiling
    verdicts = {
        "fit_gate": _verdict(
            gates["train_fraction_of_ceiling"] >= 0.95,
            "reaches 95% of the decoder ceiling on data it has seen "
            "(a capacity and gradient-path check, not a generalisation claim)"),
        "text_dependency_gate": _verdict(
            gates["test_exact_match"] > gates["question_ablated_exact_match"] + 1e-9,
            "shuffling the spoken question hurts"),
        "above_majority_gate": _verdict(
            gates["test_exact_match"] > gates["majority_baseline_test"],
            "beats answering with the most common word"),
    }

    if save_audio:
        _write_samples(cfg, model, splits["test"], answers)

    result = record(
        benchmark="vla_speech/pipeline_test_dummy",
        subsystem="system",
        implementation=cfg.name,
        metrics={k: v for k, v in gates.items() if isinstance(v, (int, float))},
        seed=cfg.seed,
        preparation=cfg.name,
        parameter_count=model.trainable_parameters(),
        notes=(
            "STAGE 1 PIPELINE TEST -- 50 unique image/question pairs. Plumbing "
            "check only; the numbers carry no scientific weight. Speech I/O "
            "(mel audio encoder, ASR decoder) is pretrained on synthesised "
            "speech and frozen; the brain and the synthesis head train."
        ),
    )
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    path = result.save(root=cfg.results_dir)
    (cfg.results_dir / "gates.json").write_text(
        json.dumps({"gates": gates, "verdicts": verdicts,
                    "parameter_report": ckpt_report(ckpt, model)}, indent=2) + "\n"
    )

    _print(gates, verdicts, ckpt_report(ckpt, model), model)
    if write_readme:
        _update_readme(cfg, manifest, gates, verdicts, ckpt_report(ckpt, model), model)
        print(f"\nREADME numbers updated: {cfg.results_dir.parent / 'README.md'}")
    print(f"result JSON: {path}")
    return gates


def _verdict(passed: bool, why: str) -> str:
    return f"{'PASS' if passed else 'FAIL'} -- {why}"


def ckpt_report(ckpt: dict, model: VLASpeechModel) -> dict[str, int]:
    return model.parameter_report()


def _write_samples(cfg, model, split, answers, n: int = 3) -> None:
    """Griffin-Lim a few generated spectrograms so they can be listened to."""
    out = cfg.results_dir / "audio_samples"
    with torch.no_grad():
        mel = model(split.images[:n], split.mel[:n])
    mean, std = json.loads((cfg.data_dir / "manifest.json").read_text())["norm"].values()
    for i in range(min(n, mel.shape[0])):
        denorm = mel[i] * std + mean
        write_wav(griffin_lim(denorm, n_mels=cfg.n_mels),
                  out / f"pred_{i}_ref_{answers[split.answer_idx[i]]}.wav")


def _print(gates, verdicts, params, model) -> None:
    print("\n=== gates ===")
    for k, v in gates.items():
        print(f"  {k:32s} {v:.3f}" if isinstance(v, float) else f"  {k:32s} {v}")
    print("\n=== verdicts ===")
    for k, v in verdicts.items():
        print(f"  {k:24s} {v}")
    print("\n=== parameters ===")
    for k, v in sorted(params.items(), key=lambda kv: -kv[1]):
        print(f"  {k:32s} {v:>9,}")
    print(f"  {'TOTAL trainable':32s} {model.trainable_parameters():>9,}")


def _update_readme(cfg, manifest, gates, verdicts, params, model) -> None:
    """Replace the generated block in the stage README, so numbers never rot."""
    readme = cfg.results_dir.parent / "README.md"
    counts = manifest["counts"]
    lines = [
        "<!-- GENERATED:BEGIN -- written by evaluate.py --write-readme; do not edit by hand -->",
        "",
        "### Dataset size",
        "",
        f"| images | unique image+question pairs | rendered question clips | train | val | test |",
        f"|---|---|---|---|---|---|",
        f"| {counts['images']} | {counts['unique_pairs']} | {counts['rendered_question_clips']} "
        f"| {counts['train_samples']} | {counts['val_samples']} | {counts['test_samples']} |",
        "",
        f"Splits are by image. Test additionally uses the held-out voice "
        f"`{manifest['voice_heldout']}` (en_GB) against training voices "
        f"{', '.join('`' + v + '`' for v in manifest['voices_train'])} (en_US).",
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
    pattern = re.compile(
        r"<!-- GENERATED:BEGIN.*?<!-- GENERATED:END -->", re.DOTALL
    )
    readme.write_text(pattern.sub(block, text) if pattern.search(text)
                      else text.rstrip() + "\n\n" + block + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="dummy", choices=["dummy"])
    ap.add_argument("--write-readme", action="store_true")
    ap.add_argument("--no-audio", action="store_true")
    args = ap.parse_args()
    evaluate(CONFIG, write_readme=args.write_readme, save_audio=not args.no_audio)


if __name__ == "__main__":
    main()
