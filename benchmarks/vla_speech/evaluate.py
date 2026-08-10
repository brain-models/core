"""
Evaluate the trained model, and run the gates that decide whether the
pipeline is actually working.

A single accuracy number cannot distinguish "the pipeline works" from "the
model found a shortcut", so five things are reported together and read
against each other:

1. **ASR ceiling** -- the frozen decoder's accuracy on genuine synthesised
   speech. Nothing downstream can exceed this, so it is the denominator.
2. **Fit gate (train)** -- fraction of that ceiling reached on data the
   model has seen. A capacity/gradient-path check, not a generalisation claim.
3. **Test, held-out voice** -- generalisation to an unseen image *and* an
   unheard accent.
4. **Question-ablated** -- question audio shuffled against images. This
   *must* drop. If it does not, the spoken question is being ignored and the
   model is answering from the image alone.
5. **Majority baseline** -- the most common answer's share of the split, so a
   score can be read against guessing.

Text is recovered by decoding generated audio through the frozen ASR, so
these are measurements of the produced speech, not of a token head.

Like train.py, this file has no GCP-specific code -- --env only selects
which checkpoint/result files to read and write; --device only controls
what hardware this process runs evaluation on, and the two are independent
(a checkpoint trained with --env gcp_vertex can be evaluated with
--device cpu on a laptop that has no GPU at all).
"""
from __future__ import annotations

import argparse
import json
import re

import torch
import torch.nn as nn

from benchmarks.harness import record
from benchmarks.vla_speech.asr import MelASRDecoder
from benchmarks.vla_speech.audio import griffin_lim, write_wav
from benchmarks.vla_speech.dataset import Split, load
from benchmarks.vla_speech.model import VLASpeechModel
from benchmarks.vla_speech.pipeline_test_dummy.config import CONFIG
from benchmarks.vla_speech.runtime import add_runtime_args, resolve_device, run_tag, seed_everything
from brain_model.evaluation.speech import simple_text_metrics


def _to_device(split: Split, device: torch.device) -> Split:
    return Split(
        images=split.images.to(device), mel=split.mel.to(device),
        answer_idx=split.answer_idx.to(device), answer_mel=split.answer_mel.to(device),
        meta=split.meta,
    )


def _load_model(cfg, manifest, tag: str, device: torch.device) -> tuple[VLASpeechModel, dict]:
    ckpt_path = cfg.ckpt_dir / f"{cfg.name}__{tag}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {ckpt_path} -- run train.py with the same --env "
            f"first (tag={tag!r} comes from --env, independent of --device)"
        )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    asr = MelASRDecoder(cfg.n_mels, cfg.answer_frames, len(manifest["answers"]), cfg.asr_hidden)
    model = VLASpeechModel(cfg, asr=asr).to(device)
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


def evaluate(
    cfg=CONFIG, write_readme: bool = False, save_audio: bool = True,
    device: torch.device | None = None, environment: str = "local",
    train_device: torch.device | None = None,
) -> dict:
    """`device` is what hardware this call uses; `train_device` (defaults to
    `device`) is what the checkpoint being loaded was trained on, since those
    can differ -- e.g. evaluating a GCP-trained checkpoint on a laptop with
    no GPU at all. `train_device`, not `device`, decides which checkpoint and
    which output files this call reads and writes."""
    device = device or resolve_device("auto")
    train_device = train_device or device
    tag = run_tag(environment, train_device)

    seed_everything(cfg.seed)
    splits, manifest = load(cfg)
    splits = {name: _to_device(s, device) for name, s in splits.items()}
    answers = manifest["answers"]
    model, ckpt = _load_model(cfg, manifest, tag, device)
    apparatus = ckpt.get("apparatus", {})
    # Strings read back from the checkpoint's own record of how it was
    # trained -- distinct from the `train_device` torch.device parameter
    # above (already consumed, into `tag`), kept separate to avoid confusing
    # the two.
    train_env_str = ckpt.get("environment", environment)
    train_device_str = ckpt.get("device", train_device.type)

    train_m = _score(model, splits["train"], answers)
    test_m = _score(model, splits["test"], answers)

    # Question ablation: same images, questions rotated so each image is asked
    # about something it was not paired with.
    test = splits["test"]
    shuffled = test.mel[torch.roll(torch.arange(len(test), device=device), shifts=1)]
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
        _write_samples(cfg, model, splits["test"], answers, tag)

    result = record(
        benchmark="vla_speech/pipeline_test_dummy",
        subsystem="system",
        implementation=f"{cfg.name}__{tag}",
        metrics={k: v for k, v in gates.items() if isinstance(v, (int, float))},
        seed=cfg.seed,
        preparation=cfg.name,
        parameter_count=model.trainable_parameters(),
        environment=train_env_str,
        device=train_device_str,
        notes=(
            "STAGE 1 PIPELINE TEST -- 50 unique image/question pairs. Plumbing "
            "check only; the numbers carry no scientific weight. Speech I/O "
            "(mel audio encoder, ASR decoder) is pretrained on synthesised "
            "speech and frozen; the brain and the synthesis head train. "
            f"Trained on environment={train_env_str!r} device={train_device_str!r}; "
            f"evaluated on device={device.type!r}."
        ),
    )
    cfg.results_dir.mkdir(parents=True, exist_ok=True)
    path = result.save(root=cfg.results_dir)
    (cfg.results_dir / f"gates__{tag}.json").write_text(
        json.dumps({"gates": gates, "verdicts": verdicts, "environment": train_env_str,
                    "device": train_device_str,
                    "parameter_report": ckpt_report(ckpt, model)}, indent=2) + "\n"
    )

    _print(gates, verdicts, ckpt_report(ckpt, model), model, tag)
    if write_readme:
        _update_readme(cfg, manifest, gates, verdicts, ckpt_report(ckpt, model), model, tag)
        print(f"\nREADME numbers updated: {cfg.results_dir.parent / 'README.md'}")
    print(f"result JSON: {path}")
    return gates


def _verdict(passed: bool, why: str) -> str:
    return f"{'PASS' if passed else 'FAIL'} -- {why}"


def ckpt_report(ckpt: dict, model: VLASpeechModel) -> dict[str, int]:
    return model.parameter_report()


def _write_samples(cfg, model, split, answers, tag: str, n: int = 3) -> None:
    """Griffin-Lim a few generated spectrograms so they can be listened to.

    Moved to CPU before Griffin-Lim/`write_wav`: both eventually call
    `.numpy()`, which requires a CPU tensor -- a GPU-trained, GPU-evaluated
    run would otherwise fail here even though everything upstream is
    correctly on-device.
    """
    out = cfg.results_dir / "audio_samples" / tag
    with torch.no_grad():
        mel = model(split.images[:n], split.mel[:n]).cpu()
    mean, std = json.loads((cfg.data_dir / "manifest.json").read_text())["norm"].values()
    for i in range(min(n, mel.shape[0])):
        denorm = mel[i] * std + mean
        write_wav(griffin_lim(denorm, n_mels=cfg.n_mels),
                  out / f"pred_{i}_ref_{answers[split.answer_idx[i]]}.wav")


def _print(gates, verdicts, params, model, tag: str) -> None:
    print(f"\n=== gates (run={tag}) ===")
    for k, v in gates.items():
        print(f"  {k:32s} {v:.3f}" if isinstance(v, float) else f"  {k:32s} {v}")
    print("\n=== verdicts ===")
    for k, v in verdicts.items():
        print(f"  {k:24s} {v}")
    print("\n=== parameters ===")
    for k, v in sorted(params.items(), key=lambda kv: -kv[1]):
        print(f"  {k:32s} {v:>9,}")
    print(f"  {'TOTAL trainable':32s} {model.trainable_parameters():>9,}")


def _update_readme(cfg, manifest, gates, verdicts, params, model, tag: str) -> None:
    """Replace the generated block in the stage README, so numbers never rot.

    The README documents one canonical run at a time (stamped with which
    `run=` it reflects); numbers from other environments live in their own
    tagged files under results/ rather than being inlined here -- see
    "Comparing environments" in the README for where to find them.
    """
    readme = cfg.results_dir.parent / "README.md"
    counts = manifest["counts"]
    lines = [
        f"<!-- GENERATED:BEGIN -- written by evaluate.py --write-readme (run={tag}); "
        "do not edit by hand -->",
        "",
        f"_Numbers below are from run `{tag}`. Other environments' results are in "
        f"`results/*__<run>.json` -- see [../README.md#comparing-environments]"
        f"(../README.md#comparing-environments)._",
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
    add_runtime_args(ap)
    ap.add_argument("--train-device", default=None, choices=[None, "auto", "cpu", "cuda", "mps"],
                    help="device the checkpoint being evaluated was TRAINED on "
                         "(defaults to --device); use this to evaluate a checkpoint "
                         "on different hardware than it was trained on")
    args = ap.parse_args()
    evaluate(CONFIG, write_readme=args.write_readme, save_audio=not args.no_audio,
              device=resolve_device(args.device), environment=args.env,
              train_device=resolve_device(args.train_device) if args.train_device else None)


if __name__ == "__main__":
    main()
