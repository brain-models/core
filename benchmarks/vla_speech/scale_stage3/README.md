# Stage 3 — image + text question → text answer, at scale

> **⚠ Wiring smoke test checked in here, not a result.** The numbers below
> are from 60 scenes / 15 epochs on a laptop CPU, with the **real** frozen
> DINOv2 ViT-S/14 backbone (see "Known issues" for a `torch.hub` gotcha hit
> and fixed along the way). They exist to prove the pipeline runs end to
> end with the locked-in stage-3 components, not to claim anything about
> the architecture. The real run needs a few thousand scenes on an actual
> GPU — see "Scaling to the real run" below.

## Why this task, not the original stage-1/2 speech task

Stage 1/2 proved image + spoken question → generated speech → (frozen
decoder) → text works end to end. Stage 3 changes the *task* on purpose:
a from-scratch **action**-output VLA (image + text → continuous/discretized
robot actions, e.g. Octo/RT-1-style) would need a simulator or robot to
evaluate online success rate, and offline action-MSE alone was judged a
weaker signal for this project's actual question (does a structured,
subsystem-decomposed brain do something a monolith wouldn't) than a
task this repo can evaluate immediately and completely. Image + text
question → **text** answer keeps that question answerable with stage 1's
exact-match/ablation-gate machinery, unchanged in spirit, while scaling
every component up. See the parent `../README.md`'s stage table.

## Task

```
image ────────────> DINOv2FrozenEncoder (frozen) ──┐
                                                    ├─> Brain.step ─> MotorCommand.speech
question text ─> GRUTextEncoder (from scratch) ────┘        (128-wide latent)
                                                                    │
                                                        TextAnswerHead (trained)
                                                                    │
                                                          predicted answer  ◄── loss (cross-entropy) + metric here
```

No acoustic intermediate anywhere -- unlike stage 1, the answer head reads
out directly, so there is nothing to freeze on the output side.

## Dataset: a locally generated CLEVR-*style* dataset, not the CLEVR download

Johnson et al. (2017)'s CLEVR is an ~18GB Blender-rendered release; pulling
it means committing to a specific external mirror without having verified
it first (this project's own security norms are against guessing at URLs).
What CLEVR is *for* here -- synthetic scenes with unambiguous,
programmatically-computed ground truth, testing compositional
image+language reasoning rather than world knowledge or memorized priors
-- is fully reproducible with a self-contained generator: 3-6 objects per
scene (colour x shape x size, 6x3x2 = 36 combinations), three question
templates (attribute lookup, counting, existence), closed 17-word answer
vocabulary. See `dataset.py`'s module docstring for exactly how to swap in
the real CLEVR release later without touching model.py/train.py/evaluate.py.

Every scene is asked 3 questions of different kinds (attribute, count,
existence) with generally different answers, so a model that ignores the
question cannot do well across all three the way it could if every
question had the same answer for a given scene.

## Components (locked in; see the design discussion in this repo's history)

| Component | Implementation | Frozen? |
|---|---|---|
| Vision | `DINOv2FrozenEncoder` (ViT-S/14) | frozen; small trainable linear readout |
| Instruction | `GRUTextEncoder` | from scratch |
| World model | `GRUWorldModel` (`posterior_cortex`), `world=1200` | from scratch |
| Hippocampus | `LearnedKeyHippocampus` | from scratch |
| Basal ganglia | `ActorCriticBasalGanglia` | from scratch |
| Cerebellum | `MixtureOfExpertsCerebellum` | from scratch |
| Answer head | `TextAnswerHead` (`motor/text_decoder.py`) | from scratch |

`DINOv2FrozenEncoder` is frozen for the same reason stage 1 froze its ASR
decoder and audio encoder (see `pipeline_test_dummy/README.md`): so the
brain's own components get credit or blame for the result, not a
from-scratch vision encoder that happens to also be learning to see.

## A real bug this build found

Wiring `LearnedKeyHippocampus` into an actual end-to-end backprop step (not
just a subsystem-level test) surfaced a real autograd bug: `forward()` read
a bare slice (a view) of the `memory` buffer, and `write()` -- called later
in the *same* step by `FeedforwardLoopBrain.step` -- mutates that buffer
in place, invalidating the view's saved version before `backward()` runs.
Fixed in `hippocampus/learned_key.py` by cloning the slice. This did not
surface earlier because stage 1/2 use the default `RingBufferHippocampus`,
whose retrieval path carries no gradient, so nothing needed the buffer's
version to stay stable.

## Parameter count (smoke-test config, `world=1200`)

| component | params |
|---|---|
| `posterior_cortex` (world model) | 11,932,800 |
| `hippocampus` | 1,181,184 |
| `prefrontal` | 259,878 |
| `sensory.instruction` | 109,120 |
| `sensory.visual.readout` | 98,560 |
| `cerebellum` | 70,025 |
| `motor` | 65,792 |
| `thalamus` | 49,164 |
| `amygdala` | 24,707 |
| `motor.answer_head` | 19,092 |
| `basal_ganglia` | 16,513 |
| `sensory.somatosensory` | 9,056 |
| `neuromodulation` | 4,816 |
| **total trainable** | **13,840,707** |
| `[frozen] sensory.visual.dinov2_backbone` (DINOv2 ViT-S/14) | **22,056,576** |

World model lands in the requested 10-20M range as its own component,
consistent with the target discussed before this build started; total
trainable parameters (13.8M) plus frozen DINOv2 (~22M) is comfortably
under the <100M total budget.

## Smoke-test evaluation (60 scenes, 15 epochs, CPU, real DINOv2)

| metric | value |
|---|---|
| train_exact_match | 0.603 |
| test_exact_match | 0.370 |
| question_ablated_exact_match | 0.000 |
| majority_baseline_test | 0.296 |

| gate | verdict |
|---|---|
| fit_gate | FAIL -- expected at 15 epochs on 60 scenes; not a scale/tuning run |
| question_dependency_gate | PASS -- ablated accuracy drops to 0.000, the strongest possible version of this signal |
| above_majority_gate | PASS |

The gate that matters for a wiring check -- `question_dependency_gate` --
passes decisively: shuffling the question against the image collapses
accuracy to zero, so the brain is demonstrably using the instruction, not
answering from the image alone. `fit_gate` failing is expected and not a
concern at this scale; stage 1's own README documents the same pattern
before its capacity/hyperparameter sweep (see "Why the fit gate failed and
what fixed it" there) -- that kind of tuning is out of scope for a smoke
test and belongs to the real scale run.

## Scaling to the real run (~5-6h on one L4)

`n_scenes=60` and `epochs=15` above are smoke-test defaults. For the real
run:

```bash
python -m benchmarks.vla_speech.scale_stage3.dataset --build --n-scenes 4000
python -m benchmarks.vla_speech.scale_stage3.train    --env gcp_vm --device cuda --epochs 150
python -m benchmarks.vla_speech.scale_stage3.evaluate --env gcp_vm --device cuda --write-readme
```

4000 scenes x 3 questions/scene = 12,000 examples; at this model's size
(~14M trainable + a frozen ViT-S/14 forward pass per image) a rough budget
on a single L4 is a small number of minutes per epoch, leaving headroom
inside 5-6h for a short hyperparameter sweep the way stage 1 needed one
(see "A small sweep... closes it" there) rather than assuming the first
config converges cleanly. Reuse `../gcp/` unchanged -- it is shared,
parameterized infra, not stage-1-specific (see its README).

## Known issues / next steps

- **`torch.hub.load` needs `skip_validation=True` here, and now has it.**
  The first attempt hit `HTTP Error 403: rate limit exceeded` -- not
  against the weights host (`dl.fbaipublicfiles.com`), but against GitHub's
  API, which `torch.hub` calls first to check whether `facebookresearch/dinov2`
  is a fork. `skip_validation=True` skips that metadata check, not any
  verification of the weights, and the download then succeeded: DINOv2
  ViT-S/14 loaded for real, 22,056,576 frozen parameters, matching the
  table above exactly (no stub was used for the numbers currently checked
  in). `DINOv2FrozenEncoder(backbone=...)` still accepts an injected module
  for tests that should not hit the network at all.
- **World model is 86% of the trainable budget** (11.9M of 13.8M). Inherited
  from the original 10-20M sizing target for the world model specifically,
  but worth a second look before treating any later component-ablation
  comparison as meaningful -- at this ratio, comparing "with vs. without
  LearnedKeyHippocampus" is comparing a ~1M change against a ~14M total,
  most of which is one component untouched by that ablation.
- **CPU/GPU numeric divergence** (documented for stage 1/2 in
  `gcp/README.md`'s "Known gap") has not been re-checked for this model;
  assume it applies until measured, given it was traced to generic
  CPU/CUDA kernel differences rather than anything speech-specific.
- **CUDA is untested for the new components specifically.** Stage 1/2 proved
  the device plumbing (`runtime.py`) on GCP CUDA, but `MixtureOfExpertsCerebellum`'s
  `topk`/`scatter_` routing, `LearnedKeyHippocampus`'s retrieval path, and
  DINOv2's ViT forward pass have only run on CPU (and once on Apple
  Silicon MPS) so far -- notably, `runtime.py`'s own `seed_everything()`
  docstring already flags scatter/index-based ops as the class most likely
  to lack a deterministic CUDA implementation, which is exactly what the
  cerebellum's routing is built from. Run a short CUDA smoke test on the
  GCP VM before committing to the full run, the same way stage 2 caught
  device-specific issues stage 1 couldn't.
- **No hyperparameter sweep yet** -- `epochs=60`, `lr=1e-3`, `world=1200`
  etc. in `config.py` are reasonable starting points, not tuned values;
  expect the real run to need the same kind of sweep stage 1's README
  documents, not a first-try pass.
