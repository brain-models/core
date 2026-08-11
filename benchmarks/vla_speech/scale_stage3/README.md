# Stage 3 — image + text question → text answer, at scale

> **⚠ First scale-run attempt collapsed; gradient clipping fixed it. Read
> "Training instability: found, diagnosed, fixed" before trusting these
> numbers.** 4000 scenes, 150 epochs, one L4 GPU (`run=gcp_vm-cuda`). Second
> attempt (with gradient clipping) completed in 6093.6s (~1.7h, well under
> the 5-6h budget) with **stable validation accuracy for the full 150
> epochs** (best at epoch 106, not an early fluke) -- the numbers below are
> from that run. The 60-scene/15-epoch CPU numbers from the original smoke
> test are kept further down for reference.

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

## Training instability: found, diagnosed, fixed

**Attempt 1 (no gradient clipping)** collapsed after epoch 17:

| epoch | val_acc |
|---|---|
| 0 | 0.51 |
| 17 (best, checkpointed) | 0.51 |
| 20 | 0.36 |
| 30-149 | **0.30, flat** (= `majority_baseline_test`, 0.305) |

Train and val cross-entropy converged to an *identical* constant
(`2.1704`/`2.1705`) from epoch ~30 on -- the model settling into a
near-constant output regardless of input, not a converged solution.
Checkpoint selection on validation accuracy (not loss) saved the epoch-17
checkpoint, so that run's reported gates were still legitimate, but 130 of
150 epochs were wasted, and nothing in `train.py` would have caught this
if checkpointing hadn't happened to save a good early epoch.

**Root cause, confirmed, not just hypothesized**: `train.py` had no
gradient clipping. Added `torch.nn.utils.clip_grad_norm_(trainable, 1.0)`
plus per-epoch pre-clip gradient-norm logging (`config.py`'s
`grad_clip_norm`), then re-ran.

**Attempt 2 (with clipping)**: stable for the full 150 epochs, no
collapse. `val_acc` holds at 0.50-0.51 throughout; best checkpoint at
epoch 106 (not epoch 0 or another early fluke -- genuinely the best point
across a long, stable run). The logged pre-clip norms confirm the
diagnosis directly: gradients still spike periodically (e.g. 96, 300, 384
at various epochs, against a typical mean of ~1-2) -- clipping is
actively doing something, not a no-op -- but the spikes no longer
destabilize training. See `train_history__gcp_vm-cuda.json` for the full
per-epoch `grad_norm_mean`/`grad_norm_max` series.

**A striking confirmation**: attempt 1's epoch-17 checkpoint and attempt
2's epoch-106 checkpoint score *almost identically* --
train/test/ablated/majority of 0.512/0.519/0.008/0.305 vs.
0.511/0.519/0.008/0.305. That the model converges to essentially the same
~51% accuracy whether it stops early (by luck) or trains stably for 150
epochs is evidence this is a real capacity/task ceiling for the current
config, not noise -- moving past it needs a config change (bigger head,
different loss weighting, etc.), not just more stable training.

## Parameter count (`world=1200`)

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

## Original wiring smoke test (60 scenes, 15 epochs, CPU, real DINOv2)

Kept for reference -- this is what was checked before attempting the full
scale run, not the current result. See the generated block at the bottom
of this file for the actual `gcp_vm-cuda` numbers.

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

## Scaling to the real run -- done, ~1.7h of the 5-6h budget

```bash
python -m benchmarks.vla_speech.scale_stage3.dataset --build --n-scenes 4000
python -m benchmarks.vla_speech.scale_stage3.train    --env gcp_vm --device cuda --epochs 150
python -m benchmarks.vla_speech.scale_stage3.evaluate --env gcp_vm --device cuda --write-readme
```

Ran on one L4, `us-west4-a` (every `us-central1`/`us-west1` zone hit L4
stockout that day -- see `gcp/README.md`'s zone-retry loop). 4000 scenes x
3 questions/scene = 12,000 examples, 150 epochs. Three attempts total, each
~1.7h (well under the 5-6h budget, with room to spare for all three):
(1) crashed with a CUDA OOM during the validation pass, fixed by batching
eval forward passes; (2) completed but collapsed after epoch 17 (see
"Training instability" above); (3) with gradient clipping added, completed
cleanly with a stable 150-epoch curve -- the numbers in this README are
from attempt 3.

## Known issues / next steps

- **Resolved: the epoch-17 training collapse.** See "Training instability:
  found, diagnosed, fixed" above -- gradient clipping fixed it, confirmed
  by a full stable 150-epoch re-run, not just a plausible-sounding theory.
- **The full-scale run's first attempt crashed with a CUDA out-of-memory
  error**, not a wiring problem: `train.py`'s validation pass and
  `evaluate.py`'s accuracy scoring both ran an entire split through the
  model in one forward call, a pattern carried over from stage 1 where the
  full split was a few dozen examples. At 4000 scenes (~1800 val examples
  through DINOv2 + a `world=1200` GRUCell) that exhausted the L4's 22GB
  outright. Fixed with `VLAScaleModel.forward_batched()`, used by both
  files now; the re-run with the fix completed cleanly.
- **CUDA is now tested and works**, including the ops flagged as a risk
  before this run (`MixtureOfExpertsCerebellum`'s `topk`/`scatter_`
  routing, `LearnedKeyHippocampus`'s retrieval path) -- no
  determinism/correctness issue surfaced from those specifically; the
  actual problem found was the unrelated collapse above.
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
- **No hyperparameter sweep yet.** Training is now stable, so a sweep is
  actually meaningful to run (unlike before the clipping fix, when a sweep
  would mostly have measured when each config happened to collapse). The
  ~51% accuracy ceiling found here (see "Training instability") is the
  starting point a sweep should try to beat -- `epochs=150`, `lr=1e-3`,
  `world=1200`, `grad_clip_norm=1.0` in `config.py` are reasonable
  defaults, not tuned ones.
- **CPU/GPU numeric divergence** (documented for stage 1/2 in
  `gcp/README.md`'s "Known gap") has not been re-checked for this model;
  assume it applies until measured, given it was traced to generic
  CPU/CUDA kernel differences rather than anything speech-specific.

<!-- GENERATED:BEGIN -- written by evaluate.py --write-readme (run=gcp_vm-cuda); do not edit by hand -->

_Numbers below are from run `gcp_vm-cuda`, the full 4000-scene run with gradient clipping (checkpoint from epoch 106 of a stable 150-epoch run -- see "Training instability: found, diagnosed, fixed" above)._

### Dataset size

| scenes | questions | train | val | test | attribute | count | existence |
|---|---|---|---|---|---|---|---|
| 4000 | 12000 | 8400 | 1800 | 1800 | 3808 | 4095 | 4097 |

### Parameter count

| component | params |
|---|---|
| `[frozen] sensory.visual.dinov2_backbone` | 22,056,576 |
| `posterior_cortex` | 11,932,800 |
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

### Evaluation

| metric | value |
|---|---|
| train_exact_match | 0.511 |
| test_exact_match | 0.519 |
| question_ablated_exact_match | 0.008 |
| majority_baseline_test | 0.305 |

| gate | verdict |
|---|---|
| fit_gate | FAIL -- reaches 95% train accuracy (a capacity and gradient-path check, not a generalisation claim) |
| question_dependency_gate | PASS -- shuffling the question hurts |
| above_majority_gate | PASS -- beats answering with the most common word |

<!-- GENERATED:END -->

