# Stage 1 — pipeline test (dummy)

> **⚠ Plumbing test, not a result.** 50 unique image/question pairs. This
> exists to prove the wiring works end to end and that the spoken question is
> genuinely used — not to produce a meaningful accuracy number. Do not cite
> any number on this page as evidence about the architecture. See
> `benchmarks/vla_speech/README.md` for the shared pipeline and stage 2/3.

## Task

Image + spoken question → brain → speech latent → generated speech →
(frozen decoder) → text answer.

```
image ──────────────> MLPVisionEncoder ──┐
                                         ├─> Brain.step ─> MotorCommand.speech
question audio ─> MelSpecAudioEncoder ───┘        (64-wide latent)
                                                          │
                                              SpeechSynthHead (trained)
                                                          │
                                            predicted answer mel  ◄── loss here
                                                          │
                                          MelASRDecoder (frozen, pretrained)
                                                          │
                                                        text  ◄── metric here
```

Every image is asked both "what colour is this" and "what shape is this",
with different correct answers — so a model that ignores the audio and
answers from the image alone is capped at ~50%.

## Run it

```bash
python -m benchmarks.vla_speech.dataset --build   # once; renders audio, needs macOS
python -m benchmarks.vla_speech.train             # ~80s on CPU
python -m benchmarks.vla_speech.evaluate --write-readme
```

## What's frozen and why

**The ASR decoder** is pretrained on real synthesised answer audio, then
frozen, before the brain ever trains. If it trained jointly with the brain,
the two would collude — the brain emits an arbitrary code, the decoder
learns to read that code, the loss falls, and text accuracy looks excellent
while nothing in the middle is actual speech. A decoder that only ever saw
genuine speech, and cannot change, forces the brain to produce something
speech-shaped to be understood at all.

**The audio encoder** is pretrained (to identify the question, across
voices) and then frozen for the same reason a *random* frozen encoder would
be wrong: measured on this data, the distance between two different
questions in one voice is barely larger than between one question in two
voices, so an untrained random projection has no reason to preserve the
distinction that matters. Freezing it after training, rather than training
it jointly with the brain, keeps the question "does the brain use the
question" separate from "can the encoder even represent the question" —
the latter is answered once, up front, and reported as its own number.

Both are **fixed, measured apparatus**. Every brain number below is read
against them, not against 100%.

## Reading the numbers

**ASR ceiling** is the frozen decoder's own accuracy on real synthesised
speech, for the one voice (`Fred`) the brain is ever trained to imitate.
This is the honest ceiling: since the decoder itself sometimes mishears
`green` as `blue` on that voice, the brain can never be scored as having
"failed" for making the same confusion — it isn't reachable. This is *not*
about which layer holds the speech-to-text model; the ASR decoder sits at
the **output**, converting the brain's generated speech into text so it can
be scored, and it is fixed throughout. See "Where does the ASR sit" below
for the input-side question, which is different.

**Fit gate** — the fraction of the ASR ceiling reached on the *training*
split (not a held-out one). This checks whether the gradient reaches the
brain and whether the model has the capacity to represent the mapping at
all — a plumbing check, not a claim about generalisation. Scored as a
*fraction of ceiling* rather than against 1.0, because 1.0 was never
reachable even in principle.

**Test, held-out voice** — the held-out split uses images the model never
saw *and* a voice (`Daniel`, en_GB) it never heard, so this is asking two
different generalisation questions in one number.

**Question-ablated** — the same test images, but the audio of the question
is rotated to a different image before being fed in. If the model actually
listens, its answer should get *worse* under this shuffle, since it is now
answering the wrong question for that image. On this run it drops from
0.400 to 0.000 — the strongest possible version of this signal.

**Majority baseline** — the test split's most common answer's share
(0.200, since 5 answers appear at most once each in only 10 test rows).
0.400 test accuracy clears it, but with 10 test rows one right answer moves
the number by 10 percentage points — treat it as a sanity floor, not a
score.

## Frame counts, and why they differ

Log-mel features are computed at a fixed hop size (256 samples at 16 kHz,
i.e. one frame every 16 ms) — that rate is shared by every clip. What
differs is duration: a full spoken **question** ("what colour is this")
takes about 1.2–1.35 s, and a one-word **answer** ("triangle") takes at most
0.75 s. Frame count is duration ÷ hop rate, so a longer utterance needs more
frames at the *same* rate — 96 frames (1.54 s of headroom) for questions,
56 frames (0.90 s of headroom) for answers. Padding answers out to 96 frames
would make ~40% of every target spectrogram silence, and since training
loss is L1 on the spectrogram, the model would then be rewarded largely for
predicting silence. The two lengths never need to match: the audio encoder
consumes 96 frames of question audio, the synthesis head emits 56 frames of
answer audio, independently.

## Train L1 vs. accuracy — why they disagree here

**Mel L1** is the training loss: mean absolute difference between the
predicted and target log-mel spectrogram, averaged over every time-frequency
cell. It is a *continuous, per-pixel* number — being closer counts, even if
never exactly right — and most cells in any spectrogram are quiet
background, which a model can match cheaply by predicting something
blurred-and-average.

**Accuracy** (exact match through the frozen decoder) is *discrete*: right
word or wrong word, decided by which fine-grained acoustic detail the
decoder actually keys on. A prediction can have low L1 (close on average)
while still landing on the wrong side of the decoder's decision boundary,
because L1 has no way to know which details matter for classification and
which are the aforementioned quiet background.

That gap is why checkpoint selection here is on validation **accuracy**, not
on validation L1 (an earlier version of this script selected on L1 and
scored a materially worse checkpoint than the one 600 epochs of training
actually produced).

## Parameter structure

524,014 trainable parameters, plus 22,439 frozen (see below) — up from
343,662 after the capacity fix described below; `motor.speech_synth` grew
from 181,706 to 362,058 and is now the large majority of the trainable
total. One attention mechanism in the whole model — `nn.MultiheadAttention`
inside prefrontal cortex (`SlotBasedPrefrontal`), 4 heads at 16 dims/head
over a 64-wide slot representation; everything else is convolutions, an
MLP/GRU, and one bilinear scorer per modality in the thalamus. This is
unsurprising: the brain is a preparation of the stock reference wiring, and
the reference wiring has exactly one subsystem — working memory over
competing slot candidates — that calls for content-based attention over a
small set.

## Why the fit gate failed, and what fixed it

The first passing run of this pipeline failed the fit gate at 86.9% of
ceiling, with a striking pattern once broken down by answer: all four
*colour* words were already at 100% training accuracy, while the three
*shape* words (`circle`, `square`, `triangle`) sat at 49%, cross-confused
almost entirely with each other. That ruled out the two explanations that
would have been expensive to fix -- it was not a ceiling collision (the
frozen decoder's own errors on real speech are a disjoint set of pairs,
never touching shape words), and it was not evidence that one-shot
spectrogram generation is fundamentally the wrong mechanism (a genuine
capacity/loss-weighting problem, confined to specific answers, is not what
an architectural ceiling looks like).

A small sweep over `aux_text_weight x synth_hidden` (run with the
checkpoint-selection fix already in place -- an earlier sweep had been
confounded by selecting on L1) found `aux_text_weight=1.0, synth_hidden=256`
closes it: shape-word training accuracy went from 49% to 78%, the fit gate
passes at 100.5% of ceiling, and test accuracy nearly doubled (0.400 to
0.700) as a side effect neither knob directly targeted. Both are now the
defaults in `config.py`. An autoregressive, frame-by-frame `SpeechSynthHead`
was considered as the fix (see the module's docstring for the reasoning)
but the diagnosis above showed the one-shot decoder was undersized, not
structurally incapable -- the cheaper fix was tried first and was enough.

<!-- GENERATED:BEGIN -- written by evaluate.py --write-readme (run=local-cpu); do not edit by hand -->

_Numbers below are from run `local-cpu`. Other environments' results are in `results/*__<run>.json` -- see [../README.md#comparing-environments](../README.md#comparing-environments)._

### Dataset size

| images | unique image+question pairs | rendered question clips | train | val | test |
|---|---|---|---|---|---|
| 25 | 50 | 250 | 180 | 60 | 10 |

Splits are by image. Test additionally uses the held-out voice `Daniel` (en_GB) against training voices `Fred`, `Kathy`, `Junior` (en_US).

### Parameter count

| component | params |
|---|---|
| `motor.speech_synth` | 362,058 |
| `prefrontal` | 68,948 |
| `posterior_cortex` | 41,472 |
| `sensory.visual` | 21,472 |
| `[frozen] asr_decoder` | 13,511 |
| `cerebellum` | 12,545 |
| `motor` | 9,312 |
| `[frozen] sensory.auditory` | 8,928 |
| `amygdala` | 3,187 |
| `thalamus` | 3,084 |
| `sensory.somatosensory` | 1,664 |
| `neuromodulation` | 272 |
| `hippocampus` | 0 |
| `basal_ganglia` | 0 |
| **total trainable** | **524,014** |

### Evaluation

| metric | value |
|---|---|
| asr_ceiling_target_voice | 0.857 |
| asr_ceiling_all_voices | 0.893 |
| audio_encoder_question_acc | 1.000 |
| train_exact_match | 0.861 |
| test_exact_match | 0.700 |
| test_token_f1 | 0.700 |
| test_mel_l1 | 0.166 |
| question_ablated_exact_match | 0.000 |
| majority_baseline_test | 0.200 |
| train_fraction_of_ceiling | 1.005 |

| gate | verdict |
|---|---|
| fit_gate | PASS -- reaches 95% of the decoder ceiling on data it has seen (a capacity and gradient-path check, not a generalisation claim) |
| text_dependency_gate | PASS -- shuffling the spoken question hurts |
| above_majority_gate | PASS -- beats answering with the most common word |

<!-- GENERATED:END -->

## Known issues / next steps

- **TODO -- CPU and GPU disagree on the fit gate, with this same config.**
  `local-cpu` passes (`train_fraction_of_ceiling` 1.005); `gcp_vm-cuda`
  fails (0.817), reproducibly -- re-running on GPU with
  `runtime.seed_everything()` gives exactly 0.817 again, not a nearby
  number, so this is not run-to-run flakiness. `aux_text_weight` and
  `synth_hidden` were tuned by a sweep that only ran on CPU; whether a
  GPU-specific sweep closes the gap, or this is an inherent CPU/CUDA
  numerical difference at this model/dataset size, is not yet known. See
  `gcp/README.md`'s "Known gap" section. Until this is resolved, read
  `gcp_vm-cuda`'s numbers as "how this config trains on this hardware," not
  as a verdict on the architecture.
- **All three gates pass on `local-cpu`** (fit, text-dependency,
  above-majority) at `aux_text_weight=1.0, synth_hidden=256`. See "Why the
  fit gate failed" above for how that config was found. This does not
  currently hold on `gcp_vm-cuda` -- see the TODO above.
- **`green` is confusable with `blue`** even for the frozen ASR on real
  speech (voice-dependent). Not a brain defect; worth knowing when reading
  a confusion matrix.
- **10 test rows** is thin enough that single-example flips move the
  headline number by 10 points. Stage 2/3 datasets should not inherit this
  test-set size as-is.
- **Checked**: the shape-word weakness did not carry over to test. Test
  shape accuracy is 0.800 (4/5) against 0.400 (2/5) for colours — if
  anything reversed from the training-set pattern that motivated the fix —
  so the capacity increase generalised rather than only fitting the
  training split harder. With 5 examples per group this is not strong
  evidence either way (one flip moves it 20 points); it is the absence of
  a red flag, not a confirmed result. `blue` scored 0/2 on the held-out
  voice specifically; worth another look once the test set is larger.
