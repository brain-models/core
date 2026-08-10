# VLA speech pipeline

Stages 1/2: image + spoken question → brain → generated speech → (frozen
decoder) → text answer. Stage 3 changes the *task* on purpose -- see
below.

| Stage | Task | Dataset | Purpose | Folder |
|---|---|---|---|---|
| 1 | image + spoken question -> speech -> text | 50 unique pairs, synthetic | prove the wiring works, on a laptop CPU | `pipeline_test_dummy/` |
| 2 | same as stage 1 | same as stage 1 | prove the *same* code runs unmodified on a GCP GPU | this pipeline + `gcp/` |
| 3 | image + **text** question -> **text** answer | locally generated CLEVR-style compositional VQA | a run sized to train in ~5-6h on one L4 GPU | `scale_stage3/` |

Stage 2 is deliberately not a new dataset or a new model -- it is the
stage-1 pipeline, unchanged, graduated onto different hardware. That is
the point: if the code needs to change to run on a GPU, something in the
device handling was wrong, and it is better to find that out on a config
still small enough to debug on a laptop.

**Stage 3 deliberately changes the task**, unlike stage 2. A from-scratch
action-output VLA (image + text -> continuous/discretized robot actions,
matching Octo/RT-1) would need a simulator or robot to measure online
success rate -- infrastructure this project does not have -- and offline
action-error alone was judged a weaker signal for what this project
actually studies (does a structured, subsystem-decomposed brain do
something a monolith wouldn't) than a task with a complete evaluation
story available immediately. Image + text -> **text** keeps stage 1's
exact-match/ablation-gate evaluation machinery applicable unchanged, so
stage 3 can scale every *component* (frozen DINOv2 vision, a 10-20M-param
GRU/RSSM world model, `LearnedKeyHippocampus`, `ActorCriticBasalGanglia`,
`MixtureOfExpertsCerebellum`) without also having to build a new evaluation
methodology from nothing. See `scale_stage3/README.md` for the full
reasoning and current status. `gcp/` is shared, parameterized
infrastructure used by both `pipeline_test_dummy/` and `scale_stage3/` --
not stage-1-specific despite its origin there.

## Files

```
audio.py          TTS rendering + log-mel features (build-time only, macOS)
dataset.py        build/load the dataset, with fixed splits
asr.py            the frozen speech apparatus + its pretraining
model.py          assembles brain + SpeechSynthHead + frozen ASR
runtime.py        --device / --env: where a run happens, kept separate
                  from what the run is (see below)
train.py          the training loop
evaluate.py       the gates, and what each one means
pipeline_test_dummy/   stage-1 config, checked-in data, results, README
gcp/              Vertex AI submission tooling -- separate on purpose, see below
```

## Running it (local or GCP -- same commands)

```bash
python -m benchmarks.vla_speech.dataset --build          # once; needs macOS
python -m benchmarks.vla_speech.train    --env local --device auto
python -m benchmarks.vla_speech.evaluate --env local --device auto --write-readme
```

`--device` is what hardware *this process* uses (`cpu`, `cuda`, `mps`, or
`auto` to pick the best available). `--env` is what to *call* this run
(`local`, `gcp_vm`, `gcp_vertex`) -- it exists purely for labeling, and is
deliberately independent of `--device`: you can train on a GCP GPU and
evaluate the resulting checkpoint on a laptop with no GPU at all
(`evaluate.py --train-device cuda --device cpu`). See `runtime.py`'s
docstring for the full reasoning.

Neither `train.py`, `evaluate.py`, nor `model.py` import anything
GCP-specific. A GCP run is the same commands with different flag values;
what actually talks to Google Cloud lives entirely in `gcp/`, which is
optional tooling, not a dependency of the pipeline itself.

## Comparing environments

Every checkpoint, training-history file, and result file is suffixed with
a run tag, `{environment}-{device}` (e.g. `local-cpu`, `gcp_vertex-cuda`),
so two runs of the identical config from different places never overwrite
each other:

```
pipeline_test_dummy/checkpoints/dummy_tiny__local-cpu.pt
pipeline_test_dummy/checkpoints/dummy_tiny__gcp_vertex-cuda.pt
pipeline_test_dummy/results/gates__local-cpu.json
pipeline_test_dummy/results/gates__gcp_vertex-cuda.json
pipeline_test_dummy/results/vla_speech/pipeline_test_dummy/dummy_tiny__local-cpu.json
pipeline_test_dummy/results/vla_speech/pipeline_test_dummy/dummy_tiny__gcp_vertex-cuda.json
```

The result JSON's `provenance.environment` / `provenance.device` fields
(see `benchmarks/harness/result.py`) carry the same information, so
`BenchmarkResult.load_all()` can group by it without parsing filenames.
`pipeline_test_dummy/README.md`'s generated numbers reflect whichever run
last called `evaluate.py --write-readme` -- it is stamped with `run=<tag>`
at the top of the generated block so it is always clear which environment
the inlined numbers came from; numbers from other environments live in
their own tagged files rather than being inlined redundantly.

## GCP setup

See [`gcp/README.md`](gcp/README.md). Short version: `pip install -e
".[gcp]"` (kept out of the base install so nothing here requires Google
Cloud libraries to run locally), set three environment variables, run one
script. No project ID, bucket name, or credential ever lives in this repo.
