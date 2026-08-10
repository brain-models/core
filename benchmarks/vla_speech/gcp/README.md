# Running on GCP

Everything Google-Cloud-specific lives in this folder. Nothing in
`benchmarks/vla_speech/` outside `gcp/` imports a GCP library or knows a
project ID exists -- see the parent README's "Comparing environments"
section for why. If you are trying to understand the training pipeline
itself, read `../README.md` instead; this file is only about getting a job
running.

**No project ID, bucket name, region, or credential is ever committed
here.** Everything below is read from environment variables at submit
time. Do not hardcode real values into a copy of these files and commit it.

## Status: plain GPU VM is what actually works today

`submit_vertex_job.py` (Vertex AI custom training) is written and its CLI
is tested, but **actual submission failed on the first real attempt**:

```
google.api_core.exceptions.ResourceExhausted: 429 The following quota
metrics exceed quota limits: aiplatform.googleapis.com/custom_model_training_nvidia_t4_gpus
```

This project had Compute Engine regional GPU quota (both T4 and L4) but
**zero** Vertex AI training-specific GPU quota -- these are two separate
quota systems; having one does not grant the other. There is also a real
packaging bug in `submit_vertex_job.py`, found while investigating this,
not yet fixed: it builds a source distribution from `pyproject.toml`,
whose `[tool.setuptools.packages.find] where = ["src"]` only packages
`brain_model`, not the top-level `benchmarks/` directory the entrypoint
tries to run. **Even with quota granted, the current script would fail on
`ModuleNotFoundError: No module named 'benchmarks'` inside the container.**
Fixing this (bundle `benchmarks/` into the sdist, or switch to a custom
container with the whole repo baked in) is a prerequisite for actually
using Vertex, not just a quota request. Left as a TODO for whoever picks up
Vertex again -- likely worth doing before stage 3's longer run, since a job
that runs for hours should not depend on hand-copying files to a VM.

The plain VM path below is what actually produced the checked-in
`gcp_vm-cuda` results.

## Plain GPU VM (what works)

### One-time-per-VM setup

```bash
# your own interactive Google login -- not something to script or share
gcloud auth application-default login
gcloud config set project "$GCP_PROJECT"
```

Required environment variables (kept in a local, gitignored file --
`gcp/local.env` matches the `*.env` gitignore pattern in this folder --
never in anything this repo tracks):

| Variable | Example (not a real value) |
|---|---|
| `GCP_PROJECT` | `my-project-id` |
| `GCP_REGION` | `us-central1` |
| `GCS_BUCKET` | `my-bucket-name` |

### Finding a region/zone with actual capacity

Quota and *availability* are different things. This project showed GPU
quota (limit=1) identically in every Compute Engine region -- that quota
number does not mean a zone currently has a free GPU to hand out. The first
real run hit `STOCKOUT` in `us-central1` (T4 in every zone; L4 in every
zone that supports `g2-standard-4`) before succeeding in `us-west1-a`.
Expect to try a few zones:

```bash
for zone in "${GCP_REGION}-a" "${GCP_REGION}-b" "${GCP_REGION}-c"; do
  gcloud compute instances create vla-speech-dev \
      --project="$GCP_PROJECT" --zone="$zone" \
      --machine-type=g2-standard-4 \
      --accelerator="type=nvidia-l4,count=1" \
      --image-family=vla-speech-base --image-project="$GCP_PROJECT" \
      --maintenance-policy=TERMINATE --boot-disk-size=100GB \
  && break
done
```

Note the machine family: **L4 requires `g2-standard-*`, not `n1-standard-*`**
(T4 pairs with N1; mismatching them is a hard `Invalid value` error, not a
capacity one).

### Reusable base image

`vla-speech-base-20260810` (image family `vla-speech-base`, in this
project) is a snapshot taken after fixing the two setup problems every
fresh stock DLVM image hits (below), so a new VM boots ready to run instead
of repeating that debugging. Building from `--image-family=vla-speech-base`
(as above) always gets the latest snapshot in the family; pin
`--image=vla-speech-base-20260810` for the exact one this was captured
from.

If you need to rebuild the base image from scratch (e.g. a newer DLVM
image), the two fixes it bakes in are:

1. **Old setuptools.** The stock
   `pytorch-2-9-cu129-ubuntu-2204-nvidia-580` DLVM image ships setuptools
   59.6.0, which predates PEP 660 (`pip install -e .` fails with *"build
   backend is missing the 'build_editable' hook"*). Fix:
   `pip install --user --upgrade setuptools`.
2. **Build isolation re-downloads an old setuptools anyway.** Even after
   the ambient upgrade, plain `pip install -e .` still failed the same way,
   because pip's isolated build environment pulls its own setuptools
   per `[build-system] requires` rather than using the upgraded ambient
   one. Fix: `pip install --no-build-isolation -e .`.

To capture a fresh base image after setting these up on a new VM:

```bash
gcloud compute instances stop vla-speech-dev --zone="$ZONE" --project="$GCP_PROJECT"
gcloud compute images create vla-speech-base-YYYYMMDD \
    --source-disk=vla-speech-dev --source-disk-zone="$ZONE" \
    --project="$GCP_PROJECT" --family=vla-speech-base \
    --description="<what changed from the previous snapshot>"
```

### Getting the code onto the VM

The repo is not pushed to GitHub from a WIP branch just to reach a VM.
`git archive` + `scp` is simpler and does not require any branch to be
public or merged:

```bash
git archive --format=tar.gz -o /tmp/brain-model-src.tar.gz HEAD
gcloud compute scp /tmp/brain-model-src.tar.gz vla-speech-dev:/tmp/ --zone="$ZONE" --project="$GCP_PROJECT"
gcloud compute ssh vla-speech-dev --zone="$ZONE" --project="$GCP_PROJECT" --command="
  mkdir -p ~/brain-model && cd ~/brain-model && tar xzf /tmp/brain-model-src.tar.gz
  export PATH=\$HOME/.local/bin:\$PATH
  pip install --no-build-isolation -e .   # already fast if using vla-speech-base
"
```

### Run

```bash
gcloud compute ssh vla-speech-dev --zone="$ZONE" --project="$GCP_PROJECT" --command="
  export PATH=\$HOME/.local/bin:\$PATH
  cd ~/brain-model
  python3 -m benchmarks.vla_speech.train    --env gcp_vm --device cuda
  python3 -m benchmarks.vla_speech.evaluate --env gcp_vm --device cuda
"
```

### Pull results back, then delete (or image, then delete)

```bash
gcloud compute scp --recurse vla-speech-dev:~/brain-model/benchmarks/vla_speech/pipeline_test_dummy/results \
    benchmarks/vla_speech/pipeline_test_dummy/results --zone="$ZONE" --project="$GCP_PROJECT"
gcloud compute scp vla-speech-dev:~/brain-model/benchmarks/vla_speech/pipeline_test_dummy/checkpoints/dummy_tiny__gcp_vm-cuda.pt \
    benchmarks/vla_speech/pipeline_test_dummy/checkpoints/ --zone="$ZONE" --project="$GCP_PROJECT"

# this is the step it is easy to forget -- an idle GPU VM is real money:
gcloud compute instances delete vla-speech-dev --zone="$ZONE" --project="$GCP_PROJECT" --quiet
```

## Known gap: CPU and GPU do not currently agree

`gcp_vm-cuda`'s fit gate FAILs (`train_fraction_of_ceiling` = 0.817) where
the identical config PASSes on `local-cpu` (1.005). `runtime.py`'s
`seed_everything()` makes the GPU run reproducible against itself --
confirmed by re-running and getting exactly 0.817 again, not a nearby but
different number -- but reproducible-on-GPU is not the same claim as
matching-CPU, and it does not. **TODO, not yet investigated**: is this
gap closable by re-tuning `aux_text_weight`/`synth_hidden` for GPU
specifically (the CPU sweep that picked these values never ran on GPU), or
is it an inherent CPU/CUDA numerical difference on a model/dataset this
small? Until this is resolved, do not treat the `gcp_vm-cuda` gate numbers
as validating (or invalidating) the architecture -- they currently mean
"this specific config trains differently on this specific hardware," which
is itself the honest finding to report, not yet a verdict on the pipeline.
