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

## Recommended: Vertex AI custom training job

Why Vertex over a plain GPU VM: the job tears itself down when training
finishes, so there is no way to forget a GPU running overnight -- the most
common way this kind of experiment quietly gets expensive. It is also the
same submission shape stage 3 will want (a bigger accelerator, a longer job,
otherwise identical), so this is not throwaway infrastructure.

### One-time setup

```bash
# Extra deps for *submitting* jobs -- not needed to run the pipeline itself.
pip install -e ".[gcp]"

gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project="$GCP_PROJECT"
gsutil mb -l "$GCP_REGION" "gs://$GCS_BUCKET"   # if the bucket does not exist yet
```

Required environment variables (set in your own shell profile or CI
secrets -- never in a file this repo tracks):

| Variable | Example (not a real value) |
|---|---|
| `GCP_PROJECT` | `my-project-id` |
| `GCP_REGION` | `us-central1` |
| `GCS_BUCKET` | `my-bucket-name` |

### Submit

```bash
python -m benchmarks.vla_speech.gcp.submit_vertex_job \
    --machine-type n1-standard-4 \
    --accelerator-type NVIDIA_TESLA_T4 --accelerator-count 1
```

This packages `benchmarks/` and `src/` as a Python source distribution,
uploads it to `gs://$GCS_BUCKET/vla_speech/staging/`, and submits a
`CustomJob` that runs, inside a prebuilt PyTorch GPU container:

```bash
python -m benchmarks.vla_speech.dataset --build      # only if features.npz is not already checked in
python -m benchmarks.vla_speech.train    --env gcp_vertex --device cuda
python -m benchmarks.vla_speech.evaluate --env gcp_vertex --device cuda --no-audio
```

`dataset.py --build` needs macOS (`say`) and will fail on the job's Linux
container -- but `features.npz`/`manifest.json` are already checked into
`pipeline_test_dummy/data/`, so the job does not need to build the dataset
at all unless you are changing it. Leave that line out of the entrypoint
for a normal run; it is shown above only for completeness.

Result and checkpoint files land inside the job's container filesystem.
`submit_vertex_job.py` copies `pipeline_test_dummy/{checkpoints,results}/`
back to `gs://$GCS_BUCKET/vla_speech/runs/<job-id>/` after the job
completes, so `git pull` after downloading them
(`gsutil -m cp -r gs://$GCS_BUCKET/vla_speech/runs/<job-id>/results/* pipeline_test_dummy/results/`)
is how a `gcp_vertex-cuda`-tagged result ends up back in the repo.

### Logs

```bash
gcloud ai custom-jobs stream-logs <job-id> --region="$GCP_REGION"
```

## Alternative: a plain GPU VM

Simpler to reach for if you want an interactive session, at the cost of
being responsible for remembering to stop it.

```bash
gcloud compute instances create vla-speech-dev \
    --project="$GCP_PROJECT" --zone="${GCP_REGION}-a" \
    --machine-type=n1-standard-4 \
    --accelerator="type=nvidia-tesla-t4,count=1" \
    --image-family=pytorch-latest-gpu --image-project=deeplearning-platform-release \
    --maintenance-policy=TERMINATE

gcloud compute ssh vla-speech-dev --zone="${GCP_REGION}-a"

# on the VM:
git clone https://github.com/brain-models/core && cd core
pip install -e .
python -m benchmarks.vla_speech.train    --env gcp_vm --device cuda
python -m benchmarks.vla_speech.evaluate --env gcp_vm --device cuda --no-audio

# when done -- this is the step it is easy to forget:
exit
gcloud compute instances delete vla-speech-dev --zone="${GCP_REGION}-a"
```

Copy results back with `gcloud compute scp` or push a branch from the VM
and open a PR -- either works, since the `gcp_vm-cuda` tag is what keeps
these results distinguishable from `local-cpu` or `gcp_vertex-cuda` ones
regardless of how they get back into the repo.

## Secrets checklist before committing anything from this folder

- [ ] No `*.json` service-account key
- [ ] No literal project ID, bucket name, or region -- only `os.environ[...]` reads
- [ ] No `.env` file (gitignored, but check anyway)
- [ ] `git diff --cached` reviewed, not just `git status`
