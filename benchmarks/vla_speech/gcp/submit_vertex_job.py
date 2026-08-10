"""
Submit the VLA speech pipeline as a Vertex AI custom training job.

The only file in this repo that imports `google.cloud.aiplatform`. Nothing
under `benchmarks/vla_speech/` outside this `gcp/` folder knows Vertex AI,
or GCP, exists at all -- see `../README.md`'s "Comparing environments"
section for why that separation matters.

Reads three environment variables and nothing else GCP-specific:
`GCP_PROJECT`, `GCP_REGION`, `GCS_BUCKET`. None has a default, and none is
read from a file -- so there is nothing here for a stray `git add` to leak.
Set them in your shell, not in a script this repo tracks.

Requires the optional `gcp` extra: `pip install -e ".[gcp]"`.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Prebuilt Google image with torch + CUDA; not this repo's dependency, only
# the container the job runs the repo's own code inside.
DEFAULT_CONTAINER = (
    "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-2.py310:latest"
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(
            f"${name} is not set. Required: GCP_PROJECT, GCP_REGION, GCS_BUCKET. "
            f"See gcp/README.md -- these are read from the environment on purpose, "
            f"never committed."
        )
    return value


def build_source_distribution(staging_dir: Path) -> Path:
    """Package benchmarks/ + src/ as an sdist Vertex can install in-container."""
    subprocess.run(
        [sys.executable, "-m", "build", "--sdist", "--outdir", str(staging_dir)],
        cwd=REPO_ROOT, check=True,
    )
    sdists = sorted(staging_dir.glob("*.tar.gz"))
    if not sdists:
        raise RuntimeError(f"no sdist produced in {staging_dir}")
    return sdists[-1]


def upload_to_gcs(local_path: Path, bucket: str, remote_prefix: str) -> str:
    remote_uri = f"gs://{bucket}/{remote_prefix}/{local_path.name}"
    subprocess.run(["gsutil", "cp", str(local_path), remote_uri], check=True)
    return remote_uri


def submit(
    machine_type: str, accelerator_type: str, accelerator_count: int,
    env: str, epochs: int | None,
) -> str:
    from google.cloud import aiplatform  # optional dependency; see module docstring

    project = _require_env("GCP_PROJECT")
    region = _require_env("GCP_REGION")
    bucket = _require_env("GCS_BUCKET")

    with tempfile.TemporaryDirectory() as tmp:
        sdist = build_source_distribution(Path(tmp))
        package_uri = upload_to_gcs(sdist, bucket, "vla_speech/staging")

    aiplatform.init(project=project, location=region, staging_bucket=f"gs://{bucket}")

    train_cmd = ["python", "-m", "benchmarks.vla_speech.train", "--env", env, "--device", "cuda"]
    if epochs is not None:
        train_cmd += ["--epochs", str(epochs)]
    eval_cmd = ["python", "-m", "benchmarks.vla_speech.evaluate",
                "--env", env, "--device", "cuda", "--no-audio"]
    entrypoint = " && ".join(" ".join(c) for c in (train_cmd, eval_cmd))

    job = aiplatform.CustomJob(
        display_name=f"vla-speech-{env}",
        worker_pool_specs=[{
            "machine_spec": {
                "machine_type": machine_type,
                "accelerator_type": accelerator_type,
                "accelerator_count": accelerator_count,
            },
            "replica_count": 1,
            "python_package_spec": {
                "executor_image_uri": DEFAULT_CONTAINER,
                "package_uris": [package_uri],
                "python_module": "bash",
                "args": ["-c", entrypoint],
            },
        }],
    )
    job.submit()
    print(f"submitted: {job.resource_name}")
    print(f"stream logs with: gcloud ai custom-jobs stream-logs "
          f"{job.name} --region={region}")
    print("after it completes, copy results back with:")
    print(f"  gsutil -m cp -r gs://{bucket}/vla_speech/runs/{job.name}/results/* "
          f"benchmarks/vla_speech/pipeline_test_dummy/results/")
    return job.resource_name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--machine-type", default="n1-standard-4")
    ap.add_argument("--accelerator-type", default="NVIDIA_TESLA_T4")
    ap.add_argument("--accelerator-count", type=int, default=1)
    ap.add_argument("--env", default="gcp_vertex", choices=["gcp_vertex", "gcp_vm"],
                     help="the --env tag the job's own train.py/evaluate.py will use")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    submit(args.machine_type, args.accelerator_type, args.accelerator_count,
           args.env, args.epochs)


if __name__ == "__main__":
    main()
