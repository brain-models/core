"""
Where a run happens, kept separate from what the run is.

`Config` (pipeline_test_dummy/config.py) describes an experiment: dataset
size, model dimensions, training hyperparameters. None of that changes
between a laptop and a GCP GPU. What *does* change is captured here instead,
so a training script never has to know whether it was launched by hand, by
a plain GCP VM, or by a Vertex AI custom job -- it only asks two questions,
`--device` (what hardware to use right now) and `--env` (what to call this
run), and both have this module's defaults if the caller does not care.

Kept separate on purpose: you can train on a GCP GPU and evaluate the
resulting checkpoint on a laptop CPU. The training run's `--env` is what
tags the checkpoint and result files; `--device` at evaluation time only
controls what hardware evaluation itself uses, and does not change which
files are read or written.
"""
from __future__ import annotations

import os

import torch

ENVIRONMENTS = ("local", "gcp_vm", "gcp_vertex")

# Must be set before the first CUDA call, which is why callers should invoke
# `seed_everything` as close to process start as possible.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def resolve_device(name: str = "auto") -> torch.device:
    """"auto" prefers CUDA, then Apple Silicon MPS, then CPU."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    """Make a run reproducible on whatever device it runs on.

    This does NOT make CPU and GPU produce identical numbers -- that is not
    achievable in PyTorch; CPU and CUDA kernels are different numerical
    implementations of the same math, and no seed or flag changes that. What
    this buys is narrower and still real: the same seed on the same device
    gives the same result every time, instead of cuDNN's autotuned kernel
    selection and CUDA's reduction-order nondeterminism adding run-to-run
    noise on top of the CPU/GPU gap that was already there.

    `warn_only=True` because a handful of ops used in this pipeline (some
    scatter/index-based ones) have no deterministic CUDA implementation;
    failing the run over those would trade a real problem for a worse one.
    cudnn.deterministic/benchmark cover the ops that matter most here
    (Conv2d, GRUCell) and always have a deterministic path.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def run_tag(environment: str, device: torch.device) -> str:
    """The string that keeps runs from different places from colliding.

    Used as a suffix on checkpoint filenames, result-file implementation
    names, and training-history filenames -- anywhere two runs of the same
    Config, from different places, would otherwise overwrite each other.
    """
    if environment not in ENVIRONMENTS:
        raise ValueError(f"unknown environment {environment!r}, expected one of {ENVIRONMENTS}")
    return f"{environment}-{device.type}"


def add_runtime_args(parser) -> None:
    """Shared --device / --env flags for train.py and evaluate.py."""
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
                         help="hardware for this process; independent of --env")
    parser.add_argument("--env", default="local", choices=list(ENVIRONMENTS),
                         help="which run this is, for tagging checkpoints/results -- "
                              "not necessarily where this process is running")
