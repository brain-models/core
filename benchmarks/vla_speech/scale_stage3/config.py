"""
Stage 3 configuration: image + text question -> text answer, at scale.

Diverges from stage 1/2 on purpose (see ../README.md's stage table): the
task changes from speech-out to text-out, because a from-scratch
action-output VLA needs a simulator this project does not have (see the
"Why text output, not actions" note in this folder's README), while
text-out reuses stage 1's exact-match/F1 evaluation machinery unchanged.

Dataset: a locally generated CLEVR-*style* compositional VQA dataset, not
the original Johnson et al. (2017) CLEVR download. See dataset.py's module
docstring for exactly why, and what would need to change to swap in the
real CLEVR release later.

Sizing note: `n_scenes` here (and the derived question count) is set for a
CPU smoke test, not the ~5-6h-on-L4 scale run. Set `--n-scenes` (via the
dataset CLI) to a few thousand for the real run -- see README.md's
"Scaling to the real run" section for the arithmetic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --- scene vocabulary ---------------------------------------------------
COLOURS = ["red", "blue", "green", "yellow", "purple", "cyan"]
SHAPES = ["circle", "square", "triangle"]
SIZES = ["small", "large"]
COUNT_WORDS = ["zero", "one", "two", "three", "four", "five", "six"]
YES_NO = ["yes", "no"]

# Closed answer vocabulary: every question template's answer falls in
# exactly one of these groups, so the task stays classification, not
# generation -- same design as stage 1's ANSWERS list, scaled up.
ANSWERS = sorted(set(COLOURS + SHAPES + SIZES + COUNT_WORDS + YES_NO))

# Question-token vocabulary: every word that appears in a rendered
# question template, plus special tokens. Built here (not learned from
# data) since the template set is fixed and known up front.
_QUESTION_WORDS = sorted(set(
    "what color is the shape size how many objects are there "
    "is there a".split()
    + COLOURS + SHAPES + SIZES
))
QUESTION_VOCAB = ["<pad>", "<unk>"] + _QUESTION_WORDS
QUESTION_MAX_LEN = 12  # measured: the longest template tokenizes to 9 words


@dataclass
class Config:
    name: str = "scale_stage3"

    # --- dataset (see dataset.py for the generator) ---
    n_scenes: int = 60             # smoke-test default; scale run: a few thousand
    image_size: int = 98           # 7x7 patches at DINOv2's patch_size=14
    min_objects: int = 3
    max_objects: int = 6
    questions_per_scene: int = 3   # one of each template, when answerable
    seed: int = 0
    split_scenes: tuple[float, float, float] = (0.7, 0.15, 0.15)  # train/val/test

    # --- vision (frozen) ---
    dinov2_variant: str = "dinov2_vits14"

    # --- text encoder (from scratch) ---
    text_embed_dim: int = 64
    text_hidden_dim: int = 128

    # --- brain dimensions (Group 1: interface widths) ---
    # `world` is sized so GRUWorldModel (fusion + GRUCell + predictor) lands
    # in the 10-20M trainable parameter range requested for the world model
    # component specifically -- GRUCell dominates at roughly 6 * world^2, so
    # world=1024 -> ~6.5M in the GRUCell alone; see README's parameter table
    # for the actual measured breakdown, not this estimate.
    embed: int = 256
    world: int = 1200
    goal: int = 64
    # NOTE, inherited from stage 1: action must equal actuator, because
    # ForwardModelCerebellum/MixtureOfExpertsCerebellum are square (dim=d.actuator)
    # but LinearMotorSystem's correction path expects action-sized input added
    # to an actuator-sized command. Kept equal here for the same reason stage
    # 1's config.py documents, not re-derived.
    action: int = 256
    actuator: int = 256
    speech: int = 128              # the "speech" subspace now carries an answer latent, not audio
    attention_control: int = 64
    regulation: int = 32

    # --- brain dimensions (Group 2: claim knobs) ---
    num_slots: int = 6
    memory_capacity: int = 2000
    top_k: int = 8

    # --- training ---
    epochs: int = 60
    batch_size: int = 16
    lr: float = 1e-3
    # No clipping is what let the full 4000-scene run collapse to the
    # majority baseline after epoch ~20 (see scale_stage3/README.md's
    # "Training collapsed after epoch 17") -- 1.0 is a conventional
    # starting value, not yet tuned for this model.
    grad_clip_norm: float = 1.0

    # --- paths ---
    data_dir: Path = field(default_factory=lambda: HERE / "data")
    ckpt_dir: Path = field(default_factory=lambda: HERE / "checkpoints")
    results_dir: Path = field(default_factory=lambda: HERE / "results")

    @property
    def answer_index(self) -> dict[str, int]:
        return {a: i for i, a in enumerate(ANSWERS)}


CONFIG = Config()
