"""
Stage 1 configuration: the pipeline test.

Every number here is chosen to make the pipeline run in seconds on a CPU,
not to make a model good. Frame counts are the one exception -- they were
measured rather than guessed, because getting them wrong silently truncates
audio and caps accuracy for a reason that looks like a modelling failure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Answer vocabulary: a closed set, so the frozen ASR decoder is a classifier
# rather than a sequence model. Stage 3 swaps it for a real tokenizer.
COLOURS = ["red", "blue", "green", "yellow"]
SHAPES = ["circle", "square", "triangle"]
ANSWERS = COLOURS + SHAPES

# Each image is asked both questions, with different correct answers, so a
# model that ignores the audio can score at most ~50%.
QUESTIONS = {
    "what colour is this": "colour",
    "what shape is this": "shape",
}

# Held-out voice is en_GB against en_US training voices: the accent shift
# makes the generalisation gate mean something.
VOICES_TRAIN = ["Fred", "Kathy", "Junior"]
VOICE_HELDOUT = "Daniel"
VOICE_ANSWER = "Fred"          # canonical voice for synthesis targets
RATES = [165, 185]             # speaking-rate jitter, train voices only


@dataclass
class Config:
    name: str = "dummy_tiny"

    # --- dataset ---
    n_images: int = 25
    image_size: int = 32
    seed: int = 0
    split_images: tuple[int, int, int] = (15, 5, 5)   # train / val / test

    # --- audio features (measured: 'triangle' needs 49 frames at hop 256) ---
    n_mels: int = 24
    question_frames: int = 96      # 1.54 s; longest question rendered 1.35 s
    answer_frames: int = 56        # 0.90 s; longest answer rendered 0.75 s

    # --- brain dimensions (Group 1: interface widths) ---
    embed: int = 32
    world: int = 64
    goal: int = 32
    # NOTE: action must equal actuator. The wiring feeds the cerebellum
    # `selected.action` and `ForwardModelCerebellum` is square, so its
    # correction comes out action-sized -- but LinearMotorSystem adds that to
    # an actuator-sized command. The defaults hide this (both are 32).
    action: int = 96
    actuator: int = 96             # must be >= speech, and == action
    speech: int = 64               # raised from 16: has to carry a spectrogram
    attention_control: int = 32
    regulation: int = 16

    # --- brain dimensions (Group 2: claim knobs) ---
    num_slots: int = 4
    memory_capacity: int = 64
    top_k: int = 2

    # --- speech apparatus (pretrained, then frozen) ---
    asr_hidden: int = 64
    asr_epochs: int = 300
    enc_pretrain_epochs: int = 300
    synth_hidden: int = 256

    # --- training the brain ---
    epochs: int = 400
    batch_size: int = 8
    lr: float = 1e-3
    aux_text_weight: float = 1.0   # CE through the frozen ASR, alongside mel L1
    # (0.1 initially; a small sweep over aux_text_weight x synth_hidden found
    # 1.0/256 clears the fit gate -- see pipeline_test_dummy/README.md)

    # --- paths ---
    data_dir: Path = field(default_factory=lambda: HERE / "data")
    ckpt_dir: Path = field(default_factory=lambda: HERE / "checkpoints")
    results_dir: Path = field(default_factory=lambda: HERE / "results")

    @property
    def answer_index(self) -> dict[str, int]:
        return {a: i for i, a in enumerate(ANSWERS)}


CONFIG = Config()
