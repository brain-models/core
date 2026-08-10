"""
Assemble the VLA: image + spoken question -> spoken answer.

The wiring is the reference `FeedforwardLoopBrain`, unmodified. Two slots are
overridden:

* **auditory** gets `MelSpecAudioEncoder` instead of `MLPAudioEncoder`, since
  the reference encoder is built for a 512-sample waveform and collapses all
  temporal structure through a global pool -- see mel_spec.py.
* **motor** gets a wider actuator so the speech subspace can be 64 wide.
  `LinearMotorSystem` refuses `speech_dim > actuator_dim`, and 16 numbers
  cannot carry a spectrogram.

Everything else is the stock reference brain, which is the point: this is a
*preparation*, an experimental condition, not a new architecture.

The somatosensory stream stays wired and is fed zeros. Dropping it would mean
overriding `Dims.total_gated` -- depended on by amygdala, hippocampus and
posterior cortex at once -- for no benefit. Keeping it also leaves a genuinely
uninformative third stream in place, which is what a later thalamic
distraction experiment needs.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.preparations import Dims, tiny_reference_brain
from brain_model.subsystems.motor import LinearMotorSystem, SpeechSynthHead
from brain_model.subsystems.sensory import (
    MelSpecAudioEncoder, MLPSomatosensoryEncoder, MLPVisionEncoder,
)


def dims_from(cfg) -> Dims:
    return Dims(
        embed=cfg.embed, world=cfg.world, goal=cfg.goal, action=cfg.action,
        actuator=cfg.actuator, speech=cfg.speech,
        attention_control=cfg.attention_control, regulation=cfg.regulation,
        num_slots=cfg.num_slots, memory_capacity=cfg.memory_capacity,
        top_k=cfg.top_k,
    )


class VLASpeechModel(nn.Module):
    """Brain plus a speech-synthesis head, with a frozen ASR for readout."""

    def __init__(self, cfg, asr: nn.Module | None = None):
        super().__init__()
        self.cfg = cfg
        d = dims_from(cfg)

        self.audio_encoder = MelSpecAudioEncoder(
            n_mels=cfg.n_mels, n_frames=cfg.question_frames, embed_dim=d.embed,
        )
        sensory = {
            "visual": MLPVisionEncoder((3, cfg.image_size, cfg.image_size), d.embed),
            "auditory": self.audio_encoder,
            "somatosensory": MLPSomatosensoryEncoder((6, 16), d.embed),
        }
        self.brain = tiny_reference_brain(
            d,
            sensory_systems=sensory,
            motor=LinearMotorSystem(
                action_dim=d.action, actuator_dim=d.actuator, speech_dim=d.speech
            ),
        )
        self.synth = SpeechSynthHead(
            speech_dim=d.speech, n_mels=cfg.n_mels,
            n_frames=cfg.answer_frames, hidden_dim=cfg.synth_hidden,
        )
        self.asr = asr  # frozen; not a submodule parameter group we train

    def forward(self, images: torch.Tensor, question_mel: torch.Tensor) -> torch.Tensor:
        """-> predicted answer log-mel, (B, n_mels, answer_frames)."""
        batch = images.shape[0]
        self.brain.reset()
        raw = {
            "visual": images,
            "auditory": question_mel,
            "somatosensory": torch.zeros(batch, 6, 16, device=images.device),
        }
        command = self.brain.step(raw, reward=torch.zeros(batch, 1, device=images.device))
        if command.speech_command is None:
            raise RuntimeError(
                "no speech subspace on MotorCommand -- check LinearMotorSystem(speech_dim=...)"
            )
        # Deliberately NOT detached: the whole point is that the gradient
        # reaches the brain. The original demo detached here and froze the
        # brain, which is why only a random projection was ever read out.
        return self.synth(command.speech_command)

    def decode_text(self, mel: torch.Tensor, answers: list[str]) -> list[str]:
        """Run generated audio through the frozen decoder to recover text."""
        if self.asr is None:
            raise RuntimeError("no ASR decoder attached")
        with torch.no_grad():
            idx = self.asr(mel).argmax(dim=-1)
        return [answers[i] for i in idx.tolist()]

    # --- accounting ---------------------------------------------------------

    def parameter_report(self) -> dict[str, int]:
        """Per-subsystem counts, separating what trains from what is frozen.

        `brain.parameter_counts()` only counts parameters with requires_grad,
        so the frozen audio encoder would silently vanish from the breakdown.
        Report it explicitly instead.
        """
        report = dict(self.brain.parameter_counts())
        report["motor.speech_synth"] = sum(
            p.numel() for p in self.synth.parameters() if p.requires_grad
        )
        frozen_encoder = sum(p.numel() for p in self.audio_encoder.parameters())
        if not any(p.requires_grad for p in self.audio_encoder.parameters()):
            report.pop("sensory.auditory", None)
            report["[frozen] sensory.auditory"] = frozen_encoder
        if self.asr is not None:
            report["[frozen] asr_decoder"] = sum(p.numel() for p in self.asr.parameters())
        return report

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
