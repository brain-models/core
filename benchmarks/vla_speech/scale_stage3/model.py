"""
Assemble the stage-3 VLA: image + text question -> text answer.

Reference `FeedforwardLoopBrain` wiring, unmodified -- same principle as
stage 1's model.py: this is a *preparation*, not a new architecture. Five
overrides relative to the stock reference brain (see
`preparations/_helpers.py`'s `_reference_subsystems`):

* **visual** gets `DINOv2FrozenEncoder` instead of `MLPVisionEncoder` --
  frozen, pretrained real-image features (see that module's docstring).
* **auditory slot repurposed as "instruction"**, carrying `GRUTextEncoder`
  instead of an audio encoder -- the dict key is just a label, not a
  contract (see `_reference_subsystems`); stage 3 has no audio at all.
* **hippocampus** -> `LearnedKeyHippocampus`, **basal_ganglia** ->
  `ActorCriticBasalGanglia`, **cerebellum** -> `MixtureOfExpertsCerebellum`
  -- the three swaps locked in for this stage (see this folder's README).
* **motor** stays `LinearMotorSystem`, but its `speech` subspace now feeds
  `TextAnswerHead` (a from-scratch text-classification head, see
  `motor/text_decoder.py`) instead of a spectrogram synthesiser -- no
  acoustic intermediate anywhere in this pipeline.

The somatosensory stream stays wired and zero-fed, for the same reason
stage 1 keeps it: dropping it means overriding `Dims.total_gated`, which
amygdala, hippocampus, and posterior cortex all depend on, for no benefit.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from brain_model.preparations import Dims, tiny_reference_brain
from brain_model.subsystems.basal_ganglia import ActorCriticBasalGanglia
from brain_model.subsystems.cerebellum import MixtureOfExpertsCerebellum
from brain_model.subsystems.hippocampus import LearnedKeyHippocampus
from brain_model.subsystems.motor import LinearMotorSystem, TextAnswerHead
from brain_model.subsystems.sensory import (
    DINOv2FrozenEncoder, GRUTextEncoder, MLPSomatosensoryEncoder,
)
from brain_model.subsystems.thalamus import SoftGainThalamus


def dims_from(cfg) -> Dims:
    return Dims(
        embed=cfg.embed, world=cfg.world, goal=cfg.goal, action=cfg.action,
        actuator=cfg.actuator, speech=cfg.speech,
        attention_control=cfg.attention_control, regulation=cfg.regulation,
        num_slots=cfg.num_slots, memory_capacity=cfg.memory_capacity,
        top_k=cfg.top_k,
    )


class VLAScaleModel(nn.Module):
    """Brain plus a text-answer head; no frozen output-side apparatus needed
    (unlike stage 1's frozen ASR) since the head trains directly with
    cross-entropy against text labels."""

    def __init__(self, cfg, question_vocab: list[str], answer_vocab: list[str],
                 dinov2_backbone: nn.Module | None = None):
        super().__init__()
        self.cfg = cfg
        d = dims_from(cfg)

        self.vision_encoder = DINOv2FrozenEncoder(
            out_dim=d.embed, variant=cfg.dinov2_variant, backbone=dinov2_backbone,
        )
        self.text_encoder = GRUTextEncoder(
            vocab_size=len(question_vocab), out_dim=d.embed,
            embed_dim=cfg.text_embed_dim, hidden_dim=cfg.text_hidden_dim,
        )
        sensory = {
            "visual": self.vision_encoder,
            "instruction": self.text_encoder,
            "somatosensory": MLPSomatosensoryEncoder((6, 16), d.embed),
        }
        self.brain = tiny_reference_brain(
            d,
            sensory_systems=sensory,
            # Must be overridden alongside sensory_systems: _reference_subsystems
            # builds its default thalamus keyed to visual/auditory/somatosensory
            # BEFORE overrides are applied, so a thalamus built for those keys
            # would KeyError on "instruction" once the sensory dict changes.
            thalamus=SoftGainThalamus(d.attention_control, {name: d.embed for name in sensory}),
            motor=LinearMotorSystem(action_dim=d.action, actuator_dim=d.actuator, speech_dim=d.speech),
            hippocampus=LearnedKeyHippocampus(
                episode_dim=d.total_gated, capacity=d.memory_capacity, top_k=d.top_k,
            ),
            basal_ganglia=ActorCriticBasalGanglia(action_dim=d.action),
            cerebellum=MixtureOfExpertsCerebellum(dim=d.actuator),
        )
        self.answer_head = TextAnswerHead(latent_dim=d.speech, vocab=answer_vocab)

    def forward(self, images: torch.Tensor, question_tokens: torch.Tensor) -> torch.Tensor:
        """-> answer logits, (B, len(answer_vocab))."""
        batch = images.shape[0]
        self.brain.reset()
        raw = {
            "visual": images,
            "instruction": question_tokens,
            "somatosensory": torch.zeros(batch, 6, 16, device=images.device),
        }
        command = self.brain.step(raw, reward=torch.zeros(batch, 1, device=images.device))
        if command.speech_command is None:
            raise RuntimeError(
                "no speech-subspace latent on MotorCommand -- check LinearMotorSystem(speech_dim=...)"
            )
        return self.answer_head(command.speech_command)

    def decode_answers(self, images: torch.Tensor, question_tokens: torch.Tensor) -> list[str]:
        with torch.no_grad():
            logits = self(images, question_tokens)
        return [self.answer_head.vocab[i] for i in logits.argmax(-1).tolist()]

    # --- accounting ---------------------------------------------------------

    def parameter_report(self) -> dict[str, int]:
        """Per-subsystem counts, separating frozen DINOv2 from everything
        else -- same pattern as stage 1's report, which separates the frozen
        ASR/audio encoder from the trainable brain."""
        report = dict(self.brain.parameter_counts())
        report["motor.answer_head"] = sum(
            p.numel() for p in self.answer_head.parameters() if p.requires_grad
        )
        report.pop("sensory.visual", None)
        report["[frozen] sensory.visual.dinov2_backbone"] = sum(
            p.numel() for p in self.vision_encoder.backbone.parameters()
        )
        report["sensory.visual.readout"] = sum(
            p.numel() for p in self.vision_encoder.readout.parameters()
        )
        return report

    def trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_batched(self, images: torch.Tensor, question_tokens: torch.Tensor,
                         batch_size: int = 32) -> torch.Tensor:
        """Run inference over a whole split in chunks, under `torch.no_grad()`.

        `forward()` runs one DINOv2 ViT pass plus a `world=1200` GRUCell step
        per example; a full split (thousands of examples at stage-3 scale,
        as opposed to the tens stage 1 ever had) in a single call exhausts
        GPU memory outright rather than merely running slowly -- this method
        exists so evaluation never does that, independent of how big the
        split being scored is.
        """
        outputs = []
        with torch.no_grad():
            for start in range(0, images.shape[0], batch_size):
                sel = slice(start, start + batch_size)
                outputs.append(self(images[sel], question_tokens[sel]))
        return torch.cat(outputs, dim=0)
