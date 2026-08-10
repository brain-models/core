"""
SpeechSynthHead: decode the motor speech subspace into a spectrogram.

`MotorCommand` already documents a speech subspace -- "downstream decoders
may optionally treat a prefix of it as a speech-related subspace" -- but the
only decoder in the tree so far maps that latent straight to text tokens.
That makes "speech" a relabelling of a classifier output: nothing acoustic
is ever produced, so nothing acoustic can be measured.

This head closes that gap. It maps the speech latent to a log-mel
spectrogram of the spoken response, which is the same representation the
auditory encoder consumes on the way in. The system becomes speech-in /
speech-out, and text is recovered by *decoding the generated audio* rather
than by reading a token head -- so text accuracy measures the speech, not a
shortcut around it.

Deliberately not a vocoder. Producing a mel spectrogram keeps the head small
and the loss well behaved; turning mel into a listenable waveform is a
separate, parameter-free step (Griffin-Lim) that belongs in tooling rather
than in the model.

Note on cost: generation is where the parameters go. At the tiny dimensions
used for a pipeline test this head can outweigh every brain subsystem
combined, which is expected -- predicting `n_mels x n_frames` outputs is
simply a bigger job than any single subsystem does. Report it separately
rather than letting it hide inside a total.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SpeechSynthHead(nn.Module):
    """Map a speech latent (B, speech_dim) to a log-mel spectrogram."""

    def __init__(
        self,
        speech_dim: int,
        n_mels: int = 24,
        n_frames: int = 48,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.speech_dim = speech_dim
        self.n_mels = n_mels
        self.n_frames = n_frames
        self.project = nn.Sequential(
            nn.Linear(speech_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, n_mels * n_frames),
        )
        # A light smoothing conv: neighbouring mel bins and frames are
        # correlated in real speech, and a bare linear layer has no way to
        # express that.
        self.smooth = nn.Conv2d(1, 1, kernel_size=3, padding=1)

    def forward(self, speech: torch.Tensor) -> torch.Tensor:
        flat = self.project(speech)
        mel = flat.view(-1, 1, self.n_mels, self.n_frames)
        mel = mel + self.smooth(mel)
        return mel.squeeze(1)  # (B, n_mels, n_frames)
