"""
Speech rendering and log-mel feature extraction.

Two deliberate choices here.

**Text-to-speech is a dataset-build dependency, never a training one.** Audio
is rendered once with the macOS `say` binary, converted to log-mel features,
and the features are what gets checked in. Training reads features only, so a
Linux GPU box -- stage 2 and 3 -- never needs a speech synthesiser. Had TTS
been called from the training loop, stage 2 would have failed on the first
run for a reason that has nothing to do with the model.

**Features are computed with `torch.stft` and a hand-built mel filterbank,
not torchaudio.** The whole extraction is about forty lines and adds no
dependency to a project whose only requirement today is torch.
"""
from __future__ import annotations

import math
import shutil
import subprocess
import wave
from pathlib import Path

import torch

SAMPLE_RATE = 16_000
N_FFT = 512
HOP = 256


# --- rendering ---------------------------------------------------------------

def tts_available() -> bool:
    return shutil.which("say") is not None


def render(text: str, path: Path, voice: str, rate: int = 175) -> Path:
    """Render `text` to a 16 kHz mono 16-bit PCM WAV at `path`.

    16-bit PCM rather than float32 so the stdlib `wave` module can read it
    back; float32 WAV would need scipy or soundfile.
    """
    if not tts_available():
        raise RuntimeError(
            "`say` not found. Audio rendering needs macOS. Features are "
            "checked in, so training does not require this -- only rebuilding "
            "the dataset does."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["say", "-v", voice, "-r", str(rate), "-o", str(path),
         "--data-format=LEI16@16000", text],
        check=True, capture_output=True,
    )
    return path


def load_wav(path: Path) -> torch.Tensor:
    """Read a 16-bit PCM WAV into a mono float32 tensor in [-1, 1]."""
    with wave.open(str(path), "rb") as w:
        n_channels, sampwidth = w.getnchannels(), w.getsampwidth()
        if sampwidth != 2:
            raise ValueError(f"expected 16-bit PCM, got {sampwidth * 8}-bit")
        frames = w.readframes(w.getnframes())
    audio = torch.frombuffer(bytearray(frames), dtype=torch.int16).float() / 32768.0
    if n_channels > 1:
        audio = audio.view(-1, n_channels).mean(dim=1)
    return audio


# --- log-mel features --------------------------------------------------------

def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int, n_fft: int = N_FFT, sample_rate: int = SAMPLE_RATE,
    fmin: float = 40.0, fmax: float | None = None,
) -> torch.Tensor:
    """Triangular HTK-style mel filterbank, shape (n_mels, n_fft // 2 + 1)."""
    fmax = fmax or sample_rate / 2
    n_bins = n_fft // 2 + 1
    bin_hz = torch.linspace(0, sample_rate / 2, n_bins)

    mel_points = torch.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_points = torch.tensor([_mel_to_hz(float(m)) for m in mel_points])

    fb = torch.zeros(n_mels, n_bins)
    for m in range(n_mels):
        left, centre, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (bin_hz - left) / max(float(centre - left), 1e-6)
        falling = (right - bin_hz) / max(float(right - centre), 1e-6)
        fb[m] = torch.clamp(torch.minimum(rising, falling), min=0.0)
    return fb


def log_mel(
    waveform: torch.Tensor, n_mels: int, n_frames: int,
    n_fft: int = N_FFT, hop: int = HOP,
) -> torch.Tensor:
    """Waveform -> (n_mels, n_frames) log-mel, padded or trimmed to length."""
    if waveform.numel() < n_fft:
        waveform = torch.nn.functional.pad(waveform, (0, n_fft - waveform.numel()))
    spec = torch.stft(
        waveform, n_fft=n_fft, hop_length=hop,
        window=torch.hann_window(n_fft), return_complex=True, center=True,
    )
    power = spec.abs().pow(2)                                  # (bins, frames)
    mel = mel_filterbank(n_mels, n_fft) @ power                # (n_mels, frames)
    mel = torch.log(mel + 1e-6)

    frames = mel.shape[-1]
    if frames < n_frames:                       # pad with the log-floor value
        mel = torch.nn.functional.pad(mel, (0, n_frames - frames), value=math.log(1e-6))
    elif frames > n_frames:
        mel = mel[:, :n_frames]
    return mel


def griffin_lim(
    mel: torch.Tensor, n_mels: int, n_iters: int = 32,
    n_fft: int = N_FFT, hop: int = HOP,
) -> torch.Tensor:
    """Approximate a listenable waveform from a log-mel spectrogram.

    Parameter-free and lossy -- the mel projection is not invertible, so this
    is a pseudo-inverse plus phase reconstruction. Only for producing an
    artifact a human can listen to; never used in training or scoring.
    """
    power = (mel.exp() - 1e-6).clamp(min=0)
    fb = mel_filterbank(n_mels, n_fft)
    spec = torch.linalg.lstsq(fb, power).solution.clamp(min=0).sqrt()

    angles = torch.rand_like(spec) * 2 * math.pi
    window = torch.hann_window(n_fft)
    for _ in range(n_iters):
        stft = spec * torch.exp(1j * angles)
        wav = torch.istft(stft, n_fft=n_fft, hop_length=hop, window=window)
        rebuilt = torch.stft(
            wav, n_fft=n_fft, hop_length=hop, window=window, return_complex=True
        )
        angles = rebuilt.angle()
    return torch.istft(
        spec * torch.exp(1j * angles), n_fft=n_fft, hop_length=hop, window=window
    )


def write_wav(waveform: torch.Tensor, path: Path, sample_rate: int = SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = waveform.clamp(-1.0, 1.0)
    pcm = (clipped * 32767.0).to(torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return path
