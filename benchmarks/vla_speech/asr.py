"""
The speech apparatus: pretrained on real synthesised speech, then frozen.

Both halves live here because they play the same role -- fixed peripheral
equipment of *measured* quality, so that anything the brain fails at cannot
be blamed on, or hidden by, the speech stack.

**Why the ASR decoder must be frozen.** Trained jointly with the brain, the
two collude: the brain emits an arbitrary code, the decoder learns to read
that code, the loss falls, and text accuracy looks excellent -- while nothing
in the middle is speech. Freezing a decoder that only ever saw genuine
synthesised audio forces the brain to produce something speech-shaped. This
is the single most important design decision in the pipeline, and it is easy
to get wrong in a way that looks like success.

**Why the audio encoder is pretrained rather than frozen at random.** A frozen
*randomly initialised* encoder is exactly the defect that made the original
speech-decoder demo collapse: fixed random features that no amount of
downstream training can reshape. Measured on this data, the L1 distance
between two different questions in the same voice (2.43) is barely larger
than between the same question in two voices (2.11) -- so voice variation is
nearly as large as content variation, and a random projection has no reason
to preserve the distinction that matters. Pretraining it to classify the
question across voices makes the frozen features voice-invariant and
content-bearing. It costs seconds.

Both report their own accuracy, which becomes the ceiling every brain number
is read against.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MelASRDecoder(nn.Module):
    """Log-mel spectrogram -> answer logits over a closed vocabulary.

    A classifier, not a sequence model, because the stage-1 answer set is
    closed. Stage 3 replaces this with a CTC or pretrained ASR head; the
    contract it has to keep is `(B, n_mels, n_frames) -> (B, n_answers)`.
    """

    def __init__(self, n_mels: int, n_frames: int, n_answers: int, hidden: int = 64):
        super().__init__()
        self.n_mels, self.n_frames = n_mels, n_frames
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 4)),
            nn.Flatten(),
            nn.Linear(32 * 4, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, n_answers),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = mel.unsqueeze(1) if mel.ndim == 3 else mel
        return self.net(x)


def _augment(mel: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Noise plus a small time shift, so a 28-clip set does not memorise.

    `generator` must live on the same device as `mel` -- torch requires a
    generator-based RNG call's generator and output tensor to match devices,
    so a CPU generator against a CUDA `mel` raises rather than silently
    running on the wrong device. Callers build the generator with
    `torch.Generator(device=mel.device)`.
    """
    noise = torch.randn(mel.shape, generator=generator, device=mel.device) * 0.15
    shift = int(torch.randint(-3, 4, (1,), generator=generator, device=mel.device).item())
    return torch.roll(mel + noise, shifts=shift, dims=-1)


def pretrain_asr(
    mel: torch.Tensor, labels: torch.Tensor, n_answers: int,
    hidden: int = 64, epochs: int = 300, lr: float = 1e-3, seed: int = 0,
    target_voice_rows: list[int] | None = None,
) -> tuple[MelASRDecoder, dict[str, float]]:
    """Fit the decoder on real synthesised answer audio, then freeze it.

    `mel`/`labels` are expected to already be on the target device -- moving
    them is the caller's responsibility (see runtime.py), matching how the
    rest of this pipeline handles device placement.
    """
    torch.manual_seed(seed)
    gen = torch.Generator(device=mel.device).manual_seed(seed)
    model = MelASRDecoder(mel.shape[1], mel.shape[2], n_answers, hidden).to(mel.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(_augment(mel, gen)), labels)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred = model(mel).argmax(dim=-1)
        clean = (pred == labels).float().mean().item()
        # The ceiling that actually binds is the decoder's accuracy on the
        # *synthesis target* voice, since that is the only voice the model is
        # ever trained to imitate. Averaging over voices flatters it.
        if target_voice_rows is not None:
            rows = torch.tensor(target_voice_rows)
            target = (pred[rows] == labels[rows]).float().mean().item()
        else:
            target = clean
        noisy = torch.stack([
            (model(_augment(mel, gen)).argmax(dim=-1) == labels).float().mean()
            for _ in range(20)
        ]).mean().item()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {
        "asr_ceiling_target_voice": target,   # the binding ceiling
        "asr_ceiling_all_voices": clean,
        "asr_ceiling_augmented": noisy,
    }


class _QuestionHead(nn.Module):
    """Throwaway head used only to give the audio encoder something to learn."""

    def __init__(self, embed_dim: int, n_questions: int):
        super().__init__()
        self.fc = nn.Linear(embed_dim, n_questions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def pretrain_audio_encoder(
    encoder: nn.Module, mel: torch.Tensor, question_idx: torch.Tensor,
    n_questions: int, epochs: int = 300, lr: float = 1e-3, seed: int = 0,
) -> dict[str, float]:
    """Train `encoder` to identify the question across voices, then freeze it.

    Mutates `encoder` in place (moving it to `mel`'s device) and discards the
    classification head -- only the voice-invariant representation is wanted.
    `question_idx` is moved to `mel`'s device; `mel` itself is the caller's
    responsibility, as elsewhere in this file.
    """
    torch.manual_seed(seed)
    encoder.to(mel.device)
    question_idx = question_idx.to(mel.device)
    gen = torch.Generator(device=mel.device).manual_seed(seed)
    head = _QuestionHead(encoder.embed_dim, n_questions).to(mel.device)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=lr
    )
    loss_fn = nn.CrossEntropyLoss()

    encoder.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        emb = encoder(_augment(mel, gen)).embedding
        loss = loss_fn(head(emb), question_idx)
        loss.backward()
        opt.step()

    encoder.eval()
    with torch.no_grad():
        acc = (head(encoder(mel).embedding).argmax(dim=-1) == question_idx).float().mean().item()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return {"audio_encoder_question_acc": acc}
