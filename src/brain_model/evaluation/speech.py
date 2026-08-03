"""Text-based evaluation helpers for decoded speech output."""
from __future__ import annotations

from collections import Counter


def simple_tokenize(text: str) -> list[str]:
    normalized = text.lower().strip()
    for char in ".,!?":
        normalized = normalized.replace(char, "")
    return [token for token in normalized.split() if token]


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if prediction.strip().lower() == reference.strip().lower() else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = simple_tokenize(prediction)
    ref_tokens = simple_tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0


def simple_text_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    exact_scores = [exact_match(p, r) for p, r in zip(predictions, references)]
    f1_scores = [token_f1(p, r) for p, r in zip(predictions, references)]
    return {
        "exact_match": sum(exact_scores) / len(exact_scores) if exact_scores else 0.0,
        "token_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
    }
