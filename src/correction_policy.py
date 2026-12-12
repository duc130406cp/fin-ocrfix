"""Target-free, conservative acceptance policy for exploratory comparisons."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from metrics import extract_numbers, normalize_text

POLICY_VERSION = "conservative-v1"


@dataclass(frozen=True)
class CorrectionDecision:
    text: str
    accepted: bool
    reasons: tuple[str, ...]


def review_correction(source: str, prediction: str) -> CorrectionDecision:
    source, prediction = normalize_text(source), normalize_text(prediction)
    reasons = []
    if not source:
        reasons.append("empty_source")
    if not prediction:
        reasons.append("empty_prediction")
    if extract_numbers(source) != extract_numbers(prediction):
        reasons.append("number_sequence_changed")
    if len(prediction) > max(3 * len(source), len(source) + 120):
        reasons.append("excessive_length")
    source_tokens, pred_tokens = source.split(), prediction.split()
    source_grams = Counter(zip(source_tokens, source_tokens[1:], source_tokens[2:]))
    pred_grams = Counter(zip(pred_tokens, pred_tokens[1:], pred_tokens[2:]))
    if any(count >= 3 and count > source_grams[gram] for gram, count in pred_grams.items()):
        reasons.append("repeated_phrase")
    return CorrectionDecision(source if reasons else prediction, not reasons, tuple(reasons))
