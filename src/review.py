"""Rà soát từng chỉnh sửa OCR trên toạ độ nguồn; không đọc bộ thuật ngữ đánh giá."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edits import WordEdit, apply_word_edits, word_edits
from guardrails import GuardConfig, apply_guard
from metrics import strip_vi_diacritics

# Danh sách ứng dụng độc lập với từ vựng dùng để chấm; bên gọi có thể bổ sung từ train.
DEFAULT_TERMS = frozenset({
    "doanh thu", "tai san", "no phai tra", "von chu so huu", "loi nhuan",
    "bao cao tai chinh", "cash flow", "balance sheet", "financial statements",
    "accounts receivable", "earnings per share",
})
# Đơn vị dễ trùng từ thường chỉ được tính khi cạnh token số; các đơn vị khác khớp nguyên dạng.
UNITS = frozenset({
    "vnd", "vnđ", "đ", "đồng", "usd", "eur", "gbp", "jpy", "cny", "sgd", "dollar", "dollars",
    "nghìn", "ngàn", "triệu", "trđ", "tỷ", "tỉ", "thousand", "thousands", "million", "millions",
    "mn", "mln", "billion", "billions", "bn", "percent", "percentage", "pct", "bps",
    "kg", "mg", "km", "cm", "mm", "m2", "m²", "m3", "m³", "kw", "kwh", "mw", "mwh",
    "tấn", "ton", "tons", "tonne", "tonnes", "lít", "shares", "share",
})
_NEAR_NUMBER_UNITS = frozenset({strip_vi_diacritics(unit) for unit in UNITS} | {"ha", "m", "g", "tr"})
UNIT_PHRASES = frozenset({"co phieu", "phan tram", "basis points", "per cent"})
UNIT_SYMBOLS = "%‰$€£¥₫"
ABBREVIATIONS = frozenset({
    "bctc", "gtgt", "tnhh", "ctcp", "eps", "ebitda", "ifrs", "gaap", "vat",
    "cty", "tp", "đvt", "dvt", "ltd", "inc", "corp", "jsc", "plc", "etc", "vs",
})
_ABBREVIATION = re.compile(r"(?<!\w)(?:[A-ZĐ][A-ZĐ\d]{1,}|(?:[A-Za-z]\.){2,})(?!\w)")
_LINE_BREAKS = "\n\r\x0b\x0c\x1c\x1d\x1e\x85  "


@dataclass(frozen=True)
class ReviewConfig:
    """Ngưỡng khởi đầu, chưa hiệu chỉnh; chỉ chọn lại trên tập phát triển riêng."""

    ocr_low: float
    model_accept: float
    model_reject: float
    theta_sim: float
    theta_len: float
    k_abs: int
    k_rel: float


def load_config(path: str | Path | None = None) -> ReviewConfig:
    config = ReviewConfig(**json.loads(
        Path(path or Path(__file__).with_name("review_config.json")).read_text(encoding="utf-8")
    ))
    if not (0 <= config.ocr_low <= 100 and 0 <= config.model_reject < config.model_accept <= 1):
        raise ValueError("Ngưỡng độ tin cậy không hợp lệ")
    return config


DEFAULT_CONFIG = load_config()


def split_edits(source: str, prediction: str) -> list[WordEdit]:
    """Giữ ranh giới dòng khi hai phía có cùng số dòng vật lý."""
    sources, predictions = source.splitlines(keepends=True), prediction.splitlines(keepends=True)
    if len(sources) != len(predictions):
        return word_edits(source, prediction)
    result = []
    offset = 0
    for src, pred in zip(sources, predictions):
        result.extend(WordEdit(offset + e.src_start, offset + e.src_end, e.src_text, e.new_text)
                      for e in word_edits(src, pred))
        offset += len(src)
    return result


def scores_for_edits(source: str, prediction: str, score_row: Mapping[str, Any]) -> list[float | None]:
    """Gộp điểm chuyển tiếp theo đoạn đích của từng chỉnh sửa, sau làm sạch định dạng."""
    # Phép xóa không có token đích nên để trống độ tin cậy thay vì dùng điểm cả dòng.
    raw = score_row.get("text", "")
    start = raw.find(prediction)
    if start < 0 or not prediction or raw.find(prediction, start + 1) >= 0:
        return [None] * len(word_edits(source, prediction))
    ends, logprobs = score_row.get("char_end", []), score_row.get("logprobs", [])
    if len(ends) != len(logprobs):
        raise ValueError("Điểm token không khớp vị trí ký tự")
    result = []
    delta = 0
    for edit in word_edits(source, prediction):
        left = start + edit.src_start + delta
        right = left + len(edit.new_text)
        values = []
        previous = 0
        buffered = []
        for end, value in zip(ends, logprobs):
            value = float(value)
            if not math.isfinite(value) or value > 0:
                raise ValueError("Log-xác suất token không hợp lệ")
            buffered.append(value)
            if end > previous:
                if left < right and previous < right and left < end:
                    values.extend(buffered)
                buffered = []
            previous = end
        result.append(math.exp(min(0.0, sum(values) / len(values))) if values else None)
        delta += len(edit.new_text) - (edit.src_end - edit.src_start)
    return result


def _key(text: str) -> str:
    return " ".join(strip_vi_diacritics(text).lower().split())


def _touches(start: int, end: int, left: int, right: int) -> bool:
    return left < end and start < right if start != end else left <= start <= right


@functools.lru_cache(maxsize=4096)
def _fold_char(ch: str) -> str:
    folded = strip_vi_diacritics(ch).lower()
    return folded if len(folded) == 1 else ch


def _term_spans(text: str, terms: Collection[str]) -> list[tuple[int, int]]:
    # Gập từng ký tự để toạ độ vẫn đúng khi văn bản có dấu kết hợp lẻ hoặc chữ hạ thường thành hai ký tự.
    folded = "".join(_fold_char(ch) for ch in text)
    return [m.span() for term in terms for m in re.finditer(
        r"(?<!\w)" + re.escape(_key(term)).replace(r"\ ", r"\s+") + r"(?!\w)", folded
    )]


def _is_numeric(text: str) -> bool:
    return any(ch.isnumeric() for ch in text)


def _neighbours(source: str, start: int, end: int, before: int, after: int) -> list[str]:
    """Các token liền trước start và liền sau end trên cùng dòng vật lý."""
    tokens = []
    left = start
    for _ in range(before):
        while left > 0 and source[left - 1].isspace() and source[left - 1] not in _LINE_BREAKS:
            left -= 1
        first = left
        while first > 0 and not source[first - 1].isspace():
            first -= 1
        if first == left:
            break
        tokens.append(source[first:left])
        left = first
    right = end
    for _ in range(after):
        while right < len(source) and source[right].isspace() and source[right] not in _LINE_BREAKS:
            right += 1
        last = right
        while last < len(source) and not source[last].isspace():
            last += 1
        if last == right:
            break
        tokens.append(source[right:last])
        right = last
    return tokens


def _marks(text: str) -> list[str]:
    return sorted(ch for ch in text if not ch.isalnum() and not ch.isspace())


def _touches_number(source: str, edit: WordEdit) -> bool:
    """Chỉnh sửa có chữ số, hoặc thêm/bớt dấu (âm, ngoặc, phân cách) sát một token số."""
    if _is_numeric(edit.src_text + edit.new_text):
        return True
    return _marks(edit.src_text) != _marks(edit.new_text) and any(
        _is_numeric(token) for token in _neighbours(source, edit.src_start, edit.src_end, 1, 1)
    )


def _unit_words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).lower())


def _touches_unit(source: str, edit: WordEdit, unit_spans: Sequence[tuple[int, int]]) -> bool:
    old, new = edit.src_text, edit.new_text
    words = _unit_words(old) + _unit_words(new)
    if any(ch in UNIT_SYMBOLS for ch in old + new) or set(words) & UNITS:
        return True
    if _term_spans(new, UNIT_PHRASES) or any(_touches(edit.src_start, edit.src_end, a, b) for a, b in unit_spans):
        return True
    return any(strip_vi_diacritics(word) in _NEAR_NUMBER_UNITS for word in words) and any(
        _is_numeric(token) for token in _neighbours(source, edit.src_start, edit.src_end, 2, 1)
    )


def _probability(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("Độ tin cậy mô hình phải nằm trong [0, 1]")
    return result


def _model_confidence(score: Any) -> float | None:
    if isinstance(score, Mapping):
        if "confidence" in score:
            return _probability(score["confidence"])
        value = score.get("mean_logprob")
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value) or value > 0:
            raise ValueError("Log-xác suất mô hình không hợp lệ")
        return _probability(math.exp(value))
    return _probability(score)


def _ocr_tokens(source: str, words: Sequence[Mapping[str, Any]] | None) -> list[tuple[int, int, float | None]]:
    if words is None:
        return []
    tokens = list(re.finditer(r"\S+", source))
    if len(tokens) != len(words) or any(t.group() != w.get("text") for t, w in zip(tokens, words)):
        raise ValueError("Các từ OCR phải khớp văn bản nguồn theo thứ tự")
    result = []
    for token, word in zip(tokens, words):
        value = word.get("conf")
        value = float(value) if value is not None else None
        confidence = value if value is not None and math.isfinite(value) and 0 <= value <= 100 else None
        result.append((*token.span(), confidence))
    return result


def _has_abbreviation(text: str) -> bool:
    tokens = re.findall(r"\w+", text)
    return bool(_ABBREVIATION.search(text) or any(
        token.lower() in ABBREVIATIONS or (token.isupper() and sum(ch.isalpha() for ch in token) >= 2)
        for token in tokens
    ))


def review_edits(
    source: str, prediction: str, *, lang: str = "vi", mode: str = "ocr",
    words: Sequence[Mapping[str, Any]] | None = None,
    edit_scores: Sequence[Any] | Mapping[str, Any] | None = None,
    config: ReviewConfig = DEFAULT_CONFIG, terms: Collection[str] = DEFAULT_TERMS,
) -> list[dict[str, Any]]:
    """Tách chỉnh sửa, gán loại và quyết định duyệt trên tọa độ nguồn nguyên văn."""
    if lang not in ("vi", "en") or mode not in ("ocr", "grammar"):
        raise ValueError("Ngôn ngữ hoặc chế độ không hợp lệ")
    edits = split_edits(source, prediction)
    ocr_tokens = _ocr_tokens(source, words)
    if edit_scores is not None and not isinstance(edit_scores, Mapping) and len(edit_scores) != len(edits):
        raise ValueError("Số điểm mô hình không khớp số chỉnh sửa")
    guard_config = GuardConfig(number_rule=False, theta_sim=config.theta_sim, theta_len=config.theta_len,
                               k_abs=config.k_abs, k_rel=config.k_rel)
    # Guard chạy theo dòng vật lý để không áp cổng độ dài của một trang cho từng dòng.
    allowed: set[tuple[int, int, str]] = set()
    source_lines, prediction_lines = source.splitlines(keepends=True), prediction.splitlines(keepends=True)
    if len(source_lines) == len(prediction_lines):
        offset = 0
        for src, pred in zip(source_lines, prediction_lines):
            src_body, pred_body = src.rstrip("\r\n"), pred.rstrip("\r\n")
            confidences = [conf for a, b, conf in ocr_tokens if offset <= a and b <= offset + len(src_body)]
            guarded = apply_guard(src_body, pred_body, lang, guard_config,
                                  confidences=confidences if words is not None else None).text
            # apply_guard chuẩn hoá hai mép; khôi phục khoảng trắng để giữ toạ độ nguồn.
            leading = src_body[:len(src_body) - len(src_body.lstrip())]
            trailing = src_body[len(src_body.rstrip()):]
            for edit in word_edits(src_body, leading + guarded.strip() + trailing):
                allowed.add((offset + edit.src_start, offset + edit.src_end, edit.new_text))
            offset += len(src)
    term_spans = _term_spans(source, terms)
    unit_spans = _term_spans(source, UNIT_PHRASES)
    digest = hashlib.sha256(json.dumps([source, prediction], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
    rows = []
    for index, edit in enumerate(edits):
        old, new = edit.src_text, edit.new_text
        edit_id = f"{digest}-{index}"
        number = _touches_number(source, edit)
        unit = _touches_unit(source, edit, unit_spans)
        abbreviation = _has_abbreviation(old) or _has_abbreviation(new)
        term = any(_touches(edit.src_start, edit.src_end, a, b) for a, b in term_spans)
        term = term or bool(_term_spans(new, terms))
        if mode == "grammar":
            kind = "Ngữ pháp"
        elif number:
            kind = "Số"
        elif abbreviation:
            kind = "Thuật ngữ"
        elif old != new and strip_vi_diacritics(old) == strip_vi_diacritics(new):
            kind = "Dấu"
        elif "".join(old.split()) == "".join(new.split()):
            kind = "Tách-gộp"
        elif term:
            kind = "Thuật ngữ"
        elif not old.strip() or not new.strip() or len(old.split()) != len(new.split()):
            kind = "Thiếu-thừa"
        else:
            kind = "Ký tự"
        values = [conf for a, b, conf in ocr_tokens if _touches(edit.src_start, edit.src_end, a, b)]
        known = [v for v in values if v is not None]
        ocr_min = min(known) if known else None
        ocr_mean = sum(known) / len(known) if known else None
        score = (edit_scores.get(edit_id) if isinstance(edit_scores, Mapping) else edit_scores[index]) \
            if edit_scores is not None else None
        confidence = _model_confidence(score)
        protected = number or unit or abbreviation or mode == "grammar"
        decision, reason = "pending", "insufficient_confidence"
        if protected:
            reason = "requires_review"
        elif (edit.src_start, edit.src_end, new) not in allowed:
            decision, reason = "auto_reject", "guard-v2"
        elif confidence is not None and confidence <= config.model_reject:
            decision, reason = "auto_reject", "model_confidence"
        elif (confidence is not None and confidence >= config.model_accept and
              values and len(known) == len(values) and ocr_min < config.ocr_low):
            decision, reason = "auto_apply", "confidence"
        rows.append({
            "id": edit_id, "edit_id": edit_id, "type": kind,
            "span": {"start": edit.src_start, "end": edit.src_end},
            "source": old, "replacement": new,
            "ocr_confidences": values, "ocr_confidence": {"min": ocr_min, "mean": ocr_mean},
            "model_confidence": confidence, "decision": decision, "reason": reason,
            "touches_number": number, "touches_unit": unit, "touches_abbreviation": abbreviation,
        })
    return rows


def rebuild_text(source: str, prediction: str, decisions: Mapping[str, str] | None = None,
                 **options: Any) -> str:
    """Dựng lại từ nguồn; chỉnh sửa chờ duyệt giữ nguyên cho đến khi được chấp nhận."""
    return apply_decisions(source, review_edits(source, prediction, **options), decisions)


def apply_decisions(source: str, edits: Sequence[Mapping[str, Any]],
                    decisions: Mapping[str, str] | None = None) -> str:
    """Áp quyết định lên danh sách do máy chủ tạo; từ chối id lạ và giá trị không hợp lệ."""
    decisions = decisions or {}
    ids = {edit["id"] for edit in edits}
    if set(decisions) - ids or any(value not in ("accept", "reject") for value in decisions.values()):
        raise ValueError("Quyết định hoặc edit_id không hợp lệ")
    accepted = []
    for edit in edits:
        if decisions.get(edit["id"], "accept" if edit["decision"] == "auto_apply" else "reject") == "accept":
            start, end = edit["span"]["start"], edit["span"]["end"]
            accepted.append(WordEdit(start, end, source[start:end], edit["replacement"]))
    return apply_word_edits(source, accepted)
