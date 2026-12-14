"""Tính chỉ số mở rộng cho sửa lỗi OCR, gồm chỉnh sửa, số liệu, thuật ngữ và dấu tiếng Việt."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from rapidfuzz.distance import Levenshtein

import guardrails
from edits import Edit, char_edits, word_edits
from metrics import (
    ERROR_LABELS,
    Term,
    error_type_fix_rates,
    find_terms,
    normalize_text,
    strip_vi_diacritics,
    vi_syllables,
)

# Hằng số

# Dấu phân cách hàng nghìn theo ngôn ngữ; dấu còn lại là dấu thập phân.
LOCALE_THOUSANDS: dict[str, str] = {"vi": ".", "en": ","}

EDGE_CHAR_MAP = str.maketrans(
    {"’": "'", "‘": "'", "‛": "'", "ʼ": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-"}
)
EDGE_FINAL_PUNCT = ".;:,"

# Dùng guardrails.number_tokens để bỏ qua mã và giữ 1'000 thành một token.
_PCT_RE = re.compile(r" ?%")

# Lớp của một token số đích so với văn bản x, kèm mức nghiêm trọng (None = đúng).
NUMBER_SEVERITY: dict[str, int | None] = {
    "OK": None,
    "FORMAT": 0,
    "DIGIT_SUB": 1,
    "SEP_CHANGE": 2,
    "DIGIT_INS": 2,
    "DIGIT_DEL": 2,
    "SIGN": 2,
    "PCT": 2,
    "SPLIT": 2,
    "MERGE": 2,
    "DELETED": 3,
    "SPURIOUS": 3,
}
NUMBER_CLASSES: tuple[str, ...] = tuple(NUMBER_SEVERITY)
# Lớp giữ nguyên giá trị; mọi lớp khác là đổi giá trị (ValueChangeIntroduced, giao thức mục 5).
VALUE_PRESERVING = frozenset({"OK", "FORMAT"})

# Ký tự OCR hay nhầm với chữ số.
DIGIT_LOOKALIKES = frozenset("OoIl|SB")

# "Đồng" chỉ là đơn vị khi đứng sau số hoặc từ quy mô để tránh đếm "hợp đồng", "Hội đồng".
UNIT_RE = re.compile(
    r"(?<!\w)(?:"
    r"triệu|nghìn|ngàn|vnd|vnđ|usd|millions?|billions?|thousands?|bn|mn"
    r"|t[ỷỉ](?!\s(?:lệ|giá|trọng|suất)(?!\w))"
    r"|(?:(?<=\d\s)|(?<=triệu\s)|(?<=t[ỷỉ]\s)|(?<=nghìn\s)|(?<=ngàn\s))đồng"
    r")(?!\w)|%",
    re.IGNORECASE,
)
UNIT_CANONICAL: dict[str, str] = {
    "tỉ": "tỷ",
    "ngàn": "nghìn",
    "vnđ": "vnd",
    "millions": "million",
    "billions": "billion",
    "thousands": "thousand",
}
UNIT_STATUSES: tuple[str, ...] = ("ok", "changed", "deleted")

ABBREVIATION_RE = re.compile(r"(?<!\w)[A-ZĐ]{2,7}(?!\w)")

# Dấu thanh tiếng Việt dạng tổ hợp: huyền, sắc, ngã, hỏi, nặng.
TONE_MARKS = frozenset("\u0300\u0301\u0303\u0309\u0323")
SYLLABLE_STATUSES: tuple[str, ...] = ("OK", "DIAC", "TONEPOS", "BASE")


# Tiện ích chung


def _ratio(num: float, den: float) -> float:
    return num / den if den else math.nan


def _same_length(*seqs: Sequence[Any]) -> int:
    lengths = [len(seq) for seq in seqs]
    if len(set(lengths)) > 1:
        raise ValueError(f"Các danh sách phải cùng độ dài: {lengths}")
    return lengths[0] if lengths else 0


def _normalize_all(*seqs: Sequence[str]) -> list[list[str]]:
    _same_length(*seqs)
    return [[normalize_text(x) for x in seq] for seq in seqs]


def _thousands_separator(lang: str) -> str:
    try:
        return LOCALE_THOUSANDS[lang]
    except KeyError:
        raise ValueError(f"lang phải là một trong {sorted(LOCALE_THOUSANDS)}: {lang!r}") from None


def _alignment(a: str, b: str) -> tuple[list[int], list[int]]:
    """Ánh xạ ký tự theo opcodes Levenshtein: a2b[i] là vị trí trong b khớp với a[i], -1 nếu a[i]
    bị xoá; b2a tương tự theo chiều ngược lại."""
    a2b, b2a = [-1] * len(a), [-1] * len(b)
    for op in Levenshtein.opcodes(a, b):
        if op.tag in ("equal", "replace"):
            for k in range(min(op.src_end - op.src_start, op.dest_end - op.dest_start)):
                a2b[op.src_start + k] = op.dest_start + k
                b2a[op.dest_start + k] = op.src_start + k
    return a2b, b2a


def _project(mapping: Sequence[int], start: int, end: int) -> tuple[int, int] | None:
    """Đoạn [lo, hi) ở phía bên kia ứng với [start, end), gồm cả ký tự được chèn nằm giữa nhưng
    không gồm phần chèn ở hai biên. None nếu mọi ký tự của đoạn đều bị xoá."""
    aligned = [j for j in mapping[start:end] if j >= 0]
    return (aligned[0], aligned[-1] + 1) if aligned else None


def _overlaps(start: int, end: int, span: tuple[int, int] | None) -> bool:
    return span is not None and start < span[1] and span[0] < end


# 2.2 CER biên và CER% có cắt


def edge_view(text: str) -> str:
    """Chuẩn hóa dấu câu ở biên dòng và chữ cái đầu tiên mà không đổi dấu bên trong số."""
    text = normalize_text(text).translate(EDGE_CHAR_MAP)
    if text and text[-1] in EDGE_FINAL_PUNCT and not text[-2:-1].isdecimal():
        text = text[:-1]
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + ch.casefold() + text[i + 1 :]
    return text


def cer_edge(preds: Sequence[str], targets: Sequence[str]) -> float:
    """CER corpus trên edge_view: Σ Lev(f(pred), f(target)) / Σ |f(target)|."""
    _same_length(preds, targets)
    views = [(edge_view(p), edge_view(t)) for p, t in zip(preds, targets)]
    errors = sum(Levenshtein.distance(p, t) for p, t in views)
    return _ratio(errors, sum(len(t) for _, t in views))


def kanerva_cer_reduction(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str]
) -> dict[str, Any]:
    """Tính trung bình mức giảm CER có cắt theo dòng, với trọng số là độ dài nguồn."""
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)
    weighted = weights = 0.0
    n_defined = 0
    for p, s, t in zip(norm_p, norm_s, norm_t):
        e_s = Levenshtein.distance(s, t)
        if not t or e_s == 0:
            continue
        n_defined += 1
        e_h = Levenshtein.distance(p, t)
        weighted += max(-1.0, (e_s - e_h) / e_s) * len(s)
        weights += len(s)
    return {
        "rate": _ratio(weighted, weights),
        "n_defined": n_defined,
        "n_undefined": len(norm_t) - n_defined,
    }


# 2.3 Kết quả theo dòng


def line_outcomes(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str]
) -> dict[str, Any]:
    """Tổng hợp CER, số dòng tốt hơn hoặc tệ hơn và các tỷ lệ làm hỏng dòng đúng."""
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)
    n = len(norm_t)
    e_h = [Levenshtein.distance(p, t) for p, t in zip(norm_p, norm_t)]
    e_s = [Levenshtein.distance(s, t) for s, t in zip(norm_s, norm_t)]
    lengths = [len(t) for t in norm_t]
    clean = [s == t for s, t in zip(norm_s, norm_t)]
    exact = [p == t for p, t in zip(norm_p, norm_t)]
    total = sum(lengths)
    n_clean = sum(clean)
    better = sum(h < s for h, s in zip(e_h, e_s))
    worse = sum(h > s for h, s in zip(e_h, e_s))
    corrupted = sum(c and not x for c, x in zip(clean, exact))
    fixed = sum(x and not c for c, x in zip(clean, exact))
    cer, cer_src = _ratio(sum(e_h), total), _ratio(sum(e_s), total)
    exact_rate, exact_rate_src = _ratio(sum(exact), n), _ratio(n_clean, n)
    return {
        "cer": cer,
        "cer_src": cer_src,
        "delta_cer": cer - cer_src,
        "lines_better": better,
        "lines_tied": n - better - worse,
        "lines_worse": worse,
        "worse_rate": _ratio(worse, n),
        "n_clean": n_clean,
        "clean_corrupted": corrupted,
        "clean_corrupted_rate": _ratio(corrupted, n_clean),
        "n_dirty": n - n_clean,
        "dirty_fixed": fixed,
        "dirty_fix_rate": _ratio(fixed, n - n_clean),
        "exact_line_rate": exact_rate,
        "exact_line_rate_src": exact_rate_src,
        "net_exact": exact_rate - exact_rate_src,
        "added_error_rate": _ratio(sum(max(h - s, 0) for h, s in zip(e_h, e_s)), total),
        "removed_error_rate": _ratio(sum(max(s - h, 0) for h, s in zip(e_h, e_s)), total),
        "line_e_h": e_h,
        "line_e_s": e_s,
        "line_target_len": lengths,
        "line_clean": clean,
    }


# 2.4 Chỉnh sửa: trích xuất, ghép, P/R/F0.5


@dataclass(frozen=True)
class EditMatch:
    """Kết quả ghép chỉnh sửa gold với chỉnh sửa hệ thống, theo đúng thứ tự đầu vào."""

    gold_detected: tuple[bool, ...]
    gold_corrected: tuple[bool, ...]
    hyp_on_gold: tuple[bool, ...]
    hyp_correct: tuple[bool, ...]


def extract_edits(source: str, other: str) -> list[Edit]:
    """Tách chỉnh sửa mức từ trên tọa độ nguồn sau chuẩn hóa."""
    return [
        Edit(e.src_start, e.src_end, e.new_text)
        for e in word_edits(normalize_text(source), normalize_text(other))
    ]


def extract_char_edits(source: str, other: str) -> list[Edit]:
    """Chỉnh sửa mức ký tự (edits.char_edits) trên hai chuỗi đã chuẩn hoá, dùng cho nhãn loại lỗi.
    Ví dụ "rnay" -> "may" cho [Edit(0, 2, "m")]."""
    return char_edits(normalize_text(source), normalize_text(other))


def edits_overlap(a: Edit, b: Edit) -> bool:
    """Hai đoạn source chồng lấn thực sự, hoặc một bên là phép chèn nằm trong hay sát biên bên kia."""
    if max(a.start, b.start) < min(a.end, b.end):
        return True
    if a.start == a.end and b.start <= a.start <= b.end:
        return True
    return b.start == b.end and a.start <= b.start <= a.end


def match_edits(gold: Sequence[Edit], hyp: Sequence[Edit]) -> EditMatch:
    """Ghép chỉnh sửa gold và dự đoán theo vùng chồng lấn hoặc vùng và chuỗi thay thế trùng nhau."""
    gold_set, hyp_set = set(gold), set(hyp)
    return EditMatch(
        gold_detected=tuple(any(edits_overlap(g, h) for h in hyp) for g in gold),
        gold_corrected=tuple(g in hyp_set for g in gold),
        hyp_on_gold=tuple(any(edits_overlap(h, g) for g in gold) for h in hyp),
        hyp_correct=tuple(h in gold_set for h in hyp),
    )


def f_beta(precision: float, recall: float, beta: float = 0.5) -> float:
    """F_beta = (1 + β²)·P·R / (β²·P + R); 0 khi P = R = 0, NaN nếu P hoặc R là NaN."""
    if math.isnan(precision) or math.isnan(recall):
        return math.nan
    den = beta**2 * precision + recall
    return (1 + beta**2) * precision * recall / den if den else 0.0


def _is_numeric_edit(source: str, edit: Edit, changed: str) -> bool:
    before = source[edit.start - 1 : edit.start] if edit.start else ""
    after = source[edit.end : edit.end + 1]
    if any(ch.isdecimal() for ch in changed):
        return True
    if before.isdecimal() and after.isdecimal():
        return True
    return (
        bool(changed)
        and set(changed) <= DIGIT_LOOKALIKES
        and (before.isdecimal() or after.isdecimal())
    )


def edit_labels(source: str, edit: Edit) -> tuple[str, ...]:
    """Gán nhãn loại lỗi cho một chỉnh sửa trên nguồn đã chuẩn hóa."""
    old, new = source[edit.start : edit.end], edit.replacement
    found = set()
    if old.count(" ") != new.count(" "):
        found.add("TACH")
    old_core, new_core = old.replace(" ", ""), new.replace(" ", "")
    if old_core == new_core:
        found.add("TACH")
        if _is_numeric_edit(source, edit, ""):
            found.add("SO")
    elif _is_numeric_edit(source, edit, old_core + new_core):
        found.add("SO")
    elif (
        old_core
        and new_core
        and old_core.lower() != new_core.lower()
        and strip_vi_diacritics(old_core).lower() == strip_vi_diacritics(new_core).lower()
    ):
        found.add("DAU")
    elif not old_core or not new_core:
        found.add("MAT")
    else:
        found.add("KT")
        if len(old_core) != len(new_core):
            found.add("MAT")
    return tuple(label for label in ERROR_LABELS if label in found)


def word_edit_labels(source: str, edit: Edit) -> tuple[str, ...]:
    """Nhãn của một chỉnh sửa mức từ: hợp edit_labels của các chỉnh sửa mức ký tự bên trong nó."""
    old = source[edit.start : edit.end]
    found = {
        label
        for e in char_edits(old, edit.replacement)
        for label in edit_labels(source, Edit(edit.start + e.start, edit.start + e.end,
                                              e.replacement))
    }
    return tuple(label for label in ERROR_LABELS if label in found)


def error_type_tags(source: str, target: str) -> list[str]:
    """Gộp nhãn lỗi của các chỉnh sửa gold theo thứ tự ERROR_LABELS; dòng sạch trả về []."""
    source = normalize_text(source)
    found = {label for e in extract_char_edits(source, target) for label in edit_labels(source, e)}
    return [label for label in ERROR_LABELS if label in found]


def edit_scores(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str]
) -> dict[str, Any]:
    """Tính P/R/F0.5 phát hiện và sửa lỗi theo chỉnh sửa mức từ trên toàn tập."""
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)
    totals: Counter[str] = Counter()
    by_type = {label: Counter() for label in ERROR_LABELS}
    lines: dict[str, list[Any]] = {
        "line_edit_n_gold": [],
        "line_edit_n_hyp": [],
        "line_edit_gold_corrected": [],
        "line_edit_hyp_correct": [],
        "line_edit_gold_detected": [],
        "line_edit_hyp_on_gold": [],
        "line_error_types": [],
        "line_introduced_types": [],
    }
    for p, s, t in zip(norm_p, norm_s, norm_t):
        gold, hyp = extract_edits(s, t), extract_edits(s, p)
        match = match_edits(gold, hyp)
        line_types: set[str] = set()
        introduced: set[str] = set()
        for edit, det, cor in zip(gold, match.gold_detected, match.gold_corrected):
            w = edit.weight
            totals.update(
                gold=1, gold_w=w, gold_det=det, gold_det_w=w * det, gold_cor=cor, gold_cor_w=w * cor
            )
            for label in word_edit_labels(s, edit):
                line_types.add(label)
                by_type[label].update(gold=1, corrected=cor)
        for edit, on_gold, ok in zip(hyp, match.hyp_on_gold, match.hyp_correct):
            w = edit.weight
            totals.update(hyp=1, hyp_w=w, hyp_det=on_gold, hyp_det_w=w * on_gold, hyp_cor=ok)
            totals.update(hyp_cor_w=w * ok, spurious=not on_gold)
            for label in word_edit_labels(s, edit):
                by_type[label].update(hyp=1, hyp_correct=ok, introduced=not on_gold)
                if not on_gold:
                    introduced.add(label)
        lines["line_edit_n_gold"].append(len(gold))
        lines["line_edit_n_hyp"].append(len(hyp))
        lines["line_edit_gold_corrected"].append(sum(match.gold_corrected))
        lines["line_edit_hyp_correct"].append(sum(match.hyp_correct))
        lines["line_edit_gold_detected"].append(sum(match.gold_detected))
        lines["line_edit_hyp_on_gold"].append(sum(match.hyp_on_gold))
        lines["line_error_types"].append([lab for lab in ERROR_LABELS if lab in line_types])
        lines["line_introduced_types"].append([lab for lab in ERROR_LABELS if lab in introduced])

    def precision(key: str) -> float:
        den = totals["hyp_w" if key.endswith("_w") else "hyp"]
        return totals[key] / den if den else 1.0

    def recall(key: str) -> float:
        den = totals["gold_w" if key.endswith("_w") else "gold"]
        return totals[key] / den if den else 1.0

    result: dict[str, Any] = {
        "edit_n_gold": totals["gold"],
        "edit_n_hyp": totals["hyp"],
        "edit_n_spurious": totals["spurious"],
        "edit_gold_chars": totals["gold_w"],
        "edit_hyp_chars": totals["hyp_w"],
    }
    for task, short in (("corr", "cor"), ("det", "det")):
        for suffix in ("", "_w"):
            p, r = precision(f"hyp_{short}{suffix}"), recall(f"gold_{short}{suffix}")
            result[f"edit_{task}_p{suffix}"] = p
            result[f"edit_{task}_r{suffix}"] = r
            result[f"edit_{task}_f05{suffix}"] = f_beta(p, r)
    for label in ERROR_LABELS:
        counts = by_type[label]
        result[f"type_{label}_n_gold"] = counts["gold"]
        result[f"type_{label}_fix_rate"] = _ratio(counts["corrected"], counts["gold"])
        result[f"type_{label}_n_hyp"] = counts["hyp"]
        result[f"type_{label}_precision"] = _ratio(counts["hyp_correct"], counts["hyp"])
        result[f"type_{label}_introduced"] = counts["introduced"]
    result.update(lines)
    return result


# 2.5a Số liệu và đơn vị


@dataclass(frozen=True)
class NumberToken:
    """Token số với tọa độ [start, end), phần thân và cờ dấu âm."""

    start: int
    end: int
    text: str
    body: str
    negative: bool
    percent: bool

    @property
    def digits(self) -> str:
        """Các vị trí chữ số của body (chữ số và ký tự dễ nhầm, bỏ dấu phân cách)."""
        return "".join(ch for ch in self.body if ch not in guardrails.SEPARATORS)

    @property
    def separators(self) -> str:
        return "".join(ch for ch in self.body if ch in guardrails.SEPARATORS)


def number_tokens(text: str) -> list[NumberToken]:
    """Tách token số trên tọa độ văn bản, phân biệt ngoặc âm với dấu ngoặc lẻ."""
    tokens = []
    for tok in guardrails.number_tokens(text)[0]:
        paired = tok.open_paren and tok.close_paren
        start = tok.sign_start if tok.minus else tok.start
        if paired:
            start = len(text[:start].rstrip(" ")) - 1
        end = tok.end
        pct = _PCT_RE.match(text, end) if tok.pct else None
        if pct:
            end = pct.end()
        if paired:
            rest = text[end:]
            end += len(rest) - len(rest.lstrip(" %")) + 1
        tokens.append(
            NumberToken(
                start=start,
                end=end,
                text=text[start:end],
                body=tok.body,
                negative=tok.minus or paired,
                percent=tok.pct,
            )
        )
    return tokens


def _ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.decimal(ch)) for ch in text if ch.isdecimal())


def parse_number(body: str, lang: str) -> Decimal:
    """Đọc giá trị tuyệt đối của token số theo dấu phân cách của ngôn ngữ."""
    thousands = _thousands_separator(lang)
    seps = [i for i, ch in enumerate(body) if ch in ".,"]
    decimal_at = None
    if seps:
        last = seps[-1]
        tail_len = len(body) - last - 1
        if len({body[i] for i in seps}) == 2:
            decimal_at = last
        elif tail_len != 3 or (len(seps) == 1 and body[last] != thousands):
            decimal_at = last
    integer = body if decimal_at is None else body[:decimal_at]
    fraction = "" if decimal_at is None else body[decimal_at + 1 :]
    return Decimal(f"{_ascii_digits(integer) or '0'}.{_ascii_digits(fraction) or '0'}")


def _is_subsequence(short: str, long: str) -> bool:
    chars = iter(long)
    return all(ch in chars for ch in short)


def _compare_tokens(ref: NumberToken, out: NumberToken, lang: str) -> str:
    if out.text == ref.text:
        return "OK"
    if out.negative != ref.negative:
        return "SIGN"
    if out.percent != ref.percent:
        return "PCT"
    if len(out.digits) > len(ref.digits):
        return "DIGIT_INS"
    if len(out.digits) < len(ref.digits):
        return "DIGIT_DEL"
    if out.digits != ref.digits:
        return "DIGIT_SUB"
    # FORMAT chỉ đổi cách nhóm mà giữ giá trị; đổi dấu phân cách khác là SEP_CHANGE.
    a, b = ref.separators, out.separators
    same_value = parse_number(out.body, lang) == parse_number(ref.body, lang)
    if same_value and (_is_subsequence(a, b) or _is_subsequence(b, a)):
        return "FORMAT"
    return "SEP_CHANGE"


def _spurious_tokens(
    target: str, outs: Sequence[NumberToken], x2t: Sequence[int]
) -> list[NumberToken]:
    """Token số của x mà đoạn chiếu về target không chứa chữ số nào."""
    found = []
    for out in outs:
        span = _project(x2t, out.start, out.end)
        if span is None or not any(ch.isdecimal() for ch in target[span[0] : span[1]]):
            found.append(out)
    return found


def _count_spurious(target: str, outs: Sequence[NumberToken], x2t: Sequence[int]) -> int:
    return len(_spurious_tokens(target, outs, x2t))


def _number_line(
    target: str, other: str, lang: str, alignment: tuple[list[int], list[int]]
) -> tuple[list[str], list[NumberToken]]:
    t2x, x2t = alignment
    refs, outs = number_tokens(target), number_tokens(other)
    covered = []
    for out in outs:
        span = _project(x2t, out.start, out.end)
        covered.append(sum(_overlaps(ref.start, ref.end, span) for ref in refs))
    classes = []
    for ref in refs:
        span = _project(t2x, ref.start, ref.end)
        hits = [m for m, out in enumerate(outs) if _overlaps(out.start, out.end, span)]
        if not hits:
            classes.append("DELETED")
        elif len(hits) > 1:
            classes.append("SPLIT")
        elif covered[hits[0]] > 1:
            classes.append("MERGE")
        else:
            classes.append(_compare_tokens(ref, outs[hits[0]], lang))
    return classes, _spurious_tokens(target, outs, x2t)


def _unaligned_spurious(source: str, pred: str, spurious: Sequence[NumberToken]) -> int:
    """Số token SPURIOUS của pred không gióng được với token số nào của source."""
    if not spurious:
        return 0
    p2s = _alignment(pred, source)[0]
    src_tokens = number_tokens(source)
    return sum(
        not any(_overlaps(tok.start, tok.end, _project(p2s, out.start, out.end))
                for tok in src_tokens)
        for out in spurious
    )


def classify_numbers(target: str, other: str, lang: str) -> list[str]:
    """Phân loại từng token số đích bằng cách chiếu vùng của nó sang văn bản đối chiếu."""
    target, other = normalize_text(target), normalize_text(other)
    _thousands_separator(lang)
    return _number_line(target, other, lang, _alignment(target, other))[0]


def spurious_numbers(target: str, other: str) -> int:
    """Số token số trong other mà đoạn chiếu về target không chứa chữ số nào (số "ảo")."""
    target, other = normalize_text(target), normalize_text(other)
    return _count_spurious(target, number_tokens(other), _alignment(target, other)[1])


def _unit_key(word: str) -> str:
    word = word.lower()
    return UNIT_CANONICAL.get(word, word)


def _unit_line(target: str, other: str, alignment: tuple[list[int], list[int]]) -> list[str]:
    t2x = alignment[0]
    found = [(m.start(), m.end(), _unit_key(m.group(0))) for m in UNIT_RE.finditer(other)]
    statuses = []
    for m in UNIT_RE.finditer(target):
        span = _project(t2x, m.start(), m.end())
        projected = other[span[0] : span[1]] if span else ""
        keys = {key for start, end, key in found if _overlaps(start, end, span)}
        # "đồng" chỉ được nhận là đơn vị nhờ ngữ cảnh, nên so cả đoạn chiếu với chính từ đó.
        if _unit_key(m.group(0)) in keys | {_unit_key(projected)}:
            statuses.append("ok")
        elif keys or any(ch.isalnum() for ch in projected):
            statuses.append("changed")
        else:
            statuses.append("deleted")
    return statuses


def unit_statuses(target: str, other: str) -> list[str]:
    """Đánh dấu từng từ quy mô hoặc đơn vị trong đích là giữ nguyên, thay đổi hoặc bị xóa."""
    target, other = normalize_text(target), normalize_text(other)
    return _unit_line(target, other, _alignment(target, other))


def number_fidelity(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str], lang: str
) -> dict[str, Any]:
    """Đo độ trung thực số liệu và đơn vị với mẫu số cố định từ đích."""
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)
    _thousands_separator(lang)
    pairs: Counter[tuple[str, str]] = Counter()
    unit_pairs: Counter[tuple[str, str]] = Counter()
    spurious = spurious_src = spurious_introduced = 0
    lines: dict[str, list[int]] = {
        "line_num_n": [],
        "line_num_src_ok": [],
        "line_num_broken": [],
        "line_num_repaired": [],
    }
    for p, s, t in zip(norm_p, norm_s, norm_t):
        align_s, align_p = _alignment(t, s), _alignment(t, p)
        classes_s, spur_s = _number_line(t, s, lang, align_s)
        classes_p, spur_p = _number_line(t, p, lang, align_p)
        pairs.update(zip(classes_s, classes_p))
        lines["line_num_n"].append(len(classes_s))
        lines["line_num_src_ok"].append(sum(a == "OK" for a in classes_s))
        lines["line_num_broken"].append(
            sum(a == "OK" and b != "OK" for a, b in zip(classes_s, classes_p))
        )
        lines["line_num_repaired"].append(
            sum(a != "OK" and b == "OK" for a, b in zip(classes_s, classes_p))
        )
        unit_pairs.update(zip(_unit_line(t, s, align_s), _unit_line(t, p, align_p)))
        spurious += len(spur_p)
        spurious_src += len(spur_s)
        spurious_introduced += _unaligned_spurious(s, p, spur_p)

    n = sum(pairs.values())
    src_ok = sum(v for (a, _), v in pairs.items() if a == "OK")
    ok = sum(v for (_, b), v in pairs.items() if b == "OK")
    broken = sum(v for (a, b), v in pairs.items() if a == "OK" and b != "OK")
    repaired = sum(v for (a, b), v in pairs.items() if a != "OK" and b == "OK")
    value_changes = sum(
        v
        for (a, b), v in pairs.items()
        if a in VALUE_PRESERVING and b not in VALUE_PRESERVING
    )
    result: dict[str, Any] = {
        "num_n": n,
        "num_acc": _ratio(ok, n),
        "num_acc_src": _ratio(src_ok, n),
        "num_src_ok": src_ok,
        "num_broken": broken,
        "num_broken_rate": _ratio(broken, src_ok),
        "num_repaired": repaired,
        "num_repaired_rate": _ratio(repaired, n - src_ok),
        "num_spurious": spurious,
        "num_spurious_src": spurious_src,
        "num_spurious_introduced": spurious_introduced,
        "num_value_change_introduced": value_changes + spurious_introduced,
    }
    for cls in NUMBER_CLASSES:
        if cls == "SPURIOUS":
            continue
        result[f"num_class_{cls}"] = sum(v for (_, b), v in pairs.items() if b == cls)
        result[f"num_class_{cls}_src"] = sum(v for (a, _), v in pairs.items() if a == cls)

    result["unit_n"] = sum(unit_pairs.values())
    for status in UNIT_STATUSES:
        result[f"unit_{status}"] = sum(v for (_, b), v in unit_pairs.items() if b == status)
        result[f"unit_{status}_src"] = sum(v for (a, _), v in unit_pairs.items() if a == status)
    result["unit_broken"] = sum(v for (a, b), v in unit_pairs.items() if a == "ok" and b != "ok")
    result["unit_repaired"] = sum(v for (a, b), v in unit_pairs.items() if a != "ok" and b == "ok")
    result.update(lines)
    return result


# 2.5b, 2.5c Thuật ngữ và viết tắt


def _strip_terms(terms: Sequence[Term]) -> list[Term]:
    stripped: dict[str, Term] = {}
    for t in terms:
        key = strip_vi_diacritics(t.term)
        stripped.setdefault(key, Term(key, t.lang, t.group))
    return list(stripped.values())


def term_scores(
    preds: Sequence[str],
    sources: Sequence[str],
    targets: Sequence[str],
    terms: Sequence[Term],
) -> dict[str, Any]:
    """Đo bảo toàn thuật ngữ theo số lần xuất hiện trong đích."""
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)
    plain_terms = _strip_terms(terms)
    totals: Counter[str] = Counter()
    for p, s, t in zip(norm_p, norm_s, norm_t):
        c_t = find_terms(t, terms)
        if c_t:
            c_s, c_h = find_terms(s, terms), find_terms(p, terms)
            for key, n_t in c_t.items():
                ok_s, ok_h = min(n_t, c_s[key]), min(n_t, c_h[key])
                totals.update(
                    n=n_t,
                    ok_h=ok_h,
                    ok_s=ok_s,
                    broken=max(0, ok_s - ok_h),
                    restored=max(0, ok_h - ok_s),
                )
        plain_t = find_terms(strip_vi_diacritics(t), plain_terms)
        if plain_t:
            plain_s = find_terms(strip_vi_diacritics(s), plain_terms)
            plain_h = find_terms(strip_vi_diacritics(p), plain_terms)
            for key, n_t in plain_t.items():
                totals.update(
                    plain_n=n_t,
                    plain_ok_h=min(n_t, plain_h[key]),
                    plain_ok_s=min(n_t, plain_s[key]),
                )
    return {
        "term_n": totals["n"],
        "term_recall": _ratio(totals["ok_h"], totals["n"]),
        "term_recall_src": _ratio(totals["ok_s"], totals["n"]),
        "term_src_ok": totals["ok_s"],
        "term_broken": totals["broken"],
        "term_broken_rate": _ratio(totals["broken"], totals["ok_s"]),
        "term_src_missing": totals["n"] - totals["ok_s"],
        "term_restored": totals["restored"],
        "term_restored_rate": _ratio(totals["restored"], totals["n"] - totals["ok_s"]),
        "term_recall_nodiac": _ratio(totals["plain_ok_h"], totals["plain_n"]),
        "term_recall_nodiac_src": _ratio(totals["plain_ok_s"], totals["plain_n"]),
    }


def abbreviation_scores(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str]
) -> dict[str, Any]:
    """Đo tỷ lệ viết tắt vốn đúng trong nguồn bị dự đoán làm hỏng."""
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)
    eligible = broken = 0
    for p, s, t in zip(norm_p, norm_s, norm_t):
        c_t = Counter(ABBREVIATION_RE.findall(t))
        if not c_t:
            continue
        c_s, c_h = Counter(ABBREVIATION_RE.findall(s)), Counter(ABBREVIATION_RE.findall(p))
        for key, n_t in c_t.items():
            n = min(n_t, c_s[key])
            eligible += n
            broken += max(0, n - c_h[key])
    return {
        "abbr_eligible": eligible,
        "abbr_broken": broken,
        "abbr_broken_rate": _ratio(broken, eligible),
    }


# 2.6 Dấu tiếng Việt với mẫu số cố định


def _tone_key(syllable: str) -> tuple[str, tuple[str, ...]]:
    decomposed = unicodedata.normalize("NFD", syllable.lower())
    toneless = "".join(ch for ch in decomposed if ch not in TONE_MARKS)
    tones = tuple(sorted(ch for ch in decomposed if ch in TONE_MARKS))
    return unicodedata.normalize("NFC", toneless), tones


def _align_syllables(ref: Sequence[str], out: Sequence[str]) -> list[int]:
    """Căn âm tiết bằng quy hoạch động có trọng số và trả về vị trí khớp trong đầu ra."""
    ref_low, out_low = [s.lower() for s in ref], [s.lower() for s in out]
    ref_base = [strip_vi_diacritics(s) for s in ref_low]
    out_base = [strip_vi_diacritics(s) for s in out_low]

    def cost(i: int, j: int) -> int:
        if ref_low[i] == out_low[j]:
            return 0
        return 1 if ref_base[i] == out_base[j] else 2

    n, m = len(ref), len(out)
    table = [list(range(0, 2 * m + 1, 2))]
    for i in range(1, n + 1):
        prev, row = table[-1], [2 * i] + [0] * m
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + cost(i - 1, j - 1), prev[j] + 2, row[j - 1] + 2)
        table.append(row)
    mapping = [-1] * n
    i, j = n, m
    while i > 0 and j > 0:
        if table[i][j] == table[i - 1][j - 1] + cost(i - 1, j - 1):
            mapping[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif table[i][j] == table[i - 1][j] + 2:
            i -= 1
        else:
            j -= 1
    return mapping


def syllable_statuses(target: str, other: str) -> list[str]:
    """Phân loại âm tiết đích theo chữ gốc, dấu và vị trí dấu thanh trong văn bản đối chiếu."""
    ref, out = vi_syllables(target), vi_syllables(other)
    statuses = []
    for syllable, j in zip(ref, _align_syllables(ref, out)):
        if j < 0:
            statuses.append("BASE")
            continue
        a, b = syllable.lower(), out[j].lower()
        if a == b:
            statuses.append("OK")
        elif strip_vi_diacritics(a) != strip_vi_diacritics(b):
            statuses.append("BASE")
        elif _tone_key(a) == _tone_key(b):
            statuses.append("TONEPOS")
        else:
            statuses.append("DIAC")
    return statuses


def diacritic_scores(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str]
) -> dict[str, Any]:
    """Tính chỉ số lỗi dấu và âm tiết với mẫu số cố định từ đích."""
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)
    pairs: Counter[tuple[str, str]] = Counter()
    for p, s, t in zip(norm_p, norm_s, norm_t):
        pairs.update(zip(syllable_statuses(t, s), syllable_statuses(t, p)))
    n = sum(pairs.values())
    src = Counter()
    out = Counter()
    for (a, b), v in pairs.items():
        src[a] += v
        out[b] += v
    restored = pairs[("DIAC", "OK")]
    harmed = src["OK"] - pairs[("OK", "OK")]
    harmed_diac = pairs[("OK", "DIAC")]
    return {
        "syl_n": n,
        "der_fixed": _ratio(out["DIAC"], n),
        "der_fixed_src": _ratio(src["DIAC"], n),
        "syl_er": _ratio(n - out["OK"], n),
        "syl_er_src": _ratio(n - src["OK"], n),
        "tonepos": out["TONEPOS"],
        "tonepos_src": src["TONEPOS"],
        "diac_src_errors": src["DIAC"],
        "diac_restored": restored,
        "diac_restoration_recall": _ratio(restored, src["DIAC"]),
        "diac_src_ok": src["OK"],
        "diac_harmed": harmed,
        "diac_harm_rate": _ratio(harmed, src["OK"]),
        "diac_harmed_diac_only": harmed_diac,
        "diac_harm_rate_diac_only": _ratio(harmed_diac, src["OK"]),
    }


# Tổng hợp


def compute_v2(
    preds: Sequence[str],
    sources: Sequence[str],
    targets: Sequence[str],
    lang: str,
    terms: Mapping[str, Sequence[Term]] | Sequence[Term] | None = None,
) -> dict[str, Any]:
    """Tính toàn bộ chỉ số cho một hệ thống trên một ô ngôn ngữ và mức nhiễu."""
    n = _same_length(preds, sources, targets)
    _thousands_separator(lang)
    if isinstance(terms, Mapping):
        terms = terms.get(lang, [])
    norm_p, norm_s, norm_t = _normalize_all(preds, sources, targets)

    outcomes = line_outcomes(norm_p, norm_s, norm_t)
    edits = edit_scores(norm_p, norm_s, norm_t)
    kanerva = kanerva_cer_reduction(norm_p, norm_s, norm_t)
    edge, edge_src = cer_edge(norm_p, norm_t), cer_edge(norm_s, norm_t)

    result: dict[str, Any] = {"n_lines": n}
    result.update((k, v) for k, v in outcomes.items() if not k.startswith("line_"))
    result.update(cer_edge=edge, cer_edge_src=edge_src, delta_cer_edge=edge - edge_src)
    result.update(
        kanerva_cer_red=kanerva["rate"],
        kanerva_n_defined=kanerva["n_defined"],
        kanerva_n_undefined=kanerva["n_undefined"],
    )
    result.update((k, v) for k, v in edits.items() if not k.startswith("line_"))
    line_fix = error_type_fix_rates(norm_p, norm_t, edits["line_error_types"])
    for label in ERROR_LABELS:
        introduced = sum(label in types for types in edits["line_introduced_types"])
        result[f"type_{label}_n_lines"] = line_fix[label]["n"]
        result[f"type_{label}_line_fix_rate"] = line_fix[label]["rate"]
        result[f"type_{label}_introduced_line_rate"] = _ratio(introduced, n)
    numbers = number_fidelity(norm_p, norm_s, norm_t, lang)
    result.update((k, v) for k, v in numbers.items() if not k.startswith("line_"))
    if terms is None:
        result.update(dict.fromkeys(term_scores([], [], [], []), math.nan))
    else:
        result.update(term_scores(norm_p, norm_s, norm_t, terms))
    result.update(abbreviation_scores(norm_p, norm_s, norm_t))
    if lang == "vi":
        result.update(diacritic_scores(norm_p, norm_s, norm_t))
    else:
        result.update(dict.fromkeys(diacritic_scores([], [], []), math.nan))
    for part in (outcomes, edits, numbers):
        result.update((k, v) for k, v in part.items() if k.startswith("line_"))
    return result
