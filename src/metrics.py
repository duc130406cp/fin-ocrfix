"""R5 · Bộ metric chấm hậu xử lý OCR theo Plan4project Phần C5.

Mọi hàm trả về TỶ LỆ trong [0, 1] (riêng cer_improvement có thể âm); việc đổi sang % là của
src/evaluate.py. Trước khi chấm, mọi chuỗi được chuẩn hoá bằng normalize_text (Unicode NFC,
gộp khoảng trắng thừa). Các danh sách song song (preds, sources, targets, ...) phải cùng độ dài,
ngược lại hàm raise ValueError.

Chỉ dùng thư viện chuẩn + jiwer (jiwer được import bên trong hàm tính CER/WER).

Ánh xạ sang các dòng metric của C5:
    CER, WER                    -> corpus_cer, corpus_wer, line_cer
    Mức cải thiện               -> cer_improvement
    Tỷ lệ dòng bị làm tệ hơn    -> worse_rate
    Tỷ lệ làm hỏng dòng đúng    -> clean_corrupted_rate
    Bảo toàn số liệu            -> extract_numbers, number_preservation
    Bảo toàn thuật ngữ          -> Term, load_terms, find_terms, term_preservation
    Tỷ lệ lỗi dấu (chỉ VI)      -> strip_vi_diacritics, vi_syllables, diacritic_error_rate
    Theo loại lỗi               -> ERROR_LABELS, error_type_fix_rates
    Ghép prediction với gold    -> align_predictions
"""

from __future__ import annotations

import csv
import difflib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ==============================================================================
# Hằng số
# ==============================================================================

# Chuỗi số theo C5: chữ số, có thể có dấu chấm/phẩy phân cách và dấu % ở cuối.
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*%?")

# 5 nhãn loại lỗi OCR (B4).
ERROR_LABELS: tuple[str, ...] = ("DAU", "KT", "SO", "TACH", "MAT")

# Các nhóm thuật ngữ hợp lệ trong data/terms.csv (B3).
TERM_GROUPS: tuple[str, ...] = ("chỉ tiêu", "viết tắt", "đơn vị")
ABBREVIATION_GROUP = "viết tắt"

# Các dấu nháy đơn được coi là cùng một ký tự khi khớp thuật ngữ; đều quy về APOSTROPHE.
APOSTROPHE = "'"
APOSTROPHE_VARIANTS: tuple[str, ...] = ("’", "‘", "'")  # ’ ‘ '

# Dấu câu bị bỏ ở hai đầu token khi tách âm tiết tiếng Việt.
VI_TOKEN_STRIP_CHARS = ".,;:!?()[]{}\"'“”‘’/-–—…"

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_CHAR_RE = re.compile(r"\w")
_APOSTROPHE_TABLE = str.maketrans({ch: APOSTROPHE for ch in APOSTROPHE_VARIANTS})


def _check_same_length(**seqs: Sequence[Any]) -> int:
    """Kiểm tra các danh sách song song cùng độ dài; trả về độ dài chung."""
    lengths = {name: len(seq) for name, seq in seqs.items()}
    if len(set(lengths.values())) > 1:
        detail = ", ".join(f"{name}={n}" for name, n in lengths.items())
        raise ValueError(f"Các danh sách phải cùng độ dài: {detail}")
    return next(iter(lengths.values()), 0)


def _normalized_pairs(
    preds: Sequence[str], targets: Sequence[str]
) -> tuple[list[str], list[str]]:
    """normalize_text hai danh sách; ValueError nếu lệch độ dài hoặc có target rỗng."""
    _check_same_length(preds=preds, targets=targets)
    norm_preds = [normalize_text(p) for p in preds]
    norm_targets = [normalize_text(t) for t in targets]
    empty = [i for i, t in enumerate(norm_targets) if not t]
    if empty:
        raise ValueError(f"Target rỗng sau chuẩn hoá tại vị trí: {empty}")
    return norm_preds, norm_targets


# ==============================================================================
# Chuẩn hoá
# ==============================================================================


def normalize_text(text: str) -> str:
    """Chuẩn hoá trước khi chấm (C5).

    Unicode NFC, gộp mọi chuỗi khoảng trắng (space, tab, xuống dòng, ...) thành một dấu cách,
    bỏ khoảng trắng ở hai đầu. Không hạ chữ thường, không bỏ dấu câu.

    Ví dụ: "Gia\\u0301  bán \\n" -> "Giá bán".
    """
    return _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()


# ==============================================================================
# CER / WER
# ==============================================================================


def corpus_cer(preds: Sequence[str], targets: Sequence[str]) -> float:
    """CER mức corpus bằng jiwer trên văn bản đã normalize_text.

    Tổng số phép sửa ký tự trên toàn tập chia tổng số ký tự của targets (không phải trung bình
    CER từng dòng). Ví dụ preds=["ax", "cdef"], targets=["ab", "cdef"] -> 1/6.
    ValueError nếu độ dài lệch nhau hoặc có target rỗng sau chuẩn hoá.
    """
    import jiwer

    norm_preds, norm_targets = _normalized_pairs(preds, targets)
    return float(jiwer.cer(reference=norm_targets, hypothesis=norm_preds))


def corpus_wer(preds: Sequence[str], targets: Sequence[str]) -> float:
    """WER mức corpus bằng jiwer trên văn bản đã normalize_text.

    Từ được tách theo khoảng trắng; với tiếng Việt mỗi "từ" là một âm tiết.
    ValueError nếu độ dài lệch nhau hoặc có target rỗng sau chuẩn hoá.
    """
    import jiwer

    norm_preds, norm_targets = _normalized_pairs(preds, targets)
    return float(jiwer.wer(reference=norm_targets, hypothesis=norm_preds))


def line_cer(pred: str, target: str) -> float:
    """CER của một dòng (jiwer) trên văn bản đã normalize_text.

    ValueError nếu target rỗng sau chuẩn hoá.
    """
    return corpus_cer([pred], [target])


def cer_improvement(cer_source: float, cer_pred: float) -> float:
    """Mức cải thiện tương đối (C5): (cer_source - cer_pred) / cer_source.

    Âm nếu mô hình làm tệ hơn bản OCR gốc. Trả về NaN nếu cer_source == 0.
    """
    if cer_source == 0:
        return math.nan
    return (cer_source - cer_pred) / cer_source


# ==============================================================================
# Sửa quá tay & làm hỏng dòng đúng
# ==============================================================================


def worse_rate(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str]
) -> float:
    """Tỷ lệ dòng bị làm tệ hơn (C5), chỉ số "sửa quá tay" chính.

    Số dòng có line_cer(pred, target) > line_cer(source, target) (lớn hơn NGHIÊM NGẶT; CER bằng
    nhau không tính) chia tổng số dòng. NaN nếu không có dòng nào.
    """
    n = _check_same_length(preds=preds, sources=sources, targets=targets)
    if n == 0:
        return math.nan
    n_worse = sum(
        line_cer(p, t) > line_cer(s, t) for p, s, t in zip(preds, sources, targets)
    )
    return n_worse / n


def clean_corrupted_rate(
    preds: Sequence[str], sources: Sequence[str], targets: Sequence[str]
) -> float:
    """Tỷ lệ làm hỏng dòng đúng (C5).

    Dòng sạch: normalize_text(source) == normalize_text(target). Trong các dòng sạch, tỷ lệ dòng
    có normalize_text(pred) != normalize_text(target). NaN nếu không có dòng sạch.
    """
    _check_same_length(preds=preds, sources=sources, targets=targets)
    n_clean = n_corrupted = 0
    for p, s, t in zip(preds, sources, targets):
        norm_t = normalize_text(t)
        if normalize_text(s) != norm_t:
            continue
        n_clean += 1
        n_corrupted += normalize_text(p) != norm_t
    return n_corrupted / n_clean if n_clean else math.nan


# ==============================================================================
# Bảo toàn số liệu
# ==============================================================================


def extract_numbers(text: str) -> list[str]:
    """Mọi chuỗi số khớp NUMBER_RE trong normalize_text(text), theo thứ tự xuất hiện.

    Ví dụ: "Doanh thu 1.250.000 triệu, tăng 15% so với 2024." -> ["1.250.000", "15%", "2024"];
    "1.25O.000" -> ["1.25", "000"].
    """
    return NUMBER_RE.findall(normalize_text(text))


def number_diagnostics(source: str, prediction: str, target: str | None = None) -> dict[str, Any]:
    source_numbers = extract_numbers(source)
    pred_numbers = extract_numbers(prediction)
    result: dict[str, Any] = {
        "numbers_changed": pred_numbers != source_numbers,
        "number_set_match": None,
        "number_sequence_match": None,
        "numbers_restored": None,
        "numbers_remaining_wrong": None,
        "broken_valid_numbers": None,
        "new_number_values": None,
    }
    if target is not None:
        target_numbers = extract_numbers(target)
        source_set, pred_set, target_set = map(set, (source_numbers, pred_numbers, target_numbers))
        result.update(
            number_set_match=pred_set == target_set,
            number_sequence_match=pred_numbers == target_numbers,
            numbers_restored=source_set != target_set and pred_set == target_set,
            numbers_remaining_wrong=pred_set != target_set,
            broken_valid_numbers=not ((source_set & target_set) <= pred_set),
            new_number_values=bool(pred_set - source_set - target_set),
        )
    return result


def number_preservation(
    preds: Sequence[str],
    sources: Sequence[str],
    targets: Sequence[str],
    has_number: Sequence[bool],
) -> dict[str, Any]:
    """Bảo toàn số liệu (C5).

    Chỉ xét dòng có has_number=True VÀ target có ít nhất một số. Trên các dòng đó:
      - dòng được bảo toàn khi set(extract_numbers(pred)) == set(extract_numbers(target));
      - broken_valid_numbers: số dòng mà (set(số source) ∩ set(số target)) KHÔNG nằm trọn trong
        set(số pred), tức mô hình đã đổi một số vốn đã đúng trong source.

    Giới hạn đã biết: so theo tập nên bỏ qua số lần lặp và thứ tự số.

    Trả về {"rate": float, "n_lines": int, "broken_valid_numbers": int};
    rate = số dòng bảo toàn / n_lines, NaN nếu n_lines = 0.
    """
    _check_same_length(preds=preds, sources=sources, targets=targets, has_number=has_number)
    n_lines = n_preserved = n_broken = 0
    for p, s, t, flag in zip(preds, sources, targets, has_number):
        if not flag:
            continue
        target_nums = set(extract_numbers(t))
        if not target_nums:
            continue
        pred_nums = set(extract_numbers(p))
        source_nums = set(extract_numbers(s))
        n_lines += 1
        n_preserved += pred_nums == target_nums
        n_broken += not ((source_nums & target_nums) <= pred_nums)
    return {
        "rate": n_preserved / n_lines if n_lines else math.nan,
        "n_lines": n_lines,
        "broken_valid_numbers": n_broken,
    }


# ==============================================================================
# Bảo toàn thuật ngữ
# ==============================================================================


@dataclass(frozen=True)
class Term:
    """Một dòng của data/terms.csv."""

    term: str
    lang: str
    group: str


def load_terms(path: str | Path) -> dict[str, list[Term]]:
    """Đọc data/terms.csv (UTF-8, cột term,lang,group) thành {lang: [Term, ...]}.

    term được normalize_text; giữ thứ tự dòng trong file.
    """
    by_lang: dict[str, list[Term]] = {}
    # utf-8-sig: đọc được cả UTF-8 thường lẫn UTF-8 có BOM (do Excel lưu).
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            t = Term(normalize_text(row["term"]), row["lang"], row["group"])
            by_lang.setdefault(t.lang, []).append(t)
    return by_lang


def _casefold_with_map(text: str) -> tuple[str, list[int]]:
    """casefold từng ký tự của text; trả về (chuỗi đã casefold, owner).

    owner[k] = chỉ số ký tự trong text sinh ra ký tự thứ k của chuỗi casefold (casefold có thể
    đổi độ dài, vd "ß" -> "ss"), kèm phần tử canh owner[len] = len(text).
    """
    folded: list[str] = []
    owner: list[int] = []
    for i, ch in enumerate(text):
        cf = ch.casefold()
        folded.append(cf)
        owner.extend([i] * len(cf))
    owner.append(len(text))
    return "".join(folded), owner


def find_terms(text: str, terms: Sequence[Term]) -> Counter[str]:
    """Đếm số lần xuất hiện của từng thuật ngữ trong text. Khoá của Counter là Term.term.

    Quy tắc khớp:
      - trên normalize_text(text); các dấu nháy ’ ‘ ' coi là cùng một ký tự (cả text lẫn term);
      - thuật ngữ nhóm "viết tắt" hoặc viết toàn chữ HOA (term == term.upper()): phân biệt hoa
        thường; các thuật ngữ khác: không phân biệt (so sánh sau casefold);
      - khớp trọn từ: ký tự liền trước và liền sau đoạn khớp không được là \\w (Unicode);
      - ưu tiên cụm dài nhất, không chồng lấn: xét thuật ngữ theo độ dài giảm dần, đoạn văn bản
        đã được một thuật ngữ khớp thì không được khớp lại bởi thuật ngữ ngắn hơn.

    Ví dụ: "Lợi nhuận sau thuế đạt 10 tỷ VND" -> {"lợi nhuận sau thuế": 1, "VND": 1}
    (không đếm "lợi nhuận" vì nằm trong cụm dài hơn). Thuật ngữ không xuất hiện không có khoá.
    """
    # Thay dấu nháy là phép thay 1 ký tự -> 1 ký tự nên không làm lệch vị trí.
    text_u = normalize_text(text).translate(_APOSTROPHE_TABLE)
    # Mọi vị trí đều tính trên text_u; chuỗi casefold chỉ dùng để dò, khớp được ánh xạ ngược về
    # text_u qua owner trước khi kiểm tra biên từ và chồng lấn.
    folded, owner = _casefold_with_map(text_u)

    prepared: list[tuple[int, str, str, bool]] = []
    for t in terms:
        needle = normalize_text(t.term).translate(_APOSTROPHE_TABLE)
        if not needle:
            continue
        case_sensitive = t.group == ABBREVIATION_GROUP or needle == needle.upper()
        prepared.append(
            (len(needle), t.term, needle if case_sensitive else needle.casefold(), case_sensitive)
        )
    prepared.sort(key=lambda item: -item[0])  # sort ổn định: cùng độ dài giữ thứ tự đầu vào

    claimed = [False] * len(text_u)
    counts: Counter[str] = Counter()
    for _, key, needle, case_sensitive in prepared:
        haystack = text_u if case_sensitive else folded
        pos = haystack.find(needle)
        while pos != -1:
            end = pos + len(needle)
            if case_sensitive:
                aligned, start_o, end_o = True, pos, end
            else:
                # Đoạn khớp phải bắt đầu/kết thúc đúng ranh giới ký tự gốc (vd không khớp nửa
                # "ss" sinh ra từ "ß").
                aligned = (pos == 0 or owner[pos - 1] != owner[pos]) and owner[end] != owner[
                    end - 1
                ]
                start_o, end_o = owner[pos], owner[end - 1] + 1
            if (
                aligned
                and not (start_o > 0 and _WORD_CHAR_RE.fullmatch(text_u[start_o - 1]))
                and not (end_o < len(text_u) and _WORD_CHAR_RE.fullmatch(text_u[end_o]))
                and not any(claimed[start_o:end_o])
            ):
                claimed[start_o:end_o] = [True] * (end_o - start_o)
                counts[key] += 1
                pos = haystack.find(needle, end)
            else:
                pos = haystack.find(needle, pos + 1)
    return counts


def term_preservation(
    preds: Sequence[str], targets: Sequence[str], terms: Sequence[Term]
) -> dict[str, Any]:
    """Bảo toàn thuật ngữ (C5): tỷ lệ lần xuất hiện trong target cũng có mặt trong prediction.

    Với mỗi dòng và mỗi thuật ngữ (đếm bằng find_terms):
      preserved     += min(đếm trong target, đếm trong pred)
      n_occurrences += đếm trong target
    gộp chung toàn tập. terms là danh sách thuật ngữ của đúng ngôn ngữ đang chấm.

    Trả về {"rate": float, "n_occurrences": int}; rate = preserved / n_occurrences,
    NaN nếu n_occurrences = 0.
    """
    _check_same_length(preds=preds, targets=targets)
    preserved = n_occurrences = 0
    for p, t in zip(preds, targets):
        target_counts = find_terms(t, terms)
        if not target_counts:
            continue
        pred_counts = find_terms(p, terms)
        for key, n_target in target_counts.items():
            preserved += min(n_target, pred_counts[key])
            n_occurrences += n_target
    return {
        "rate": preserved / n_occurrences if n_occurrences else math.nan,
        "n_occurrences": n_occurrences,
    }


# ==============================================================================
# Lỗi dấu tiếng Việt
# ==============================================================================


def strip_vi_diacritics(text: str) -> str:
    """Bỏ dấu thanh và dấu phụ: đ->d, Đ->D, rồi NFD và bỏ ký tự loại Mn, cuối cùng NFC.

    Giữ nguyên hoa thường. Ví dụ "Đồng thuần" -> "Dong thuan".
    """
    decomposed = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def vi_syllables(text: str) -> list[str]:
    """Tách âm tiết: normalize_text, tách theo khoảng trắng, bỏ dấu câu ở hai đầu mỗi token
    (VI_TOKEN_STRIP_CHARS), chỉ giữ token còn lại có ít nhất một chữ cái.

    Ví dụ "Doanh thu (thuần), 2024" -> ["Doanh", "thu", "thuần"].
    """
    syllables = []
    for token in normalize_text(text).split(" "):
        token = token.strip(VI_TOKEN_STRIP_CHARS)
        if any(ch.isalpha() for ch in token):
            syllables.append(token)
    return syllables


def diacritic_error_rate(preds: Sequence[str], targets: Sequence[str]) -> dict[str, Any]:
    """Tỷ lệ lỗi dấu (C5, chỉ dùng cho tiếng Việt).

    Mỗi dòng: tách âm tiết target và pred bằng vi_syllables; chữ gốc = strip_vi_diacritics(...)
    .lower(); căn hai dãy chữ gốc bằng difflib.SequenceMatcher (autojunk=False). Chỉ các cặp âm
    tiết thuộc khối "equal" được đếm vào n_pairs; cặp lỗi khi hai âm tiết khác nhau sau .lower()
    (khác dấu; khác hoa thường không tính). Gộp chung toàn tập.

    Trả về {"rate": float, "n_pairs": int}; rate = số cặp lỗi / n_pairs, NaN nếu n_pairs = 0.
    """
    _check_same_length(preds=preds, targets=targets)
    n_pairs = n_errors = 0
    for p, t in zip(preds, targets):
        syl_t, syl_p = vi_syllables(t), vi_syllables(p)
        base_t = [strip_vi_diacritics(s).lower() for s in syl_t]
        base_p = [strip_vi_diacritics(s).lower() for s in syl_p]
        matcher = difflib.SequenceMatcher(None, base_t, base_p, autojunk=False)
        for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
            if tag != "equal":
                continue
            for k in range(i2 - i1):
                n_pairs += 1
                n_errors += syl_t[i1 + k].lower() != syl_p[j1 + k].lower()
    return {"rate": n_errors / n_pairs if n_pairs else math.nan, "n_pairs": n_pairs}


# ==============================================================================
# Theo loại lỗi
# ==============================================================================


def error_type_fix_rates(
    preds: Sequence[str],
    targets: Sequence[str],
    error_types: Sequence[Sequence[str] | str | None],
) -> dict[str, dict[str, Any]]:
    """Tỷ lệ dòng được sửa đúng hoàn toàn theo từng nhãn lỗi (C5, trên 100 dòng có error_types).

    error_types của mỗi dòng là list nhãn, chuỗi "DAU, SO" (tách theo dấu phẩy), hoặc None/rỗng;
    mỗi nhãn được strip + upper, nhãn ngoài ERROR_LABELS bị bỏ qua. Dòng được sửa khi
    normalize_text(pred) == normalize_text(target).

    Trả về {label: {"rate": float, "n": int}} cho đủ mọi label trong ERROR_LABELS;
    n = số dòng mang nhãn, rate = số dòng mang nhãn được sửa / n, NaN nếu n = 0.
    """
    _check_same_length(preds=preds, targets=targets, error_types=error_types)
    n_by_label = dict.fromkeys(ERROR_LABELS, 0)
    fixed_by_label = dict.fromkeys(ERROR_LABELS, 0)
    for p, t, raw in zip(preds, targets, error_types):
        if raw is None:
            raw_labels: Sequence[str] = []
        elif isinstance(raw, str):
            raw_labels = raw.split(",")
        else:
            raw_labels = raw
        # set: một nhãn ghi lặp trên cùng dòng vẫn chỉ tính dòng đó một lần.
        labels = {lab.strip().upper() for lab in raw_labels} & set(ERROR_LABELS)
        if not labels:
            continue
        fixed = normalize_text(p) == normalize_text(t)
        for label in labels:
            n_by_label[label] += 1
            fixed_by_label[label] += fixed
    result: dict[str, dict[str, Any]] = {}
    for label in ERROR_LABELS:
        n = n_by_label[label]
        result[label] = {"rate": fixed_by_label[label] / n if n else math.nan, "n": n}
    return result


# ==============================================================================
# Ghép prediction với gold
# ==============================================================================


def align_predictions(
    gold_rows: Sequence[Mapping[str, Any]], pred_rows: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Trả về list prediction theo đúng thứ tự gold_rows, ghép theo khoá "id".

    pred_rows là các dòng của results/predictions/*.jsonl (có "id" và "prediction").
    Raise ValueError, thông báo nêu rõ các id liên quan, nếu:
      - có id của gold không có trong pred_rows (thiếu dòng);
      - một id xuất hiện nhiều lần trong pred_rows (trùng);
      - pred_rows có id không thuộc gold_rows (id lạ).
    KHÔNG thay dòng thiếu bằng source.
    """
    gold_ids = [row["id"] for row in gold_rows]
    gold_set = set(gold_ids)
    id_counts = Counter(row["id"] for row in pred_rows)

    problems = []
    missing = [i for i in gold_ids if i not in id_counts]
    if missing:
        problems.append(f"thiếu {len(missing)} id: {missing}")
    duplicated = [i for i, c in id_counts.items() if c > 1]
    if duplicated:
        problems.append(f"trùng {len(duplicated)} id: {duplicated}")
    unknown = [i for i in id_counts if i not in gold_set]
    if unknown:
        problems.append(f"{len(unknown)} id lạ (không thuộc gold): {unknown}")
    if problems:
        raise ValueError("Prediction không khớp gold — " + "; ".join(problems))

    pred_by_id = {row["id"]: row["prediction"] for row in pred_rows}
    return [pred_by_id[i] for i in gold_ids]
