#!/usr/bin/env python3
"""v2 · Dựng tập kiểm tra ngữ pháp FinGram từ pool câu đã khóa (kế hoạch v2 mục 5.6).

Tầng và chỉ tiêu mỗi ngôn ngữ (test): llm 40, natural 30, rule 30, correct 100 (ít nhất 30 câu "lạ
nhưng đúng": tiêu đề, liệt kê, trích dẫn văn bản pháp luật, câu nhiều số). Mỗi tầng lỗi được lấy dư
40% để bù mục bị loại khi kiểm định; tầng câu đúng lấy dư 20%. Dev (lượt chạy riêng, seed riêng):
llm 12, natural 6, rule 12, correct 50 (ít nhất 10 câu lạ), cùng tỷ lệ lấy dư.

Lấy mẫu có seed và rời nhau: thứ hạng của câu trong một tầng là sha256("<seed>:<tập>:<ngôn ngữ>:
<tầng>:<id>"); tầng rule lấy trước từ câu văn xuôi có ít nhất một luật áp được, rồi llm từ câu văn
xuôi còn lại, rồi correct (câu lạ trước, sau đó câu bất kỳ), mọi câu còn lại thành danh sách quét
lỗi tự nhiên theo thứ hạng.

Chèn lỗi bằng luật: đúng một lỗi mỗi câu theo phân loại kiểu VGEC (cấu trúc câu, trật tự từ, cấu
trúc ngữ đoạn, hư từ, cặp quan hệ từ, dấu câu, hòa hợp, mạo từ, số ít/nhiều, thì và dạng động từ,
giới từ, chính tả) cùng các mẫu đặc thù văn bản tài chính VI ("Qua kết quả ... cho thấy", "Tuy ...
nên", "đã kiểm toán bởi", "của ... của", "các những"). Không chạm vào số, đơn vị, tên riêng, viết
tắt hay thuật ngữ của data/terms.csv. Các luật được lấy xoay vòng theo thứ tự có seed, mỗi lượt
một câu văn xuôi chưa dùng có thứ hạng cao nhất mà luật áp được; vị trí ký tự của chỉnh sửa được
ghi trên cả câu lỗi và câu đích.

Lệnh con:
- sample: ghi danh sách công việc (mỗi câu của pool với tầng, thứ hạng, loại lỗi được giao cho tầng
  llm) vào FIN_OCRFIX_DATA/v2/labels/fingram_worklist_{tập}.jsonl.
- candidates: ghi mục ứng viên của tầng rule và correct, cộng mục llm, natural, llm_fill viết tay
  (--manual), sau khi kiểm tra số và thuật ngữ không đổi, vào fingram_candidates_{tập}.jsonl.
- validate: gộp kết luận của hai mô hình kiểm định (A, B) với lượt phân xử thứ ba. Mục được nhận
  khi cả hai chấp nhận và loại mỗi mô hình tự gán khớp loại dự kiến (theo TYPE_MATCH; câu đúng phải
  là "none"); cả hai loại thì bị loại; còn lại theo phân xử, mục không được phân xử bị loại. Ghi
  quyết định vào fingram_validated_{tập}.jsonl và báo cáo (Cohen κ trên chấp nhận và trên loại
  trước phân xử, số loại theo lý do) vào fingram_validation_{tập}.json.
- assemble: nhận quyết định kiểm định, giữ chỉ tiêu từng tầng theo thứ hạng, ghi
  data/v2/fingram_{tập}_{ngôn ngữ}.jsonl, .m2, data/v2/fingram_{tập}_meta.json và bảng kiểm tra
  mẫu có seed 10% data/v2/spotcheck/fingram_{tập}.csv.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fingram_pool import LEGAL, LIST_MARKER, TERMINAL, file_sha256, nfc, write_json, write_jsonl
from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
LABELS = DATA_ROOT / "v2" / "labels"
TERMS_CSV = ROOT / "data" / "terms.csv"

LANGS = ("vi", "en")
STRATA = ("llm", "natural", "rule", "correct")
QUOTAS = {
    "test": {"llm": 40, "natural": 30, "rule": 30, "correct": 100},
    "dev": {"llm": 12, "natural": 6, "rule": 12, "correct": 50},
}
MIN_STRANGE = {"test": 30, "dev": 10}
ERROR_OVERSAMPLE = 1.4
CORRECT_OVERSAMPLE = 1.2
SEEDS = {"test": 20261214, "dev": 20261215}

TYPES = (
    "sentence_structure", "word_order", "phrase_structure", "function_word", "conjunction_pair",
    "punctuation", "agreement", "article", "noun_number", "verb_tense", "preposition", "spelling",
)
LLM_TYPES = {
    "vi": ("sentence_structure", "word_order", "phrase_structure", "function_word",
           "conjunction_pair", "punctuation", "preposition", "spelling"),
    "en": ("sentence_structure", "word_order", "agreement", "article", "noun_number",
           "verb_tense", "preposition", "function_word", "punctuation"),
}
ORIGINS = {"llm": ("llm",), "natural": ("natural", "llm_fill"), "rule": ("rule",),
           "correct": ("correct",)}
VALIDATOR_TYPES = ("structure", "phrase", "function_word", "punctuation", "agreement", "article",
                   "number_form", "tense_aspect", "preposition", "word_order", "missing_constituent",
                   "run_on", "spelling", "none")
TYPE_MATCH = {
    "sentence_structure": ("structure", "missing_constituent", "run_on"),
    "word_order": ("word_order",),
    "phrase_structure": ("phrase",),
    "function_word": ("function_word",),
    "conjunction_pair": ("function_word", "structure"),
    "punctuation": ("punctuation", "run_on"),
    "agreement": ("agreement",),
    "article": ("article",),
    "noun_number": ("number_form",),
    "verb_tense": ("tense_aspect",),
    "preposition": ("preposition",),
    "spelling": ("spelling",),
}
REJECT_REASONS = ("both_rejected", "not_arbitrated", "not_an_error", "other_error", "fragment",
                  "artifact", "type_mismatch", "correct_has_error", "uncertain")
SPOTCHECK_SHARE = 0.1
SPOTCHECK_FIELDS = ("id", "lang", "source", "reference", "types", "origin", "checker_ok",
                    "checker_note")

UNITS = frozenset({
    "vnd", "vnđ", "đ", "đồng", "usd", "eur", "nghìn", "ngàn", "triệu", "trđ", "tỷ", "tỉ",
    "thousand", "thousands", "million", "millions", "billion", "billions", "bn", "percent",
    "percentage", "bps", "kg", "km", "m2", "m²", "m3", "kw", "kwh", "mw", "mwh", "tấn", "ton",
    "tons", "tonnes", "lít", "shares", "share", "cổ phiếu", "phần trăm", "per cent", "basis points",
})
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|\w+(?:[-'’]\w+)*|\S")
WORD = re.compile(r"\w+(?:[-'’]\w+)*")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
NUMBER_WORD = re.compile(r"\S*\d\S*")
LEGAL_EXTRA = re.compile(r"\b(điều|khoản|article|clause)\s+\d+", re.I)
PROSE_MIN_WORDS = 8
PROSE_MAX_DIGIT_SHARE = 0.2
NUMBER_HEAVY = 3


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    replacement: str
    type: str
    rule: str


def rank_key(seed: int, split: str, lang: str, stratum: str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{split}:{lang}:{stratum}:{item_id}".encode("utf-8")).hexdigest()


def ranked(rows: Iterable[dict], seed: int, split: str, lang: str, stratum: str) -> list[dict]:
    return sorted(rows, key=lambda row: rank_key(seed, split, lang, stratum, row["id"]))


def tokenize(text: str) -> list[str]:
    """Token cho M2: số giữ nguyên khối, từ hoặc âm tiết, mỗi dấu câu một token."""
    return TOKEN.findall(nfc(text))


def number_words(text: str) -> list[str]:
    return sorted(NUMBER.findall(text))


def signed_numbers(text: str) -> list[str]:
    """Số theo thứ tự xuất hiện, kèm dấu: '-' khi có dấu trừ đứng trước (dính hoặc cách bởi dấu
    cách, không dính sau chữ/số) hoặc khi số nằm trong cặp ngoặc."""
    text = nfc(text)
    found = []
    for match in NUMBER.finditer(text):
        head = text[: match.start()]
        stripped = head.rstrip(" ")
        minus = stripped[-1:] in ("-", "−")
        if minus:
            before = stripped[:-1]
            attached = len(stripped) == len(head)
            if before and (before[-1].isalnum() or before[-1] in "%)]"):
                minus = False
            elif not attached and before.rstrip()[-1:].isdigit():
                minus = False
        paired = stripped.endswith("(") and text[match.end():].lstrip(" ").startswith(")")
        found.append(("-" if minus or paired else "") + match.group(0))
    return found


def reference_problems(source: str, references: Sequence[str]) -> list[str]:
    """Lỗi của đáp án cuối so với câu nguồn: số (theo thứ tự, kèm dấu) phải giữ nguyên."""
    expected = signed_numbers(source)
    return ["numbers"] if any(signed_numbers(ref) != expected for ref in references) else []


def load_terms(lang: str, path: Path = TERMS_CSV) -> list[str]:
    if not Path(path).exists():
        return []
    with Path(path).open(encoding="utf-8", newline="") as stream:
        terms = [nfc(row["term"]) for row in csv.DictReader(stream) if row["lang"] == lang]
    return sorted(set(terms), key=len, reverse=True)


def _find_phrases(text: str, phrases: Iterable[str]) -> list[tuple[int, int]]:
    spans = []
    for phrase in phrases:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.I)
        spans.extend(match.span() for match in pattern.finditer(text))
    return spans


def protected_spans(text: str, lang: str, terms: Sequence[str] | None = None) -> list[tuple[int, int]]:
    """Vùng không được chèn lỗi: số, đơn vị, tên riêng, viết tắt, thuật ngữ."""
    spans = [match.span() for match in NUMBER_WORD.finditer(text)]
    spans += _find_phrases(text, UNITS)
    spans += _find_phrases(text, load_terms(lang) if terms is None else terms)
    for index, match in enumerate(WORD.finditer(text)):
        word = match.group()
        upper = sum(char.isupper() for char in word)
        if upper >= 2 or (upper and index > 0 and word[0].isupper()):
            spans.append(match.span())
    return sorted(spans)


def overlaps(start: int, end: int, spans: Iterable[tuple[int, int]]) -> bool:
    for left, right in spans:
        if start == end and left < start < right:
            return True
        if start < end and start < right and left < end:
            return True
    return False


def apply_edit(text: str, edit: Edit) -> str:
    return text[:edit.start] + edit.replacement + text[edit.end:]


def _sub(match: re.Match, group: int, replacement: str, type_: str, rule: str) -> Edit:
    return Edit(match.start(group), match.end(group), replacement, type_, rule)


def _cap(word: str, like: str) -> str:
    return word[:1].upper() + word[1:] if like[:1].isupper() else word


VI_COMMA_MARKERS = ("Tuy nhiên", "Bên cạnh đó", "Ngoài ra", "Do đó", "Vì vậy", "Đồng thời",
                    "Theo đó", "Như vậy", "Cụ thể", "Mặt khác", "Trong đó", "Vì thế")
VI_ORDER_PAIRS = ("cũng đã", "đều đã", "vẫn đang", "cũng sẽ", "đều được", "cũng được", "vẫn luôn",
                  "đã từng")
VI_POSITIVE = ("hoàn thành", "phê duyệt", "công nhận", "vinh danh", "trao tặng", "đánh giá cao",
               "cải thiện", "nâng cao", "thông qua", "tin tưởng", "bầu", "khen thưởng", "tôn vinh")
VI_PREPOSITIONS = (("tập trung vào", "tập trung về"), ("phụ thuộc vào", "phụ thuộc với"),
                   ("đóng góp vào", "đóng góp với"), ("căn cứ vào", "căn cứ với"),
                   ("góp phần vào", "góp phần với"), ("dựa trên", "dựa với"),
                   ("chú trọng vào", "chú trọng về"), ("hướng tới", "hướng về phía"),
                   ("đầu tư vào", "đầu tư với"), ("ảnh hưởng đến", "ảnh hưởng về"),
                   ("tác động đến", "tác động về"), ("phù hợp với", "phù hợp về"))
VI_SPELLING = (("nỗ lực", "nổ lực"), ("sẵn sàng", "sẳn sàng"), ("chặt chẽ", "chặt chẻ"),
               ("vững chắc", "vửng chắc"), ("mạnh mẽ", "mạnh mẻ"), ("triển khai", "chiển khai"),
               ("xuất sắc", "suất sắc"), ("rõ ràng", "rỏ ràng"), ("lĩnh vực", "lỉnh vực"),
               ("kỹ lưỡng", "kỷ lưỡng"), ("sẽ", "sẻ"), ("những", "nhửng"), ("mỗi", "mổi"),
               ("giữ vững", "giử vững"), ("trách nhiệm", "chách nhiệm"), ("nâng cao", "lâng cao"),
               ("sản xuất", "sản suất"), ("cũng", "củng"))


def vi_rules(text: str) -> list[Edit]:
    edits: list[Edit] = []
    if (re.search(r"^\S+\s+\S+.*\bcho thấy\b", text) and not re.match(r"(Qua|Thông qua)\b", text)
            and re.match(r"(Kết quả|Số liệu|Báo cáo|Việc|Tình hình|Các|Những|Điều)\b", text)):
        edits.append(Edit(0, 1, "Qua " + text[0].lower(), "sentence_structure", "vi_qua_cho_thay"))
    match = re.match(r"(Tuy|Mặc dù|Dù|Tuy rằng)\b.*?,\s*(nhưng)\b", text)
    if match:
        edits.append(_sub(match, 2, "nên", "conjunction_pair", "vi_tuy_nen"))
    match = re.match(r"(Vì|Nhờ|Do)\s(?!đó|vậy)\S.*?,\s*(nên)\b", text)
    if match:
        edits.append(_sub(match, 2, "nhưng", "conjunction_pair", "vi_vi_nhung"))
    match = re.search(r"\b(được)\s+(\w+\s+){1,3}?bởi\b", text)
    if match:
        edits.append(_sub(match, 1, "đã", "function_word", "vi_da_boi"))
    match = re.search(r"\bcủa\s+(?:(?:Công ty|Ngân hàng|Tập đoàn|Tổng công ty)(?:\s+mẹ)?|[A-ZĐ]\w+)"
                      r"\s+((?:năm|giai đoạn|kỳ)\b)", text)
    if match:
        edits.append(Edit(match.start(1), match.start(1), "của ", "phrase_structure", "vi_cua_cua"))
    match = re.search(r"\b(các|những)\s+(?=[a-zà-ỹđ])", text)
    if match:
        insert = "những " if match.group(1) == "các" else "các "
        position = match.end() if match.group(1) == "các" else match.start()
        edits.append(Edit(position, position, insert, "phrase_structure", "vi_cac_nhung"))
    match = re.search(r"\b(được)\s+(?:" + "|".join(VI_POSITIVE) + r")\b", text)
    if match:
        edits.append(_sub(match, 1, "bị", "function_word", "vi_duoc_bi"))
    for pair in VI_ORDER_PAIRS:
        match = re.search(rf"\b({pair})\b", text)
        if match:
            first, second = pair.split()
            edits.append(_sub(match, 1, f"{second} {first}", "word_order", "vi_word_order"))
            break
    for marker in VI_COMMA_MARKERS:
        match = re.match(rf"({re.escape(marker)})(,)\s", text)
        if match:
            edits.append(_sub(match, 2, "", "punctuation", "vi_marker_comma"))
            break
    for correct, wrong in VI_PREPOSITIONS:
        match = re.search(rf"(?<!\w)({re.escape(correct)})(?!\w)", text)
        if match:
            edits.append(_sub(match, 1, wrong, "preposition", "vi_preposition"))
            break
    for correct, wrong in VI_SPELLING:
        match = re.search(rf"(?<!\w)({re.escape(correct)})(?!\w)", text)
        if match:
            edits.append(_sub(match, 1, _cap(wrong, match.group(1)), "spelling", "vi_spelling"))
            break
    return edits


EN_COMMA_MARKERS = ("However", "Moreover", "In addition", "Furthermore", "Therefore",
                    "Additionally", "Accordingly", "As a result", "Meanwhile", "In particular",
                    "Notably", "Consequently", "Specifically", "Besides", "Overall")
EN_PREPOSITIONS = (
    (r"in accordance (with)", "to"), (r"compl(?:y|ies|ied|ying) (with)", "to"),
    (r"focus(?:ed|es|ing)? (on)", "in"), (r"depend(?:s|ed|ing)? (on)", "of"),
    (r"responsible (for)", "of"), (r"invest(?:s|ed|ing)? (in)", "on"),
    (r"according (to)", "with"), (r"consist(?:s|ed|ing)? (of)", "in"),
    (r"contribut(?:e|es|ed|ing) (to)", "for"), (r"interested (in)", "on"),
    (r"result(?:s|ed|ing)? (in)", "to"), (r"committed (to)", "for"),
    (r"(?:an|the) increase (in)", "of"), (r"(?:a|the) decrease (in)", "of"),
)
EN_FUNCTION = ((r"in order (to )", ""), (r"\bable (to )", ""), (r"in addition (to )", ""),
               (r"\bone (of )the\b", ""), (r"\bsuch (as )", ""))
EN_PARTICIPLE_E = ("ated", "ived", "ased", "uced", "ured", "oved", "ged", "ized", "ised", "ved",
                   "ced", "tled", "bled", "ined", "ored", "uded", "ued")
EN_PARTICIPLE_ED = ("ched", "shed", "ssed", "xed", "lled", "rmed", "cted", "sted", "nded", "ained",
                    "ened", "rted", "lted", "pted", "ered", "oyed", "ayed")
EN_SINGULAR_VERB = {"is": "are", "has": "have", "was": "were"}
EN_PLURAL_VERB = {"are": "is", "have": "has", "were": "was"}


def en_base(word: str) -> str | None:
    if word.endswith("ied"):
        return word[:-3] + "y"
    if word.endswith(EN_PARTICIPLE_E):
        return word[:-1]
    if word.endswith(EN_PARTICIPLE_ED):
        return word[:-2]
    if len(word) > 5 and word[-3] == word[-4] and word[-3] not in "aeiouls":
        return word[:-3]
    return None


def en_singular(word: str) -> str | None:
    if len(word) <= 3 or word.endswith(("ss", "us", "is")) or not word.endswith("s"):
        return None
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    return word[:-1]


def en_rules(text: str) -> list[Edit]:
    edits: list[Edit] = []
    match = re.search(r"\b(?:[Tt]he|[Tt]his|[Ii]ts|[Tt]hat)\s+([A-Za-z]+)\s+(is|has|was)\b", text)
    if match and not match.group(1).lower().endswith("s"):
        edits.append(_sub(match, 2, EN_SINGULAR_VERB[match.group(2)], "agreement", "en_agreement"))
    else:
        match = re.search(r"\b(?:[Tt]hese|[Tt]hose|[Tt]hey)\s+(?:[a-z]+s\s+)?(are|have|were)\b", text)
        if match:
            edits.append(_sub(match, 1, EN_PLURAL_VERB[match.group(1)], "agreement", "en_agreement"))
    match = re.search(r"(?<!\w)(an)\s+([aeio][a-z]+)\b", text)
    if match:
        edits.append(_sub(match, 1, "a", "article", "en_article_an"))
    else:
        match = re.search(r"(?<![\w.])(a)\s+([bcdfgjklmnpqrstvwz][a-z]+)\b", text)
        if match:
            edits.append(_sub(match, 1, "an", "article", "en_article_an"))
    match = re.search(r"\b(the )(?:largest|leading|first|best|highest|lowest|biggest|same)\b",
                      text)
    if match:
        edits.append(_sub(match, 1, "", "article", "en_article_the"))
    match = re.search(r"\b(?:many|several|various|multiple|numerous|these|those|both)\s+([a-z]+)\b",
                      text)
    if match and en_singular(match.group(1)):
        edits.append(_sub(match, 1, en_singular(match.group(1)), "noun_number", "en_noun_number"))
    match = re.search(r"\b(?:has|have|had)\s+([a-z]+ed)\b", text)
    if match and en_base(match.group(1)):
        edits.append(_sub(match, 1, en_base(match.group(1)), "verb_tense", "en_verb_form"))
    for pattern, wrong in EN_PREPOSITIONS:
        match = re.search(rf"\b{pattern}\b", text, re.I)
        if match:
            edits.append(_sub(match, 1, wrong, "preposition", "en_preposition"))
            break
    for pattern, wrong in EN_FUNCTION:
        match = re.search(pattern, text)
        if match:
            edits.append(_sub(match, 1, wrong, "function_word", "en_function_word"))
            break
    for marker in EN_COMMA_MARKERS:
        match = re.match(rf"({re.escape(marker)})(,)\s", text)
        if match:
            edits.append(_sub(match, 2, "", "punctuation", "en_marker_comma"))
            break
    match = re.search(r"\b(very) ([a-z]{4,})\b", text)
    if match:
        edits.append(Edit(match.start(1), match.end(2), f"{match.group(2)} very", "word_order",
                          "en_word_order"))
    match = re.search(r"(?:^|, )([Tt]here (is|are|was|were))\b", text)
    if match:
        verb = {"is": "has", "are": "have", "was": "had", "were": "had"}[match.group(2)]
        edits.append(_sub(match, 1, _cap(verb, match.group(1)), "sentence_structure",
                          "en_there_have"))
    return edits


RULES: dict[str, Callable[[str], list[Edit]]] = {"vi": vi_rules, "en": en_rules}


def rule_edits(text: str, lang: str, terms: Sequence[str] | None = None) -> list[Edit]:
    """Mọi chỉnh sửa áp được và không chạm vùng bảo vệ, số trong câu không đổi."""
    spans = protected_spans(text, lang, terms)
    result = []
    for edit in RULES[lang](text):
        if overlaps(edit.start, edit.end, spans):
            continue
        source = apply_edit(text, edit)
        if source == text or number_words(source) != number_words(text):
            continue
        if "  " in source or source.startswith(" "):
            continue
        result.append(edit)
    return result


def is_prose(row: dict) -> bool:
    text = row["text"]
    words = text.split()
    digits = sum(any(char.isdigit() for char in word) for word in words)
    return (not row.get("tags") and len(words) >= PROSE_MIN_WORDS and text.endswith((".", "!", "?"))
            and text[0].isupper() and digits / len(words) <= PROSE_MAX_DIGIT_SHARE)


def strange_kinds(row: dict) -> list[str]:
    """Lý do một câu đúng là "lạ": tiêu đề, liệt kê, trích dẫn pháp luật, nhiều số."""
    text = row["text"]
    tags = set(row.get("tags") or [])
    kinds = []
    if "heading" in tags or not text.rstrip().endswith(TERMINAL):
        kinds.append("heading")
    if "list" in tags or LIST_MARKER.match(text) or text.rstrip().endswith(";"):
        kinds.append("list")
    if "legal" in tags or LEGAL.search(text) or LEGAL_EXTRA.search(text):
        kinds.append("legal")
    if "numeric" in tags or len(NUMBER_WORD.findall(text)) >= NUMBER_HEAVY:
        kinds.append("numeric")
    return kinds


def sample_sizes(split: str) -> dict[str, int]:
    quotas = QUOTAS[split]
    sizes = {stratum: math.ceil(quotas[stratum] * ERROR_OVERSAMPLE - 1e-9)
             for stratum in ("llm", "natural", "rule")}
    sizes["correct"] = math.ceil(quotas["correct"] * CORRECT_OVERSAMPLE - 1e-9)
    sizes["strange"] = math.ceil(MIN_STRANGE[split] * CORRECT_OVERSAMPLE - 1e-9)
    return sizes


def assign_strata(pool: Sequence[dict], split: str, lang: str, seed: int,
                  terms: Sequence[str] | None = None) -> list[dict]:
    """Chia pool thành các tầng rời nhau; mục rule mang sẵn chỉnh sửa đã chọn."""
    sizes = sample_sizes(split)
    terms = load_terms(lang) if terms is None else terms
    taken: set[str] = set()
    out: list[dict] = []

    def take(row: dict, stratum: str, rank: int, **extra: Any) -> None:
        taken.add(row["id"])
        out.append({**row, "stratum": stratum, "rank": rank, **extra})

    options = []
    for row in ranked([r for r in pool if is_prose(r)], seed, split, lang, "rule"):
        edits = rule_edits(row["text"], lang, terms)
        if edits:
            options.append((row, {edit.rule: edit for edit in reversed(edits)}))
    rules = sorted({rule for _, by_rule in options for rule in by_rule},
                   key=lambda rule: rank_key(seed, split, lang, "rule", rule))
    rank = 0
    while rank < sizes["rule"] and rules:
        for rule in list(rules):
            if rank == sizes["rule"]:
                break
            row, by_rule = next(((r, b) for r, b in options
                                 if rule in b and r["id"] not in taken), (None, None))
            if row is None:
                rules.remove(rule)
                continue
            take(row, "rule", rank, edit=by_rule[rule])
            rank += 1
    llm_types = LLM_TYPES[lang]
    prose = [r for r in pool if is_prose(r) and r["id"] not in taken]
    for rank, row in enumerate(ranked(prose, seed, split, lang, "llm")[:sizes["llm"]]):
        take(row, "llm", rank, assigned_type=llm_types[rank % len(llm_types)])
    strange = [r for r in pool if r["id"] not in taken and strange_kinds(r)]
    rank = 0
    for row in ranked(strange, seed, split, lang, "correct")[:sizes["strange"]]:
        take(row, "correct", rank, strange=strange_kinds(row))
        rank += 1
    rest = [r for r in pool if r["id"] not in taken]
    for row in ranked(rest, seed, split, lang, "correct")[:sizes["correct"] - rank]:
        take(row, "correct", rank, strange=strange_kinds(row))
        rank += 1
    rest = [r for r in pool if r["id"] not in taken]
    for rank, row in enumerate(ranked(rest, seed, split, lang, "natural")):
        take(row, "natural", rank)
    return out


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pool_path(split: str, lang: str, data_dir: Path = DATA_V2) -> Path:
    return Path(data_dir) / f"fingram_pool_{split}_{lang}.jsonl"


def load_assignments(split: str, seed: int, data_dir: Path = DATA_V2) -> dict[str, list[dict]]:
    return {lang: assign_strata(read_jsonl(pool_path(split, lang, data_dir)), split, lang, seed)
            for lang in LANGS}


def worklist_rows(assignments: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for lang in LANGS:
        for row in assignments[lang]:
            item = {key: row[key] for key in ("id", "lang", "doc_id", "company", "stratum", "rank",
                                              "text")}
            item["tags"] = row.get("tags", [])
            if "assigned_type" in row:
                item["assigned_type"] = row["assigned_type"]
            if "strange" in row:
                item["strange"] = row["strange"]
            rows.append(item)
    return rows


def base_candidate(row: dict, split: str) -> dict:
    return {"id": row["id"], "split": split, "lang": row["lang"], "doc_id": row["doc_id"],
            "company": row["company"], "stratum": row["stratum"], "rank": row["rank"]}


def rule_candidate(row: dict, split: str, seed: int) -> dict:
    edit: Edit = row["edit"]
    source = apply_edit(row["text"], edit)
    return {**base_candidate(row, split), "source": source, "target": row["text"],
            "types": [edit.type], "origin": "rule", "seed": seed,
            "edits": [{"type": edit.type, "rule": edit.rule,
                       "source_span": [edit.start, edit.start + len(edit.replacement)],
                       "target_span": [edit.start, edit.end],
                       "source_text": edit.replacement, "target_text": row["text"][edit.start:edit.end]}]}


def correct_candidate(row: dict, split: str, seed: int) -> dict:
    return {**base_candidate(row, split), "source": row["text"], "target": row["text"],
            "types": [], "origin": "correct", "seed": seed, "strange": row.get("strange", [])}


def char_edits(source: str, target: str) -> list[dict]:
    matcher = difflib.SequenceMatcher(None, source, target, autojunk=False)
    return [{"source_span": [i1, i2], "target_span": [j1, j2], "source_text": source[i1:i2],
             "target_text": target[j1:j2]}
            for op, i1, i2, j1, j2 in matcher.get_opcodes() if op != "equal"]


def check_manual(item: dict, row: dict, terms: Sequence[str]) -> list[str]:
    """Lỗi của một mục viết tay: tầng, nguồn gốc, loại, câu gốc, số và thuật ngữ."""
    problems = []
    origin = item.get("origin")
    if origin not in ORIGINS.get(row["stratum"], ()) or row["stratum"] not in ("llm", "natural"):
        problems.append("stratum")
    types = item.get("types") or []
    if not types or any(t not in TYPES for t in types):
        problems.append("types")
    if origin == "llm" and types != [row.get("assigned_type")]:
        problems.append("assigned_type")
    source, target = nfc(item.get("source", "")), nfc(item.get("target", ""))
    original = nfc(row["text"])
    if (source if origin == "natural" else target) != original:
        problems.append("original")
    if source == target:
        problems.append("no_change")
    if signed_numbers(source) != signed_numbers(target):
        problems.append("numbers")
    if sorted(t.lower() for t in _term_hits(source, terms)) != sorted(
            t.lower() for t in _term_hits(target, terms)):
        problems.append("terms")
    return problems


def _term_hits(text: str, terms: Sequence[str]) -> list[str]:
    return [text[a:b] for a, b in _find_phrases(text, terms)]


def manual_candidate(item: dict, row: dict, split: str, seed: int) -> dict:
    source, target = nfc(item["source"]), nfc(item["target"])
    edits = char_edits(source, target)
    for edit in edits:
        edit["type"] = item["types"][0]
    candidate = {**base_candidate(row, split), "source": source, "target": target,
                 "types": list(item["types"]), "origin": item["origin"], "seed": seed,
                 "edits": edits}
    if item.get("note"):
        candidate["note"] = item["note"]
    return candidate


def build_candidates(assignments: dict[str, list[dict]], split: str, seed: int,
                     manual: Sequence[dict] = ()) -> tuple[list[dict], list[dict]]:
    """Ứng viên rule, correct và mục viết tay hợp lệ; trả thêm danh sách mục viết tay bị loại."""
    rows = {row["id"]: row for lang in LANGS for row in assignments[lang]}
    candidates, rejected = [], []
    for lang in LANGS:
        for row in assignments[lang]:
            if row["stratum"] == "rule":
                candidates.append(rule_candidate(row, split, seed))
            elif row["stratum"] == "correct":
                candidates.append(correct_candidate(row, split, seed))
    seen: set[str] = set()
    terms = {lang: load_terms(lang) for lang in LANGS}
    for item in manual:
        row = rows.get(item.get("id"))
        problems = ["unknown_id"] if row is None else check_manual(item, row, terms[row["lang"]])
        if item.get("id") in seen:
            problems.append("duplicate")
        if problems:
            rejected.append({"id": item.get("id"), "problems": problems})
            continue
        seen.add(item["id"])
        candidates.append(manual_candidate(item, row, split, seed))
    order = {stratum: index for index, stratum in enumerate(STRATA)}
    candidates.sort(key=lambda c: (LANGS.index(c["lang"]), order[c["stratum"]], c["rank"]))
    return candidates, rejected


def m2_block(source: str, references: Sequence[str], types: Sequence[str]) -> str:
    """Một khối M2: dòng S trên token, mỗi đáp án một người chú thích (noop nếu không sửa)."""
    tokens = tokenize(source)
    label = "|".join(types) if types else "noop"
    lines = ["S " + " ".join(tokens)]
    for annotator, reference in enumerate(references):
        ref_tokens = tokenize(reference)
        matcher = difflib.SequenceMatcher(None, tokens, ref_tokens, autojunk=False)
        ops = [op for op in matcher.get_opcodes() if op[0] != "equal"]
        if not ops:
            lines.append(f"A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||{annotator}")
        for _, i1, i2, j1, j2 in ops:
            correction = " ".join(ref_tokens[j1:j2]) or "-NONE-"
            lines.append(f"A {i1} {i2}|||{label}|||{correction}|||REQUIRED|||-NONE-|||{annotator}")
    return "\n".join(lines) + "\n"


def final_problems(candidate: dict, decision: dict,
                   excluded: Mapping[str, Any] | None = None) -> list[str]:
    """Lý do bỏ một mục đã chấp nhận: đáp án cuối (kể cả của phân xử) đổi số, hoặc mục khớp dữ
    liệu huấn luyện trong báo cáo lọc ngược."""
    problems = reference_problems(candidate["source"], final_row(candidate, decision)["references"])
    if excluded and candidate["id"] in excluded:
        problems.append("reverse_decontam")
    return problems


def select_items(candidates: Sequence[dict], decisions: dict[str, dict], split: str,
                 lang: str, excluded: Mapping[str, Any] | None = None) -> list[dict]:
    """Giữ mục được chấp nhận và qua final_problems theo thứ hạng, đúng chỉ tiêu từng tầng."""
    quotas = QUOTAS[split]
    accepted = [c for c in candidates if c["lang"] == lang
                and decisions.get(c["id"], {}).get("accepted")
                and not final_problems(c, decisions[c["id"]], excluded)]
    chosen: list[dict] = []
    for stratum in STRATA:
        pool = sorted((c for c in accepted if c["stratum"] == stratum),
                      key=lambda c: (ORIGINS[stratum].index(c["origin"]), c["rank"]))
        if stratum == "correct":
            strange = [c for c in pool if c.get("strange")][:MIN_STRANGE[split]]
            keep = {c["id"] for c in strange}
            for c in pool:
                if len(keep) >= quotas[stratum]:
                    break
                keep.add(c["id"])
            pool = [c for c in pool if c["id"] in keep]
        chosen.extend(pool[:quotas[stratum]])
    return chosen


def final_row(candidate: dict, decision: dict) -> dict:
    references = decision.get("references") or [candidate["target"]]
    types = decision.get("types", candidate["types"])
    return {"id": candidate["id"], "lang": candidate["lang"], "doc_id": candidate["doc_id"],
            "source": candidate["source"], "references": [nfc(r) for r in references],
            "types": list(types), "origin": candidate["origin"]}


def type_agrees(intended: Sequence[str], assigned: str) -> bool:
    """Loại một mô hình kiểm định tự gán có khớp loại dự kiến không; câu đúng phải là "none"."""
    if not intended:
        return assigned == "none"
    return any(assigned in TYPE_MATCH[t] for t in intended)


def cohen_kappa(left: Sequence[str], right: Sequence[str]) -> float | None:
    """Cohen κ giữa hai dãy nhãn; None khi kỳ vọng ngẫu nhiên đã là đồng thuận tuyệt đối."""
    if not left or len(left) != len(right):
        raise ValueError("hai dãy nhãn phải khác rỗng và cùng độ dài")
    total = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / total
    counts_left, counts_right = Counter(left), Counter(right)
    expected = sum(counts_left[k] * counts_right[k] for k in counts_left) / total ** 2
    if expected == 1:
        return None
    return round((observed - expected) / (1 - expected), 4)


def load_verdicts(path: Path) -> dict[str, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload["verdicts"] if isinstance(payload, dict) else payload
    verdicts = {row["id"]: row for row in rows}
    if len(verdicts) != len(rows):
        raise ValueError(f"{path}: id lặp")
    return verdicts


def _check_verdict(item_id: str, verdict: dict | None) -> dict:
    if verdict is None:
        raise ValueError(f"{item_id}: thiếu kết luận kiểm định")
    if verdict["verdict"] not in ("accept", "reject") or verdict["type"] not in VALIDATOR_TYPES:
        raise ValueError(f"{item_id}: kết luận không hợp lệ {verdict}")
    return verdict


def kappas(candidates: Sequence[dict], val_a: dict[str, dict], val_b: dict[str, dict]) -> dict:
    pairs = [(val_a[c["id"]], val_b[c["id"]]) for c in candidates]
    return {"accept": cohen_kappa([a["verdict"] for a, _ in pairs], [b["verdict"] for _, b in pairs]),
            "type": cohen_kappa([a["type"] for a, _ in pairs], [b["type"] for _, b in pairs]),
            "n": len(pairs)}


def validate(candidates: Sequence[dict], val_a: dict[str, dict], val_b: dict[str, dict],
             arbitration: dict[str, dict]) -> tuple[list[dict], dict]:
    """Quyết định cho từng ứng viên và báo cáo đồng thuận trước phân xử."""
    decisions, routed = [], set()
    routes: Counter = Counter()
    reasons: Counter = Counter()
    by_stratum: dict[str, Counter] = {}
    for c in candidates:
        a = _check_verdict(c["id"], val_a.get(c["id"]))
        b = _check_verdict(c["id"], val_b.get(c["id"]))
        accepts = [v["verdict"] == "accept" for v in (a, b)]
        row: dict[str, Any] = {"id": c["id"], "lang": c["lang"], "stratum": c["stratum"],
                               "a": {"verdict": a["verdict"], "type": a["type"]},
                               "b": {"verdict": b["verdict"], "type": b["type"]}}
        if all(accepts) and all(type_agrees(c["types"], v["type"]) for v in (a, b)):
            row.update(accepted=True, route="validators")
        elif not any(accepts):
            row.update(accepted=False, route="validators", reason="both_rejected")
        else:
            routed.add(c["id"])
            arbiter = arbitration.get(c["id"])
            if arbiter is None:
                row.update(accepted=False, route="arbiter", reason="not_arbitrated")
            elif arbiter["decision"] == "accept":
                row.update(accepted=True, route="arbiter", note=arbiter.get("note", ""))
                for key in ("references", "types"):
                    if arbiter.get(key):
                        row[key] = [nfc(value) for value in arbiter[key]]
            elif arbiter["decision"] == "reject" and arbiter.get("reason") in REJECT_REASONS:
                row.update(accepted=False, route="arbiter", reason=arbiter["reason"],
                           note=arbiter.get("note", ""))
            else:
                raise ValueError(f"{c['id']}: quyết định phân xử không hợp lệ {arbiter}")
        if any(t not in TYPES for t in row.get("types", [])):
            raise ValueError(f"{c['id']}: loại không hợp lệ {row['types']}")
        routes[("accepted_" if row["accepted"] else "rejected_") + row["route"]] += 1
        if not row["accepted"]:
            reasons[row["reason"]] += 1
            by_stratum.setdefault(f"{c['lang']}/{c['stratum']}", Counter())[row["reason"]] += 1
        decisions.append(row)
    stray = sorted(set(arbitration) - routed)
    if stray:
        raise ValueError(f"phân xử cho mục không cần phân xử: {stray[:5]}")
    report = {
        "candidates": len(candidates),
        "kappa_before_arbitration": {
            "all": kappas(candidates, val_a, val_b),
            **{lang: kappas([c for c in candidates if c["lang"] == lang], val_a, val_b)
               for lang in LANGS}},
        "routes": dict(sorted(routes.items())),
        "arbitrated": len(routed),
        "rejects": {reason: reasons[reason] for reason in REJECT_REASONS if reasons[reason]},
        "rejects_by_stratum": {key: dict(sorted(value.items()))
                               for key, value in sorted(by_stratum.items())},
        "type_match": {key: list(value) for key, value in TYPE_MATCH.items()},
        "acceptance_rule": "both accept and both self-assigned types match the intended types "
                           "(none for correct items); both reject is final; otherwise the "
                           "arbiter decides, unarbitrated items are rejected",
    }
    return decisions, report


def instruction_header(paths: Sequence[Path]) -> dict | None:
    """Phần lệnh chung của các prompt kiểm định (trước danh sách ứng viên) và sha256 của nó."""
    if not paths:
        return None
    headers = {Path(p).read_text(encoding="utf-8").split("\n\nCandidates (")[0] for p in paths}
    if len(headers) != 1:
        raise ValueError("các prompt kiểm định có phần lệnh khác nhau")
    header = headers.pop()
    return {"sha256": hashlib.sha256(header.encode("utf-8")).hexdigest(), "text": header,
            "files": len(paths)}


def spotcheck_rows(final: dict[str, list[dict]], split: str, seed: int) -> list[dict]:
    """Mẫu có seed 10% mỗi ngôn ngữ của tập đã khóa cho nhóm kiểm tra."""
    rows = []
    for lang in LANGS:
        size = math.ceil(len(final[lang]) * SPOTCHECK_SHARE - 1e-9)
        for item in ranked(final[lang], seed, split, lang, "spotcheck")[:size]:
            rows.append({"id": item["id"], "lang": lang, "source": item["source"],
                         "reference": " || ".join(item["references"]),
                         "types": "|".join(item["types"]) or "none", "origin": item["origin"],
                         "checker_ok": "", "checker_note": ""})
    return rows


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def assemble(candidates: Sequence[dict], decisions: dict[str, dict], split: str, seed: int,
             out_dir: Path = DATA_V2, inputs: dict[str, str] | None = None,
             validation: dict | None = None, spotcheck_dir: Path | None = None,
             excluded: Mapping[str, Any] | None = None) -> dict:
    meta: dict[str, Any] = {"plan": "ke_hoach_v2 5.6", "split": split, "seed": seed,
                            "quotas": QUOTAS[split], "min_strange": MIN_STRANGE[split],
                            "oversample": {"error": ERROR_OVERSAMPLE, "correct": CORRECT_OVERSAMPLE},
                            "inputs": inputs or {}, "counts": {}, "shortfall": {}, "files": {}}
    if validation is not None:
        meta["validation"] = validation
    dropped: dict[str, Counter] = {lang: Counter() for lang in LANGS}
    for c in candidates:
        if decisions.get(c["id"], {}).get("accepted"):
            dropped[c["lang"]].update(final_problems(c, decisions[c["id"]], excluded))
    if any(dropped.values()) or excluded is not None:
        meta["dropped_after_validation"] = {lang: dict(sorted(dropped[lang].items()))
                                            for lang in LANGS}
    finals: dict[str, list[dict]] = {}
    for lang in LANGS:
        rows = select_items(candidates, decisions, split, lang, excluded)
        final = finals[lang] = [final_row(c, decisions[c["id"]]) for c in rows]
        jsonl = Path(out_dir) / f"fingram_{split}_{lang}.jsonl"
        m2 = Path(out_dir) / f"fingram_{split}_{lang}.m2"
        write_jsonl(jsonl, final)
        blocks = [m2_block(r["source"], r["references"], r["types"]) for r in final]
        m2.parent.mkdir(parents=True, exist_ok=True)
        m2.write_text("\n".join(blocks), encoding="utf-8", newline="\n")
        by_stratum = Counter(c["stratum"] for c in rows)
        meta["counts"][lang] = {
            "strata": {s: by_stratum[s] for s in STRATA},
            "origins": dict(sorted(Counter(r["origin"] for r in final).items())),
            "types": dict(sorted(Counter(t for r in final for t in r["types"]).items())),
            "strange": sum(bool(c.get("strange")) for c in rows if c["stratum"] == "correct"),
            "documents": len({r["doc_id"] for r in final}), "total": len(final)}
        meta["shortfall"][lang] = {s: QUOTAS[split][s] - by_stratum[s] for s in STRATA
                                   if by_stratum[s] < QUOTAS[split][s]}
        for path in (jsonl, m2):
            meta["files"][path.name] = file_sha256(path)
    if spotcheck_dir is not None:
        sheet = Path(spotcheck_dir) / f"fingram_{split}.csv"
        rows = spotcheck_rows(finals, split, seed)
        write_csv(sheet, rows, SPOTCHECK_FIELDS)
        meta["spotcheck"] = {"share": SPOTCHECK_SHARE, "rows": len(rows), "seed": seed,
                             "order": "sha256(<seed>:<split>:<lang>:spotcheck:<id>)"}
        meta["files"][f"{sheet.parent.name}/{sheet.name}"] = file_sha256(sheet)
    write_json(Path(out_dir) / f"fingram_{split}_meta.json", meta)
    return meta


def summary(candidates: Sequence[dict]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for c in candidates:
        key = f"{c['lang']}/{c['stratum']}"
        result.setdefault(key, Counter())[c["origin"]] += 1
    return {key: dict(sorted(value.items())) for key, value in sorted(result.items())}


def command_sample(args: argparse.Namespace) -> int:
    assignments = load_assignments(args.split, args.seed, Path(args.data_dir))
    out = Path(args.out or LABELS / f"fingram_worklist_{args.split}.jsonl")
    count = write_jsonl(out, worklist_rows(assignments))
    print(json.dumps({"worklist": str(out), "rows": count,
                      "strata": {lang: dict(Counter(r["stratum"] for r in assignments[lang]))
                                 for lang in LANGS}}, ensure_ascii=False))
    return 0


def command_candidates(args: argparse.Namespace) -> int:
    assignments = load_assignments(args.split, args.seed, Path(args.data_dir))
    manual = [item for path in args.manual for item in read_jsonl(Path(path))]
    candidates, rejected = build_candidates(assignments, args.split, args.seed, manual)
    if args.only_rule:
        candidates = [c for c in candidates if c["stratum"] == "rule"]
    out = Path(args.out or LABELS / f"fingram_candidates_{args.split}.jsonl")
    write_jsonl(out, candidates)
    print(json.dumps({"candidates": str(out), "rows": len(candidates), "summary": summary(candidates),
                      "rejected": rejected}, ensure_ascii=False, indent=1))
    return 1 if rejected and args.strict else 0


def command_validate(args: argparse.Namespace) -> int:
    labels = Path(args.labels_dir)
    paths = {"candidates": Path(args.candidates or labels / f"fingram_candidates_{args.split}.jsonl"),
             "val_a": Path(args.val_a or labels / f"fingram_val_a_{args.split}.json"),
             "val_b": Path(args.val_b or labels / f"fingram_val_b_{args.split}.json"),
             "arbitration": Path(args.arbitration or labels / f"fingram_arb_{args.split}.json")}
    candidates = read_jsonl(paths["candidates"])
    arbitration = json.loads(paths["arbitration"].read_text(encoding="utf-8"))
    decisions, report = validate(candidates, load_verdicts(paths["val_a"]),
                                 load_verdicts(paths["val_b"]),
                                 {row["id"]: row for row in arbitration["decisions"]})
    report = {"split": args.split,
              "validators": {
                  "a": {"model": args.model_a, "prompt": instruction_header(args.prompts_a)},
                  "b": {"model": args.model_b, "prompt": instruction_header(args.prompts_b)}},
              "arbiter": {"model": arbitration.get("arbiter", args.arbiter)},
              **report, "inputs": {key: file_sha256(path) for key, path in paths.items()}}
    out = Path(args.out or labels / f"fingram_validated_{args.split}.jsonl")
    write_jsonl(out, decisions)
    report["inputs"]["validated"] = file_sha256(out)
    write_json(Path(args.report or labels / f"fingram_validation_{args.split}.json"), report)
    print(json.dumps({key: report[key] for key in ("kappa_before_arbitration", "routes", "rejects")},
                     ensure_ascii=False))
    return 0


def command_assemble(args: argparse.Namespace) -> int:
    candidates_path = Path(args.candidates or LABELS / f"fingram_candidates_{args.split}.jsonl")
    candidates = read_jsonl(candidates_path)
    decisions = {row["id"]: row for row in read_jsonl(Path(args.validated))}
    inputs = {"candidates": file_sha256(candidates_path), "validated": file_sha256(Path(args.validated))}
    validation = None
    if args.validation:
        validation = json.loads(Path(args.validation).read_text(encoding="utf-8"))
        inputs["validation"] = file_sha256(Path(args.validation))
    spotcheck_dir = Path(args.spotcheck_dir) if args.spotcheck_dir else None
    import reverse_decontam

    report = reverse_decontam.load_report(Path(args.reverse_report))
    excluded = reverse_decontam.excluded_ids(report, [f"fingram_{args.split}"])
    inputs["reverse_report"] = file_sha256(Path(args.reverse_report))
    meta = assemble(candidates, decisions, args.split, args.seed, Path(args.out_dir), inputs,
                    validation, spotcheck_dir, excluded)
    print(json.dumps({"counts": meta["counts"], "shortfall": meta["shortfall"]}, ensure_ascii=False))
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sample", "candidates", "validate", "assemble"):
        command = sub.add_parser(name)
        command.add_argument("--split", choices=tuple(QUOTAS), default="test")
        command.add_argument("--seed", type=int)
        command.add_argument("--data_dir", default=str(DATA_V2))
    sub.choices["sample"].add_argument("--out")
    candidates = sub.choices["candidates"]
    candidates.add_argument("--manual", nargs="*", default=[],
                            help="jsonl viết tay cho tầng llm và natural")
    candidates.add_argument("--only_rule", action="store_true")
    candidates.add_argument("--strict", action="store_true")
    candidates.add_argument("--out")
    validate_parser = sub.choices["validate"]
    validate_parser.add_argument("--labels_dir", default=str(LABELS))
    for name in ("candidates", "val_a", "val_b", "arbitration", "out", "report"):
        validate_parser.add_argument(f"--{name}")
    validate_parser.add_argument("--model_a", required=True)
    validate_parser.add_argument("--model_b", required=True)
    validate_parser.add_argument("--arbiter", default="")
    validate_parser.add_argument("--prompts_a", nargs="*", default=[])
    validate_parser.add_argument("--prompts_b", nargs="*", default=[])
    assemble_parser = sub.choices["assemble"]
    assemble_parser.add_argument("--candidates")
    assemble_parser.add_argument("--validated", required=True,
                                 help="jsonl quyết định: id, accepted, references, types")
    assemble_parser.add_argument("--validation", help="báo cáo của lệnh validate, ghi vào meta")
    assemble_parser.add_argument("--reverse_report", required=True,
                                 help="báo cáo của src/reverse_decontam.py; mục khớp bị bỏ")
    assemble_parser.add_argument("--spotcheck_dir", default=str(DATA_V2 / "spotcheck"))
    assemble_parser.add_argument("--out_dir", default=str(DATA_V2))
    args = parser.parse_args(argv)
    if args.seed is None:
        args.seed = SEEDS[args.split]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return {"sample": command_sample, "candidates": command_candidates,
            "validate": command_validate, "assemble": command_assemble}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
