"""Kiểm tra đầu ra OCR đã hậu xử lý và hoàn tác các chỉnh sửa không đạt điều kiện bảo vệ."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from edits import Edit, WordEdit, apply_char_edits, apply_word_edits, char_edits, word_edits
from metrics import strip_vi_diacritics

POLICY_VERSION = "guard-v2"

RULES: tuple[str, ...] = (
    "line_gate",
    "final_punct",
    "first_case",
    "quote_style",
    "number",
    "edit_gate",
    "lexicon",
)

LANGS: tuple[str, ...] = ("vi", "en")

TERMINAL_PUNCT = ".,;:!?…"
QUOTE_CLASSES: tuple[str, ...] = ('"“”„', "'‘’`")
# Chữ có dạng hoa và thường giống nhau: đổi hoa/thường ký tự đầu của các chữ này là sửa lỗi OCR.
CASE_CONFUSABLE = frozenset("cosvwxzkpuil")

# Ánh xạ chữ -> số được phép trong token số; S, B chỉ khi kẹp giữa chữ số hoặc dấu phân cách.
DIGIT_MAP: dict[str, str] = {"O": "0", "o": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8"}
SANDWICH_ONLY = frozenset("SB")
SEPARATORS = ".,:;'"
CURRENCY_PREFIXES: tuple[str, ...] = ("VND", "VNĐ", "USD")

_LOCALE_RE = {
    "vi": re.compile(r"\d{1,3}(?:\.\d{3})*(?:,\d+)?"),
    "en": re.compile(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?"),
}
_PLAIN_RE = {"vi": re.compile(r"\d+(?:,\d+)?"), "en": re.compile(r"\d+(?:\.\d+)?")}
# Số mục (40.3, 3.17, 1.2.3), ngày dạng 31.12.2024 và giờ: không đo giá trị nhưng vẫn đúng khuôn.
_SECTION_RE = re.compile(r"\d{1,3}(?:\.\d{1,2})+|\d{1,2}\.\d{1,2}\.\d{4}")
_TIME_RE = re.compile(r"\d{1,2}:\d{2}")
_NUMBER_CHARS = "0-9" + re.escape("".join(DIGIT_MAP) + SEPARATORS)
_NUMBER_RUN_RE = re.compile(rf"[{_NUMBER_CHARS}]+")
_PCT_RE = re.compile(r" ?%")
_CLEAN_NUMBER_RE = re.compile(rf"[0-9{re.escape(SEPARATORS)}]+")
MINUS_SIGNS = ("-", "−")
_ROMAN = r"(?=[MDCLXVI])M{0,3}(?:C[MD]|D?C{0,3})(?:X[CL]|L?X{0,3})(?:I[XV]|V?I{0,3})"
_ROMAN_RE = re.compile(_ROMAN)
# Số La Mã là một token riêng: chữ hoa, hoặc chữ thường khi có ngoặc đóng như '(iii)', 'ii)'.
_ROMAN_TOKEN_RE = re.compile(r"[(\[]?([A-Za-z]+)([)\]]?)[.,:;]?")


def _confusable_key() -> dict[str, str]:
    pairs = [(ch, digit) for ch, digit in DIGIT_MAP.items()]
    pairs += [(ch, ch.upper()) for ch in "cosvwxzkpu"]
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(a)] = find(b)
    return {ch: find(ch) for ch in parent}


_CONFUSABLE_KEY = _confusable_key()


@dataclass(frozen=True)
class GuardConfig:
    """Bật/tắt và ngưỡng của từng thành phần. Mặc định chưa tinh chỉnh: chọn lại trên val."""

    line_gate: bool = True
    theta_sim: float = 0.7
    theta_len: float = 0.25
    revert_final_punct: bool = True
    revert_first_case: bool = True
    revert_quote_style: bool = True
    number_rule: bool = True
    edit_gate: bool = True
    k_abs: int = 3
    k_rel: float = 0.3
    lexicon_gate: bool = False
    confidence_threshold: float = 60.0
    lm_margin: float = 0.0
    # Thay thế chỉ-dấu/chỉ-ký-tự-dễ-nhầm không có độ tin cậy OCR lẫn mô hình ngôn ngữ thì nhận.
    accept_exempt_without_evidence: bool = True


DEFAULT_CONFIG = GuardConfig()


@dataclass(frozen=True)
class RevertedSpan:
    """Một chỉnh sửa bị hoàn tác; start/end tính trên nguồn (NFC, đã bỏ khoảng trắng hai đầu)."""

    rule: str
    start: int
    end: int
    source: str
    output: str


@dataclass(frozen=True)
class GuardResult:
    text: str
    fired: tuple[str, ...]
    reverted_spans: tuple[RevertedSpan, ...]


def _strip_space(text: str) -> str:
    return "".join(text.split())


# Cổng chấp nhận


def _char_key(ch: str) -> str:
    base = strip_vi_diacritics(ch)
    return _CONFUSABLE_KEY.get(base, base)


def passes_line_gate(source: str, text: str, config: GuardConfig = DEFAULT_CONFIG) -> bool:
    """Kiểm tra tương đồng và chênh lệch độ dài trên chuỗi bỏ khoảng trắng, dấu và ký tự dễ nhầm."""
    src, out = _strip_space(source), _strip_space(text)
    if src == out:
        return True
    src_key, out_key = "".join(map(_char_key, src)), "".join(map(_char_key, out))
    if Levenshtein.normalized_similarity(src_key, out_key) < config.theta_sim:
        return False
    return abs(len(out) - len(src)) <= config.theta_len * len(src)


def is_exempt_substitution(old: str, new: str) -> bool:
    """Hai phía (bỏ khoảng trắng) cùng độ dài và từng cặp ký tự chỉ khác dấu hoặc là cặp dễ nhầm."""
    old, new = _strip_space(old), _strip_space(new)
    return (
        len(old) == len(new)
        and old != new
        and all(a == b or _char_key(a) == _char_key(b) for a, b in zip(old, new))
    )


def passes_edit_gate(old: str, new: str, config: GuardConfig = DEFAULT_CONFIG) -> bool:
    """Cổng mức chỉnh sửa: khoảng cách sửa tuyệt đối không tính khoảng trắng."""
    a, b = _strip_space(old), _strip_space(new)
    if a == b or is_exempt_substitution(a, b):
        return True
    return Levenshtein.distance(a, b) <= config.k_abs + config.k_rel * len(a)


# Biên dòng (mức chuỗi)


def _revert_final_punct(source: str, text: str) -> str:
    if not source[-1:].isalnum():
        return text
    while text and text[-1] in TERMINAL_PUNCT:
        text = text[:-1].rstrip()
    return text


def _first_alpha(text: str) -> int | None:
    return next((k for k, ch in enumerate(text) if ch.isalpha()), None)


def _revert_first_case(source: str, text: str) -> str:
    s, t = _first_alpha(source), _first_alpha(text)
    if s is None or t is None:
        return text
    s_ch, t_ch = source[s], text[t]
    if s_ch == t_ch or s_ch.lower() != t_ch.lower() or s_ch.lower() in CASE_CONFUSABLE:
        return text
    return text[:t] + s_ch + text[t + 1 :]


def _same_quote_class(a: str, b: str) -> bool:
    return any(a in cls and b in cls for cls in QUOTE_CLASSES)


def _revert_quote_style(source: str, text: str) -> str:
    """Hoàn tác thay đổi kiểu nháy đơn, cho phép xóa nháy lạc."""
    edits = []
    for edit in char_edits(source, text):
        old, new = source[edit.start : edit.end], edit.replacement
        if len(old) == len(new):
            new = "".join(a if _same_quote_class(a, b) else b for a, b in zip(old, new))
        else:
            for cls in QUOTE_CLASSES:
                styles = {ch for ch in old if ch in cls}
                if len(styles) == 1:
                    (quote,) = styles
                    new = "".join(quote if ch in cls else ch for ch in new)
        edits.append(Edit(edit.start, edit.end, new))
    return apply_char_edits(source, edits)


# Số liệu


@dataclass(frozen=True)
class NumberToken:
    """Token số trong một chuỗi: body là phần lõi (chữ số, ký tự dễ nhầm, dấu phân cách)."""

    start: int
    end: int
    body: str
    open_paren: bool
    minus: bool
    pct: bool
    close_paren: bool
    # Vị trí dấu trừ (bằng start khi không có dấu trừ).
    sign_start: int = -1

    @property
    def marks(self) -> tuple[bool, bool, bool, bool]:
        return self.open_paren, self.minus, self.pct, self.close_paren


def _digit_like(ch: str) -> bool:
    return ch.isdigit() or ch in DIGIT_MAP


def _segments(text: str) -> list[tuple[int, int]]:
    """Đoạn liền: tách theo khoảng trắng, rồi tại dấu phân cách không nằm giữa hai ký tự giống số."""
    spans = []
    for match in re.finditer(r"\S+", text):
        start = match.start()
        for k in range(match.start(), match.end()):
            if text[k] not in SEPARATORS:
                continue
            inner = match.start() < k < match.end() - 1
            if inner and _digit_like(text[k - 1]) and _digit_like(text[k + 1]):
                continue
            if start < k:
                spans.append((start, k))
            start = k + 1
        if start < match.end():
            spans.append((start, match.end()))
    return spans


def _strip_currency(segment: str) -> str:
    for prefix in CURRENCY_PREFIXES:
        if segment.startswith(prefix) and segment[len(prefix) : len(prefix) + 1].isdigit():
            return segment[len(prefix) :]
    return segment


def _sandwiched(text: str, k: int) -> bool:
    def ok(ch: str) -> bool:
        return ch.isdigit() or ch in SEPARATORS

    return 0 < k < len(text) - 1 and ok(text[k - 1]) and ok(text[k + 1])


def is_code(segment: str) -> bool:
    """Đoạn liền có chữ số thật và có chữ cái ngoài {O, o, l, I} (trừ S, B kẹp giữa chữ số hoặc
    dấu phân cách): mã, giữ nguyên. Ví dụ '91B', 'B09-DN', '73/NQ-CP' là mã; '2O24', '1S0' không."""
    segment = _strip_currency(segment)
    if not any(ch.isdigit() for ch in segment):
        return False
    return any(
        ch.isalpha() and ch not in "OolI" and not (ch in SANDWICH_ONLY and _sandwiched(segment, k))
        for k, ch in enumerate(segment)
    )


def number_tokens(text: str) -> tuple[list[NumberToken], list[str]]:
    """Tách token số và mã theo thứ tự xuất hiện, kèm dấu âm, ngoặc và ranh giới ký tự."""
    tokens: list[NumberToken] = []
    codes: list[str] = []
    for s0, s1 in _segments(text):
        segment = text[s0:s1]
        if is_code(segment):
            codes.append(segment)
            continue
        for match in _NUMBER_RUN_RE.finditer(segment):
            run = match.group(0)
            lead = len(run) - len(run.lstrip(SEPARATORS))
            body = run.strip(SEPARATORS)
            if not any(ch.isdigit() for ch in body):
                continue
            start = s0 + match.start() + lead
            end = start + len(body)
            sign = _minus_position(text, s0, start)
            minus = sign is not None
            open_paren = text[: start if sign is None else sign].rstrip(" ").endswith("(")
            pct = _PCT_RE.match(text, end) is not None
            close_paren = text[end:].lstrip(" %").startswith(")")
            tokens.append(NumberToken(start, end, body, open_paren, minus, pct, close_paren,
                                      start if sign is None else sign))
    return tokens, codes


def _minus_position(text: str, s0: int, start: int) -> int | None:
    """Tìm dấu trừ của token số, phân biệt với gạch nối trong mã và khoảng số."""
    before = text[s0:start]
    if before[-1:] in MINUS_SIGNS:
        attached = len(before) > 1 and (before[-2].isalnum() or before[-2] in "%)]")
        return None if attached else start - 1
    if before:
        return None
    head = text[:start]
    stripped = head.rstrip(" ")
    if len(stripped) == len(head) or stripped[-1:] not in MINUS_SIGNS:
        return None
    dash = len(stripped) - 1
    previous = text[:dash]
    if previous and not (previous[-1].isspace() or previous[-1] in "(["):
        return None
    left = previous.rstrip()
    if left and (left[-1].isdigit() or left[-1] in "%)]"):
        return None
    return dash


def roman_numerals(text: str) -> list[str]:
    """Các số La Mã đứng riêng của text (giao thức mục 11.2a: giữ nguyên), theo thứ tự xuất hiện."""
    found = []
    for token in text.split():
        match = _ROMAN_TOKEN_RE.fullmatch(token)
        if match is None:
            continue
        core, close = match.groups()
        if core.isupper() and _ROMAN_RE.fullmatch(core):
            found.append(core)
        elif core.islower() and close and _ROMAN_RE.fullmatch(core.upper()):
            found.append(core)
    return found


def map_confusables(body: str) -> str:
    """Ánh xạ O, o -> 0; l, I, | -> 1; S -> 5, B -> 8 khi kẹp giữa chữ số hoặc dấu phân cách."""
    return "".join(
        DIGIT_MAP[ch] if ch in DIGIT_MAP and (ch not in SANDWICH_ONLY or _sandwiched(body, k)) else ch
        for k, ch in enumerate(body)
    )


def is_well_formed(body: str, lang: str) -> bool:
    """Đúng khuôn: số theo quy ước ngôn ngữ, số không nhóm, số mục hoặc ngày có dấu chấm, giờ."""
    return any(
        pattern.fullmatch(body)
        for pattern in (_LOCALE_RE[lang], _PLAIN_RE[lang], _SECTION_RE, _TIME_RE)
    )


def number_change_allowed(src: str, out: str, lang: str) -> bool:
    """Kiểm tra phép sửa lõi token số giữ nguyên chữ số và tạo kết quả đúng khuôn."""
    mapped = map_confusables(src)
    if _CLEAN_NUMBER_RE.fullmatch(out) is None:
        return False
    if re.sub(r"\D", "", mapped) != re.sub(r"\D", "", out) or not is_well_formed(out, lang):
        return False
    if mapped == out:
        return True
    if is_well_formed(mapped, lang):
        return False
    return _LOCALE_RE[lang].fullmatch(out) is not None or out.isdigit()


def _number_edit_allowed(
    source: str,
    numbers: tuple[list[NumberToken], list[str]],
    edit: WordEdit,
    lang: str,
    romans: Sequence[str] = (),
) -> bool:
    """Kiểm tra token số, mã và số La Mã của cả dòng sau khi áp riêng một chỉnh sửa."""
    src_tokens, src_codes = numbers
    candidate = apply_word_edits(source, [edit])
    if romans and Counter(romans) - Counter(roman_numerals(candidate)):
        return False
    if not src_tokens and not src_codes and not any(ch.isdigit() for ch in candidate):
        return True
    out_tokens, out_codes = number_tokens(candidate)
    if Counter(src_codes) != Counter(out_codes) or len(src_tokens) != len(out_tokens):
        return False
    return all(
        s.marks == o.marks and (s.body == o.body or number_change_allowed(s.body, o.body, lang))
        for s, o in zip(src_tokens, out_tokens)
    )


# Cổng từ vựng / độ tin cậy


def _word_core(token: str) -> str:
    return re.sub(r"^[\W_]+|[\W_]+$", "", token).lower()


def _strip_punct_words(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", "", text).split()


def _lexicon_allows(
    source: str,
    edit: WordEdit,
    config: GuardConfig,
    tokens: Sequence[tuple[int, int]],
    confidences: Sequence[float | None] | None,
    lexicon: Collection[str] | None,
    lm_score: Callable[[str], float] | None,
) -> bool:
    covered = [t for t, (t0, t1) in enumerate(tokens) if t0 < edit.src_end and t1 > edit.src_start]
    if not covered or _strip_punct_words(edit.src_text) == _strip_punct_words(edit.new_text):
        return True

    def confidence(t: int) -> float | None:
        if confidences is None or confidences[t] is None or confidences[t] < 0:
            return None
        return float(confidences[t])

    low_conf = any(
        (c := confidence(t)) is not None and c < config.confidence_threshold for t in covered
    )
    if low_conf:
        return True
    cores = [_word_core(source[t0:t1]) for t0, t1 in (tokens[t] for t in covered)]
    if any(not any(ch.isalpha() for ch in core) or any(ch.isdigit() for ch in core) for core in cores):
        return True
    if is_exempt_substitution(edit.src_text, edit.new_text):
        if lm_score is not None:
            gain = lm_score(apply_word_edits(source, [edit])) - lm_score(source)
            return gain > config.lm_margin
        no_conf = all(confidence(t) is None for t in covered)
        return no_conf and config.accept_exempt_without_evidence
    return lexicon is not None and any(core not in lexicon for core in cores)


def load_kenlm_scorer(path: str) -> Callable[[str], float]:
    """Hàm log10-xác suất của một dòng theo mô hình KenLM (token tách theo khoảng trắng, chữ thường)."""
    import kenlm

    model = kenlm.Model(path)

    def score(text: str) -> float:
        return model.score(" ".join(text.lower().split()), bos=True, eos=True)

    return score


# API


def apply_guard(
    source: str,
    output: str,
    lang: str,
    config: GuardConfig = DEFAULT_CONFIG,
    confidences: Sequence[float | None] | None = None,
    lexicon: Collection[str] | None = None,
    lm_score: Callable[[str], float] | None = None,
) -> GuardResult:
    """Áp bộ bảo vệ lên một dòng đã hậu xử lý, dùng độ tin cậy OCR và bằng chứng từ vựng nếu có."""
    if lang not in LANGS:
        raise ValueError(f"lang phải thuộc {LANGS}, nhận {lang!r}")
    if output == source:
        return GuardResult(source, (), ())
    src = unicodedata.normalize("NFC", source).strip()
    text = unicodedata.normalize("NFC", output).strip()
    if text == src or not src:
        return GuardResult(src, (), ())
    tokens = [m.span() for m in re.finditer(r"\S+", src)]
    if confidences is not None and len(confidences) != len(tokens):
        raise ValueError(f"confidences có {len(confidences)} phần tử, nguồn có {len(tokens)} token")

    if config.line_gate and not passes_line_gate(src, text, config):
        return GuardResult(src, ("line_gate",), ())

    fired: list[str] = []
    edge_rules: list[tuple[str, Callable[[str], str]]] = []
    if config.revert_final_punct:
        edge_rules.append(("final_punct", lambda t: _revert_final_punct(src, t)))
    if config.revert_first_case:
        edge_rules.append(("first_case", lambda t: _revert_first_case(src, t)))
    if config.revert_quote_style:
        edge_rules.append(("quote_style", lambda t: _revert_quote_style(src, t)))
    for rule, repair in edge_rules:
        repaired = repair(text)
        if repaired != text:
            fired.append(rule)
            text = repaired

    edit_rules: list[tuple[str, Callable[[WordEdit], bool]]] = []
    if config.number_rule:
        numbers = number_tokens(src)
        romans = roman_numerals(src)
        edit_rules.append(
            ("number", lambda e: _number_edit_allowed(src, numbers, e, lang, romans))
        )
    if config.edit_gate:
        edit_rules.append(("edit_gate", lambda e: passes_edit_gate(e.src_text, e.new_text, config)))
    if config.lexicon_gate and (lexicon is not None or confidences is not None or lm_score):
        edit_rules.append((
            "lexicon",
            lambda e: _lexicon_allows(src, e, config, tokens, confidences, lexicon, lm_score),
        ))
    kept: list[WordEdit] = []
    spans: list[RevertedSpan] = []
    for edit in word_edits(src, text):
        rule = next((name for name, allows in edit_rules if not allows(edit)), None)
        if rule is None:
            kept.append(edit)
            continue
        spans.append(RevertedSpan(rule, edit.src_start, edit.src_end, edit.src_text, edit.new_text))
        if rule not in fired:
            fired.append(rule)
    if spans:
        text = apply_word_edits(src, kept)
    return GuardResult(text, tuple(fired), tuple(spans))


def apply_guard_batch(
    sources: Sequence[str],
    outputs: Sequence[str],
    lang: str,
    config: GuardConfig = DEFAULT_CONFIG,
    confidences: Sequence[Sequence[float | None] | None] | None = None,
    lexicon: Collection[str] | None = None,
    lm_score: Callable[[str], float] | None = None,
) -> list[GuardResult]:
    """apply_guard cho từng cặp (nguồn, đầu ra); confidences nếu có thì song song với sources."""
    if len(sources) != len(outputs):
        raise ValueError(f"sources có {len(sources)} dòng, outputs có {len(outputs)} dòng")
    if confidences is not None and len(confidences) != len(sources):
        raise ValueError(f"confidences có {len(confidences)} dòng, sources có {len(sources)}")
    return [
        apply_guard(
            source,
            output,
            lang,
            config,
            None if confidences is None else confidences[k],
            lexicon,
            lm_score,
        )
        for k, (source, output) in enumerate(zip(sources, outputs))
    ]


def fired_counts(results: Iterable[GuardResult]) -> dict[str, int]:
    """Số dòng kích hoạt từng quy tắc, theo thứ tự RULES."""
    counts = Counter(rule for result in results for rule in set(result.fired))
    return {rule: counts[rule] for rule in RULES if counts[rule]}
