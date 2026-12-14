"""Làm sạch đầu ra mô hình và trả về nguồn khi đầu ra vi phạm các kiểm tra định dạng hoặc độ dài."""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

LANGS: tuple[str, ...] = ("vi", "en")

FLAGS: tuple[str, ...] = (
    "empty_source",
    "prompt_leak",
    "trim",
    "empty_output",
    "repetition",
    "length_ratio",
)

LEAK_MARKERS: tuple[str, ...] = ("Dòng OCR", "OCR line", "Dòng đã sửa", "Corrected line")

SW_MATCH = 1.0
SW_MISMATCH = -1.0
SW_GAP_OPEN = -1.0
SW_GAP_EXTEND = -0.5


@dataclass(frozen=True)
class PostprocessConfig:
    leak_markers: tuple[str, ...] = LEAK_MARKERS
    trim: bool = True
    # k: số ký tự (không tính khoảng trắng) đầu ra được phép dài hơn nguồn trước khi xét cắt.
    trim_k: int = 8
    # Đuôi không căn được từ chừng này ký tự trở lên cũng kích hoạt cắt.
    trim_min_tail: int = 4
    # Chỉ cắt ở phía mà phần nguồn chưa căn được không quá chừng này ký tự.
    trim_max_unaligned: int = 3
    trim_min_coverage: float = 0.5
    repeat_ngram: int = 3
    repeat_min_count: int = 3
    min_length_ratio: float = 0.5
    max_length_ratio: float = 2.0
    length_slack: int = 5


DEFAULT_CONFIG = PostprocessConfig()


@dataclass(frozen=True)
class PostResult:
    text: str
    flags: tuple[str, ...]


def local_alignment(a: str, b: str) -> tuple[float, int, int, int, int] | None:
    """Smith-Waterman với gap affine (Gotoh): trả về (điểm, a_start, a_end, b_start, b_end)."""
    n, m = len(a), len(b)
    if not n or not m:
        return None
    av = np.fromiter(map(ord, a), dtype=np.int64, count=n)
    bv = np.fromiter(map(ord, b), dtype=np.int64, count=m)
    shape = (n + 1, m + 1)
    H = np.zeros(shape)
    M = np.full(shape, -np.inf)
    E = np.full(shape, -np.inf)
    F = np.full(shape, -np.inf)
    ramp = SW_GAP_EXTEND * np.arange(m + 1)
    for i in range(1, n + 1):
        M[i, 1:] = H[i - 1, :-1] + np.where(bv == av[i - 1], SW_MATCH, SW_MISMATCH)
        E[i, 1:] = np.maximum(H[i - 1, 1:] + SW_GAP_OPEN, E[i - 1, 1:] + SW_GAP_EXTEND)
        opened = np.maximum(np.maximum(M[i], E[i]), 0.0)
        # Cực đại tích lũy tính gap affine vì mở lại gap không lợi hơn kéo dài gap hiện có.
        best = np.maximum.accumulate(opened - ramp)
        F[i, 1:] = SW_GAP_OPEN + ramp[:-1] + best[:-1]
        H[i] = np.maximum(opened, F[i])
    i, j = np.unravel_index(int(np.argmax(H)), shape)
    score = float(H[i, j])
    if score <= 0:
        return None
    a_end, b_end = int(i), int(j)

    def state_at(r: int, c: int) -> str:
        if H[r, c] == M[r, c]:
            return "M"
        return "E" if H[r, c] == E[r, c] else "F"

    state = state_at(i, j)
    while True:
        if state == "M":
            if H[i - 1, j - 1] <= 0:
                return score, int(i - 1), a_end, int(j - 1), b_end
            i, j = i - 1, j - 1
            state = state_at(i, j)
        elif state == "E":
            extended = i > 1 and E[i, j] == E[i - 1, j] + SW_GAP_EXTEND
            i -= 1
            if not extended:
                state = state_at(i, j)
        else:
            extended = j > 1 and F[i, j] == F[i, j - 1] + SW_GAP_EXTEND
            j -= 1
            if not extended:
                state = state_at(i, j)


def _nonspace(text: str) -> tuple[list[int], str]:
    positions = [k for k, ch in enumerate(text) if not ch.isspace()]
    return positions, "".join(text[k] for k in positions)


def _count_nonspace(text: str) -> int:
    return sum(not ch.isspace() for ch in text)


def trim_overgeneration(source: str, output: str, config: PostprocessConfig = DEFAULT_CONFIG) -> str:
    """Cắt phần đầu ra không căn được với nguồn, giữ biên đủ rộng để tránh mất sửa hợp lệ."""
    s_pos, s_chars = _nonspace(source)
    o_pos, o_chars = _nonspace(output)
    if not s_chars or not o_chars or s_chars == o_chars:
        return output
    aligned = local_alignment(s_chars, o_chars)
    if aligned is None:
        return output
    _, sa, sb, oa, ob = aligned
    if sb - sa < config.trim_min_coverage * len(s_chars):
        return output
    left_rest = _count_nonspace(source[: s_pos[sa]])
    right_rest = _count_nonspace(source[s_pos[sb - 1] + 1 :])
    start, end = 0, len(output)
    if left_rest <= config.trim_max_unaligned:
        start = o_pos[oa]
        k = start - 1
        while k >= 0 and left_rest > 0:
            if not output[k].isspace():
                left_rest -= 1
                start = k
            k -= 1
        while start > 0 and not output[start - 1].isspace():
            start -= 1
    if right_rest <= config.trim_max_unaligned:
        end = o_pos[ob - 1] + 1
        k = end
        while k < len(output) and right_rest > 0:
            if not output[k].isspace():
                right_rest -= 1
                end = k + 1
            k += 1
        while end < len(output) and not output[end].isspace():
            end += 1
    removed = _count_nonspace(output[:start]) + _count_nonspace(output[end:])
    too_long = len(o_chars) - len(s_chars) > config.trim_k
    if removed == 0 or (removed < config.trim_min_tail and not too_long):
        return output
    return output[start:end].strip()


def _first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def is_prompt_leak(source: str, output: str, markers: Iterable[str]) -> bool:
    """Đầu ra chứa một dấu hiệu prompt (không phân biệt hoa thường) mà nguồn không chứa."""
    src, out = source.casefold(), output.casefold()
    return any(
        key and key in out and key not in src
        for key in (marker.strip().casefold() for marker in markers)
    )


def has_repetition(source: str, text: str, n: int, min_count: int) -> bool:
    """Có n-gram từ lặp ít nhất min_count lần và nhiều hơn số lần nó có trong nguồn."""

    def grams(tokens: list[str]) -> Counter[tuple[str, ...]]:
        return Counter(zip(*(tokens[k:] for k in range(n))))

    src_grams = grams(source.split())
    return any(
        count >= min_count and count > src_grams[gram] for gram, count in grams(text.split()).items()
    )


def length_out_of_bounds(source: str, text: str, config: PostprocessConfig = DEFAULT_CONFIG) -> bool:
    n = len(source)
    return (
        len(text) > config.max_length_ratio * n + config.length_slack
        or len(text) < config.min_length_ratio * n - config.length_slack
    )


def clean_output(
    source: str,
    output: str,
    lang: str,
    prompt_texts: tuple[str, ...] = (),
    config: PostprocessConfig | None = None,
) -> PostResult:
    """Hậu xử lý một dòng đầu ra; text luôn ở dạng NFC, đã bỏ khoảng trắng hai đầu."""
    if lang not in LANGS:
        raise ValueError(f"lang phải thuộc {LANGS}, nhận {lang!r}")
    config = config or DEFAULT_CONFIG
    src = unicodedata.normalize("NFC", source).strip()
    text = unicodedata.normalize("NFC", output).strip()
    if not src:
        return PostResult("", () if not text else ("empty_source",))
    if text == src:
        return PostResult(src, ())
    flags: list[str] = []

    def fallback(flag: str) -> PostResult:
        return PostResult(src, (*flags, flag))

    markers = (*config.leak_markers, *(_first_line(p) for p in prompt_texts))
    if is_prompt_leak(src, text, markers):
        return fallback("prompt_leak")
    if config.trim:
        trimmed = trim_overgeneration(src, text, config)
        if trimmed != text:
            flags.append("trim")
            text = trimmed
    if not text:
        return fallback("empty_output")
    if has_repetition(src, text, config.repeat_ngram, config.repeat_min_count):
        return fallback("repetition")
    if length_out_of_bounds(src, text, config):
        return fallback("length_ratio")
    return PostResult(text, tuple(flags))


def clean_outputs(
    sources: Sequence[str],
    outputs: Sequence[str],
    lang: str,
    prompt_texts: tuple[str, ...] = (),
    config: PostprocessConfig | None = None,
) -> list[PostResult]:
    """clean_output cho từng cặp (nguồn, đầu ra)."""
    if len(sources) != len(outputs):
        raise ValueError(f"sources có {len(sources)} dòng, outputs có {len(outputs)} dòng")
    return [clean_output(s, o, lang, prompt_texts, config) for s, o in zip(sources, outputs)]


def flag_counts(results: Iterable[PostResult]) -> dict[str, int]:
    """Số dòng mang từng cờ, theo thứ tự FLAGS."""
    counts = Counter(flag for result in results for flag in set(result.flags))
    return {flag: counts[flag] for flag in FLAGS if counts[flag]}
