"""Tách chỉnh sửa mức ký tự hoặc từ trên tọa độ nguồn, dùng chung cho bộ chấm và rà soát."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

_TOKEN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Edit:
    """Chỉnh sửa mức ký tự: thay source[start:end] bằng replacement; phép chèn có start == end."""

    start: int
    end: int
    replacement: str

    @property
    def weight(self) -> int:
        return max(self.end - self.start, len(self.replacement))


@dataclass(frozen=True)
class WordEdit:
    """Chỉnh sửa mức từ: thay source[src_start:src_end] (== src_text) bằng new_text."""

    src_start: int
    src_end: int
    src_text: str
    new_text: str


def char_edits(source: str, other: str) -> list[Edit]:
    """Chỉnh sửa tối thiểu mức ký tự biến source thành other."""
    edits: list[Edit] = []
    start = end = -1
    pieces: list[str] = []
    for op in Levenshtein.opcodes(source, other):
        if op.tag == "equal":
            if start >= 0:
                edits.append(Edit(start, end, "".join(pieces)))
                start, pieces = -1, []
            continue
        if start < 0:
            start = op.src_start
        end = op.src_end
        pieces.append(other[op.dest_start : op.dest_end])
    if start >= 0:
        edits.append(Edit(start, end, "".join(pieces)))
    return edits


def _trim_common_space(a: str, b: str) -> tuple[int, int]:
    """Số ký tự khoảng trắng chung ở đầu và ở cuối của a và b (không chồng nhau)."""
    head = 0
    limit = min(len(a), len(b))
    while head < limit and a[head] == b[head] and a[head].isspace():
        head += 1
    tail = 0
    limit -= head
    while tail < limit and a[-1 - tail] == b[-1 - tail] and a[-1 - tail].isspace():
        tail += 1
    return head, tail


def word_edits(source: str, other: str) -> list[WordEdit]:
    """Căn token bằng Levenshtein và gộp chỉnh sửa giữa các điểm neo, trả về tọa độ ký tự trên nguồn."""
    s_spans = [m.span() for m in _TOKEN_RE.finditer(source)]
    o_spans = [m.span() for m in _TOKEN_RE.finditer(other)]
    s_tokens = [source[a:b] for a, b in s_spans]
    o_tokens = [other[a:b] for a, b in o_spans]
    anchors: list[tuple[int, int]] = []
    for op in Levenshtein.opcodes(s_tokens, o_tokens):
        if op.tag == "equal":
            anchors.extend(zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end)))

    edits: list[WordEdit] = []
    s_pos = o_pos = 0
    for i, k in [*anchors, (None, None)]:
        s_next = len(source) if i is None else s_spans[i][0]
        o_next = len(other) if k is None else o_spans[k][0]
        a, b = source[s_pos:s_next], other[o_pos:o_next]
        if a != b:
            head, tail = _trim_common_space(a, b)
            start, end = s_pos + head, s_next - tail
            edits.append(WordEdit(start, end, source[start:end], b[head : len(b) - tail]))
        if i is not None:
            s_pos, o_pos = s_spans[i][1], o_spans[k][1]
    return edits


def apply_char_edits(source: str, edits: Iterable[Edit]) -> str:
    """Áp các chỉnh sửa mức ký tự (không chồng nhau) lên source."""
    return _splice(source, ((e.start, e.end, e.replacement) for e in edits))


def apply_word_edits(source: str, edits: Iterable[WordEdit]) -> str:
    """Áp các chỉnh sửa mức từ (không chồng nhau) lên source; tập con nào cũng áp được."""
    return _splice(source, ((e.src_start, e.src_end, e.new_text) for e in edits))


def _splice(source: str, spans: Iterable[tuple[int, int, str]]) -> str:
    parts: list[str] = []
    pos = 0
    for start, end, text in sorted(spans, key=lambda span: (span[0], span[1])):
        if start < pos:
            raise ValueError(f"chỉnh sửa chồng nhau tại vị trí {start}")
        parts.append(source[pos:start])
        parts.append(text)
        pos = end
    parts.append(source[pos:])
    return "".join(parts)
