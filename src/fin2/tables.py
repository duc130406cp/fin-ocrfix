# Coordinate-based table builder for borderless statements (rows by Y

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass

from .contracts import BBox, Cell, Row, Table
from .normalize import (CODE_TOKEN, column_role, detect_separator, detect_unit, nfc, parse_number)

AMOUNT = re.compile(r"^\(?[-‐‑‒–—−]?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d+)?\)?$|^\(?\d+\)?$|^[-‐‑‒–—−]$")
NEW_ITEM = re.compile(r"^(?:[IVX]+|[A-Za-z]|\d{1,2})[.)](?:\s|$|(?=[^\W\d_]))|^(?:tổng|tong|cộng|cong|total)\b", re.I)
NOTE = re.compile(r"^(?:[IVX]+\.)?\d{1,2}(?:\.\d{1,2})?(?:[a-z]|\([a-z]\))?$|^[IVX]+\.\d{1,2}$")
NOTE_REF = re.compile(r"^\d{1,2}\([a-z]\)$")


@dataclass
class Word:
    text: str
    x: float
    y: float
    width: float
    height: float
    conf: float | None = None

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    @property
    def cy(self) -> float:
        return self.y + self.height / 2


def group_lines(words: list[Word]) -> list[list[Word]]:
    if not words:
        return []
    height = statistics.median(w.height for w in words) or 1.0
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.cy, w.x)):
        if lines and abs(word.cy - statistics.fmean(w.cy for w in lines[-1])) <= 0.5 * height:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda w: w.x) for line in lines]


def merge(words: list[Word]) -> Word:
    confs = [w.conf for w in words if w.conf is not None]
    x, y = min(w.x for w in words), min(w.y for w in words)
    return Word(" ".join(w.text for w in words), x, y, max(w.right for w in words) - x,
                max(w.bottom for w in words) - y, min(confs) if confs else None)


def segments(line: list[Word]) -> list[Word]:
    # Join words of one label; join amounts split by thin spaces ("1 820 000")
    if not line:
        return []
    height = statistics.median(w.height for w in line) or 1.0
    out: list[Word] = []
    for word in line:
        if out:
            prev = out[-1]
            gap = word.x - prev.right
            if AMOUNT.match(prev.text) and re.fullmatch(r"\d{3}\)?", word.text) and gap < 0.6 * height:
                joined = merge([prev, word])
                joined.text = prev.text + word.text
                out[-1] = joined
                continue
            if (not AMOUNT.match(word.text) and not AMOUNT.match(prev.text) and not NOTE_REF.match(word.text)
                    and gap < 1.2 * height):
                out[-1] = merge([prev, word])
                continue
        out.append(word)
    return out


def cluster(edges: list[float], gap: float) -> list[tuple[float, float]]:
    # 1-D clusters of x positions; returns (min, max) ranges
    ranges: list[list[float]] = []
    for value in sorted(edges):
        if ranges and value - ranges[-1][1] <= gap:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return [(a, b) for a, b in ranges]


def _find(ranges: list[tuple[float, float]], value: float, slack: float) -> int | None:
    for index, (a, b) in enumerate(ranges):
        if a - slack <= value <= b + slack:
            return index
    return None


def looks_like_codes(tokens: list[str]) -> bool:
    # VAS codes run down the page mostly increasing and rarely repeat; note references do not
    keys = [int(re.match(r"\d+", t).group()) for t in tokens]
    if len(set(tokens)) < 0.8 * len(tokens):
        return False
    rising = sum(b > a for a, b in zip(keys, keys[1:]))
    return rising >= 0.7 * (len(keys) - 1)


def code_clusters(lines: list[list[Word]], gap: float) -> list[tuple[float, float]]:
    # X ranges of code columns: code tokens followed by an amount on the same line
    hits: list[tuple[float, str]] = []
    for line in lines:
        for i, seg in enumerate(line):
            if CODE_TOKEN.match(seg.text) and any(
                    AMOUNT.match(o.text) and not CODE_TOKEN.match(o.text) for o in line[i + 1:]):
                hits.append((seg.x + seg.width / 2, seg.text))
    counts, codes = {}, {}
    for r in cluster([h for h, _ in hits], gap):
        members = [text for h, text in hits if r[0] - gap <= h <= r[1] + gap]
        counts[r], codes[r] = len(members), members
    ranges = [r for r, n in counts.items() if n >= 3 and looks_like_codes(codes[r])]
    if not ranges:
        return []

    def amounts_between(a: tuple[float, float], b: tuple[float, float]) -> int:
        lo, hi = min(a[1], b[1]), max(a[0], b[0])
        return sum(1 for line in lines for s in line if AMOUNT.match(s.text)
                   and sum(c.isdigit() for c in s.text) >= 4 and lo < s.x < hi)

    kept = [max(ranges, key=counts.get)]
    for r in sorted(ranges, key=counts.get, reverse=True):
        if r not in kept and all(amounts_between(r, k) >= 3 for k in kept):
            kept.append(r)
    return sorted(kept)


def build_tables(words: list[Word], *, table_prefix: str, section: str, page_width: float,
                 engine: str, builder: str = "borderless", header_text: str = "") -> list[Table]:
    # One table per code column; side-by-side statements (assets | liabilities) are split
    gap = page_width * 0.025
    lines = [segments(line) for line in group_lines(words)]
    codes = code_clusters(lines, gap)
    if len(codes) < 2:
        table = build_table(words, table_id=f"{table_prefix}-t1", section=section, gap=gap,
                            code_range=codes[0] if codes else None, engine=engine, builder=builder,
                            header_text=header_text)
        return [table] if table else []
    bounds = [float("-inf")]
    for left, right in zip(codes, codes[1:]):
        between = [s.right for line in lines for s in line
                   if AMOUNT.match(s.text) and left[1] < s.x + s.width / 2 < right[0]]
        bounds.append((max(between) if between else (left[1] + right[0]) / 2) + gap / 2)
    bounds.append(float("inf"))
    tables = []
    for k, code_range in enumerate(codes):
        band = [w for w in words if bounds[k] <= w.x + w.width / 2 < bounds[k + 1]]
        table = build_table(band, table_id=f"{table_prefix}-t{k + 1}", section=section, gap=gap,
                            code_range=code_range, engine=engine, builder=builder, header_text=header_text)
        if table:
            tables.append(table)
    return tables


def build_table(words: list[Word], *, table_id: str, section: str, gap: float,
                code_range: tuple[float, float] | None, engine: str, builder: str,
                header_text: str = "") -> Table | None:
    if not words:
        return None
    lines = [segments(line) for line in group_lines(words)]
    numeric = [seg for line in lines for seg in line if AMOUNT.match(seg.text)]
    left = min(w.x for w in words)
    width = max(w.right for w in words) - left
    floor = code_range[1] + gap if code_range else left + 0.25 * width
    value_like = [s for s in numeric if s.x > floor and not CODE_TOKEN.match(s.text)]
    if len(value_like) < 4:
        return None
    # Column positions come from amount-shaped tokens only; dates and page numbers would bridge columns.
    anchors = [s for s in value_like if re.search(r"[.,()]|^[-‐‑‒–—−]$|\d{5}", s.text)]
    col_ranges = [r for r in cluster([s.right for s in anchors], gap)
                  if sum(r[0] - gap <= s.right <= r[1] + gap for s in anchors) >= 3]
    note_ranges, value_ranges = col_ranges[:-2], col_ranges[-2:]
    if not value_ranges:
        return None

    thousands = detect_separator([s.text for s in numeric])
    unit, scale = detect_unit(header_text + " " + " ".join(w.text for w in words)[:2000])
    columns = ["Chỉ tiêu", "Mã số", "Thuyết minh"] + [f"Cột {i + 1}" for i in range(len(value_ranges))]
    roles: list[str | None] = ["label", "code", "note"] + [None] * len(value_ranges)

    height = statistics.median(w.height for w in words)
    specs: list[dict] = []
    first_row_y = None
    open_row = None  # coded row still waiting for its amounts on the next physical line
    for line in lines:
        below = open_row is not None and min(w.y for w in line) - open_row["bottom"] < 1.5 * height
        label_parts, code, note, values = [], None, None, {}
        for seg in line:
            center = seg.x + seg.width / 2
            if code_range and code is None and code_range[0] - gap <= center <= code_range[1] + gap \
                    and CODE_TOKEN.match(seg.text):
                code = seg
            elif AMOUNT.match(seg.text) and (k := _find(value_ranges, seg.right, gap)) is not None:
                values[k] = seg
            elif note_ranges and NOTE.match(seg.text) and _find(note_ranges, seg.right, gap) is not None:
                note = seg
            elif not values and not AMOUNT.match(seg.text):
                label_parts.append(seg)
        if note is None and label_parts and NOTE_REF.match(label_parts[-1].text):
            note = label_parts.pop()
        label_text = " ".join(seg.text for seg in label_parts)
        continues = below and code is None and not NEW_ITEM.match(label_text)
        if code is None and not values:
            if continues and label_parts:
                open_row.update(label=open_row["label"] + label_parts, bottom=max(w.bottom for w in line))
                continue
            open_row = None
            if first_row_y is None:
                for seg in line:
                    role = column_role(seg.text)
                    k = _find(value_ranges, seg.right, gap * 3)
                    if role in ("current", "prior") and k is not None:
                        columns[3 + k], roles[3 + k] = nfc(seg.text), role
            continue
        if code is None and code_range is not None:
            if continues:
                # Wrapped label: the amounts sit on the last line of the label, which carries no code.
                open_row.update(label=open_row["label"] + label_parts, note=open_row["note"] or note,
                                values=values, bottom=max(w.bottom for w in line))
            open_row = None
            continue
        if code is None and len(values) == 1 and sum(len(s.text.split()) for s in label_parts) > 12:
            continue
        if first_row_y is None:
            first_row_y = line[0].y
        specs.append({"label": label_parts, "code": code, "note": note, "values": values,
                      "bottom": max(w.bottom for w in line)})
        open_row = specs[-1] if code is not None and not values else None
    rows: list[Row] = []
    for index, spec in enumerate(specs):
        cells = []
        if spec["label"]:
            cells.append(_cell(table_id, index, 0, merge(spec["label"]), engine, None))
        if spec["code"]:
            cells.append(_cell(table_id, index, 1, spec["code"], engine, None))
        if spec["note"]:
            cells.append(_cell(table_id, index, 2, spec["note"], engine, None))
        for k, seg in sorted(spec["values"].items()):
            parsed = parse_number(seg.text, thousands)
            cells.append(_cell(table_id, index, 3 + k, seg, engine, parsed.value if parsed else None))
        code = spec["code"]
        rows.append(Row(row_index=index, code=code.text.lower() if code else None,
                        label=" ".join(s.text for s in spec["label"]), cells=cells))
    if not rows:
        return None
    used = [c.bbox for row in rows for c in row.cells if c.bbox]
    x0, y0 = min(b.x for b in used), min(b.y for b in used)
    box = BBox(x=x0, y=y0, width=max(b.x + b.width for b in used) - x0,
               height=max(b.y + b.height for b in used) - y0)
    return Table(table_id=table_id, section=section, unit=unit, unit_scale=scale, thousands=thousands,
                 bbox=box, columns=columns, column_roles=roles, rows=rows, builder=builder)


def _cell(table_id: str, row: int, col: int, seg: Word, engine: str, value: int | None) -> Cell:
    text = nfc(seg.text)
    return Cell(cell_id=f"{table_id}-r{row}-c{col}", col_index=col, text=text, corrected_text=text,
                numeric_value=value, bbox=BBox(x=seg.x, y=seg.y, width=seg.width, height=seg.height),
                ocr_conf=seg.conf, source_engine=engine)
