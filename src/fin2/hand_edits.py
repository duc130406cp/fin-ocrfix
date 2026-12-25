# Hand edits on a parsed page: numbers, row names, lines of text, and numbers OCR left out of the table

from __future__ import annotations

import re
import statistics
from collections.abc import Callable

from .contracts import BBox, Cell, PageParseResult, ProseLine, Row, Table
from .normalize import detect_separator, parse_number

FIRST_VALUE_COLUMN = 3
CELL_ID = re.compile(r"(.+)-r(\d+)-c(\d+)")


def _blank_place(table: Table, row: Row, column: int) -> BBox | None:
    # Where the missing number should be: its column across, its row down
    across = [c.bbox for r in table.rows for c in r.cells if c.col_index == column and c.bbox]
    down = [c.bbox for c in row.cells if c.bbox]
    if not across or not down:
        return None
    right = statistics.median(b.x + b.width for b in across)
    width = statistics.median(b.width for b in across)
    # A name may wrap over several lines; amounts sit on the last one
    height = min(b.height for b in down)
    return BBox(x=right - width, y=max(b.y + b.height for b in down) - height, width=width, height=height)


def find(parse: PageParseResult, item_id: str) -> tuple[Cell | ProseLine, Row | None, Table | None] | None:
    # The cell or line with this id; a value column with no number in a row gives a new empty cell
    for line in parse.prose_lines:
        if line.id == item_id:
            return line, None, None
    match = CELL_ID.fullmatch(item_id)
    table = next((t for t in parse.tables if match and t.table_id == match[1]), None)
    row = next((r for r in table.rows if r.row_index == int(match[2])), None) if table else None
    if row is None:
        return None
    cell = next((c for c in row.cells if c.cell_id == item_id), None)
    column = int(match[3])
    if cell is None and FIRST_VALUE_COLUMN <= column < len(table.columns):
        cell = Cell(cell_id=item_id, col_index=column, text="", corrected_text="",
                    bbox=_blank_place(table, row, column), source_engine="manual")
    return (cell, row, table) if cell else None


def read_number(text: str, table: Table) -> int | None:
    parsed = parse_number(text, table.thousands or detect_separator([text]))
    return parsed.value if parsed else None


def check(parse: PageParseResult, item_id: str, text: str) -> bool:
    # A value cell takes a number, nothing, or the text OCR read there, even when that is not a number
    item, _, table = find(parse, item_id)
    return (not isinstance(item, Cell) or item.col_index < FIRST_VALUE_COLUMN or not text
            or text == item.before_edit or read_number(text, table) is not None)


def editor(edits: dict[str, tuple[str, str]]) -> Callable[[PageParseResult], bool]:
    # edits: id -> (new text, "manual" or "suggestion"). Returns the function that applies them to one page
    def apply(parse: PageParseResult) -> bool:
        changed = False
        for item_id, (text, source) in edits.items():
            found = find(parse, item_id)
            if found is None:
                continue
            item, row, table = found
            before = item.corrected_text if item.before_edit is None else item.before_edit
            undone = text == before
            item.corrected_text = text
            item.before_edit = None if undone else before
            item.edited_by = None if undone else source
            if isinstance(item, Cell):
                if item.col_index:
                    item.numeric_value = read_number(text, table)
                else:
                    row.label = text
                # A cell added by hand exists only while it holds something
                others = [c for c in row.cells if c.cell_id != item_id]
                keep = [] if undone and item.source_engine == "manual" else [item]
                row.cells = sorted(others + keep, key=lambda c: c.col_index)
            changed = True
        return changed

    return apply
