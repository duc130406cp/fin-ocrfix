# Page parsing: digital text layer or OCR words -> PageParseResult

from __future__ import annotations

import re
import time

from .contracts import BBox, PageParseResult, ProseLine, Table
from .normalize import fold
from .rules import RULES
from .tables import Word, build_tables, group_lines, segments
from .triage import detect_section, is_contents, page_title

# Matched on text folded to lowercase without diacritics; OCR often drops Vietnamese marks.
B03_HINT = re.compile(r"l\w{0,2}u\s*chu\w{0,2}n\s*ti\w{0,2}n|cash\s*flows?")
B02_HINT = re.compile(r"doanh\s*thu|gia\s*von|revenue|cost\s*of\s*(goods|sales)")
B03_CODES = {"03", "04", "05", "06", "07", "08", "09", "12", "13", "14", "15", "16", "17", "27",
             "33", "34", "35", "36"}
B02_CODES = {"25", "26", "51", "52", "62"}


STATEMENT_CODES = {section: {code for rule in rules for code in (rule.total, *(c for _, c in rule.terms))}
                   for section, rules in RULES.items()}
MIN_STATEMENT_CODES = 5


def infer_section(table: Table, hint: str) -> str:
    # Section from the table's own codes and labels; the page title only breaks ties
    section = _infer_section(table, hint)
    if hint in STATEMENT_CODES or section not in STATEMENT_CODES:
        return section
    codes = {row.code for row in table.rows if row.code}
    return section if len(codes & STATEMENT_CODES[section]) >= MIN_STATEMENT_CODES else hint


def _infer_section(table: Table, hint: str) -> str:
    codes = [row.code for row in table.rows if row.code]
    labels = fold(" ".join(row.label for row in table.rows))
    if sum(len(c.rstrip("ab")) == 3 for c in codes) * 2 > len(codes):
        return "B01"
    b03, b02 = len(B03_CODES & set(codes)), len(B02_CODES & set(codes))
    if B03_HINT.search(labels) or b03 >= 3 and b03 > b02:
        return "B03"
    if B02_HINT.search(labels) and "01" in codes or b02 >= 2:
        return "B02"
    if hint in ("B02", "B03"):
        return hint
    return "B02" if codes else hint


def pdf_words(page, scale: float, displayed: bool = False) -> list[Word]:
    # PyMuPDF gives text positions before page rotation; displayed=True places them on the page as it is rendered
    words = []
    for x0, y0, x1, y1, text, *_ in page.get_text("words"):
        if not text.strip():
            continue
        if displayed and page.rotation:
            corners = [(x * page.rotation_matrix.a + y * page.rotation_matrix.c + page.rotation_matrix.e,
                        x * page.rotation_matrix.b + y * page.rotation_matrix.d + page.rotation_matrix.f)
                       for x, y in ((x0, y0), (x1, y1))]
            (x0, x1), (y0, y1) = (sorted(values) for values in zip(*corners))
        words.append(Word(text, x0 * scale, y0 * scale, (x1 - x0) * scale, (y1 - y0) * scale, None))
    return words


def parse_words(document_id: str, page_number: int, words: list[Word], *, width: int, height: int,
                kind: str, engine: str, builder: str, page_text: str | None = None,
                started: float | None = None) -> PageParseResult:
    started = started or time.perf_counter()
    text = page_text if page_text is not None else "\n".join(
        " ".join(w.text for w in line) for line in group_lines(words))
    hint = detect_section(text)
    title = page_title(text)
    section_hint = title if hint not in STATEMENT_CODES and title in STATEMENT_CODES else hint
    contents = is_contents(text)
    tables = [t for t in build_tables(words, table_prefix=f"p{page_number}", section=hint,
                                      page_width=width, engine=engine, builder=builder,
                                      header_text=text[:1500])
              if any(row.code for row in t.rows) or (hint == "B09" and len(t.rows) >= 3)]
    for table in tables:
        table.section = "other" if contents else infer_section(table, section_hint)
    prose = []
    for index, line in enumerate(group_lines(words)):
        if any(t.bbox and t.bbox.y <= line[0].cy <= t.bbox.y + t.bbox.height
               and t.bbox.x <= line[0].x <= t.bbox.x + t.bbox.width for t in tables):
            continue
        seg = segments(line)
        content = " ".join(s.text for s in seg)
        if not content.strip():
            continue
        confs = [w.conf for w in line if w.conf is not None]
        x, y = min(w.x for w in line), min(w.y for w in line)
        prose.append(ProseLine(
            id=f"p{page_number}-l{index}", text=content, corrected_text=content,
            bbox=BBox(x=x, y=y, width=max(w.right for w in line) - x, height=max(w.bottom for w in line) - y),
            ocr_conf=min(confs) if confs else None))
    section = tables[0].section if tables else hint
    return PageParseResult(document_id=document_id, page=page_number, kind=kind, section=section,
                           width=width, height=height, engine=engine, tables=tables, prose_lines=prose,
                           seconds=round(time.perf_counter() - started, 3))


def statement_block(pages: list[int], max_gap: int = 2) -> list[int]:
    # Longest run of statement pages with gaps of at most `max_gap` pages
    runs: list[list[int]] = []
    for page in sorted(set(pages)):
        if runs and page - runs[-1][-1] <= max_gap:
            runs[-1].append(page)
        else:
            runs.append([page])
    return max(runs, key=len) if runs else []
