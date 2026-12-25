"""JSON contracts shared by backend and frontend (plan v3, section 3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PageKind = Literal["digital", "scan", "broken_font", "image"]
Section = Literal["B01", "B02", "B03", "B09", "other"]
EquationStatus = Literal["pass", "fail", "ambiguous", "skipped"]
HighlightLevel = Literal["ok_green", "warn_yellow", "error_red"]


class BBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class PageInfo(BaseModel):
    page: int
    kind: PageKind
    detected_section: Section
    thumbnail_url: str
    image_url: str
    width: int
    height: int
    rotation: int = 0  # clockwise turn applied so the page reads upright; width, height and boxes are after it
    rotation_known: bool = False


class DocumentSession(BaseModel):
    document_id: str
    name: str
    kind: Literal["pdf", "image"]
    page_count: int
    size_bytes: int
    sha256: str
    pages: list[PageInfo]


class Cell(BaseModel):
    cell_id: str
    col_index: int
    text: str
    corrected_text: str
    numeric_value: int | None = None
    bbox: BBox | None = None
    ocr_conf: float | None = None
    source_engine: str
    # Set while a hand edit is in place: the text it replaced and where the new one came from
    before_edit: str | None = None
    edited_by: Literal["manual", "suggestion"] | None = None


class Row(BaseModel):
    row_index: int
    code: str | None = None
    label: str = ""
    cells: list[Cell]


class Table(BaseModel):
    table_id: str
    section: Section
    unit: str | None = None
    unit_scale: int = 1
    thousands: Literal[".", ","] = "."
    bbox: BBox | None = None
    columns: list[str]
    column_roles: list[str | None]
    rows: list[Row]
    builder: Literal["structure", "borderless", "digital"] = "digital"


class ProseLine(BaseModel):
    id: str
    text: str
    corrected_text: str
    bbox: BBox | None = None
    ocr_conf: float | None = None
    edits: list[dict] = Field(default_factory=list)
    before_edit: str | None = None
    edited_by: Literal["manual", "suggestion"] | None = None


class PageParseResult(BaseModel):
    document_id: str
    page: int
    kind: PageKind
    section: Section
    width: int
    height: int
    engine: str
    rotation: int = 0
    tables: list[Table]
    prose_lines: list[ProseLine]
    seconds: float = 0.0


class Suggestion(BaseModel):
    cell_id: str
    current_text: str
    proposed_value: int
    proposed_text: str
    rule: str
    unique: bool


class Equation(BaseModel):
    id: str
    page: int | None = None
    table_id: str | None = None
    column: str | None = None
    formula: str
    lhs: int | None = None
    rhs: int | None = None
    delta: int | None = None
    status: EquationStatus
    involved_cells: list[str]
    suggestion: Suggestion | None = None
    candidates: int = 0
    reasoning_trace: str = ""


class Highlight(BaseModel):
    target_id: str
    page: int
    level: HighlightLevel
    bbox: BBox | None = None
    equation_ids: list[str] = Field(default_factory=list)


class AuditScore(BaseModel):
    passed: int
    total: int
    pass_rate: float | None
    ambiguous_count: int
    fail_count: int


class AuditResult(BaseModel):
    document_id: str
    mode: Literal["local", "hybrid"]
    audit_score: AuditScore
    equations: list[Equation]
    highlights: list[Highlight]
    findings: list[dict] = Field(default_factory=list)
    explanation: str | None = None
    llm_usage: dict | None = None
