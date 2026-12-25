# Excel workbooks and printable audit reports from cached document data

from __future__ import annotations

import io
import json
import re
from collections import Counter
from html import escape
from pathlib import Path

import pymupdf as fitz
from openpyxl import Workbook
from openpyxl.cell.cell import Cell as ExcelCell
from openpyxl.comments import Comment
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from .contracts import AuditResult, Cell, Equation, PageParseResult, Table
from .normalize import format_number

STATUS_LABELS = {"pass": "Đạt", "fail": "Lệch", "ambiguous": "Nhập nhằng", "skipped": "Bỏ qua"}
STATUS_COLORS = {"pass": "E2F0D9", "ambiguous": "FFF2CC", "fail": "FCE4D6"}
STATUS_PRIORITY = {"pass": 1, "ambiguous": 2, "fail": 3}
SUM_FORMULA = re.compile(r"\s*([\w]+)\s*==\s*([\w]+(?:\s*\+\s*[\w]+)*)\s*", re.ASCII)


def _write(cell: ExcelCell, value: object) -> None:
    cell.value = value
    if isinstance(value, str):
        cell.data_type = "s"


def _comment(cell: ExcelCell, text: str) -> None:
    previous = f"{cell.comment.text}\n" if cell.comment else ""
    cell.comment = Comment(previous + text, "FinOCRFix")


def _suggestion(equation: Equation) -> str:
    item = equation.suggestion
    if item is None:
        return ""
    return (f"{item.cell_id}: {item.current_text} → {item.proposed_text} "
            f"({item.rule}; {'duy nhất' if item.unique else 'cần xác nhận'})")


def _equation_values(equation: Equation) -> list:
    return [equation.id, equation.page, equation.formula, equation.lhs, equation.rhs,
            equation.delta, STATUS_LABELS[equation.status], _suggestion(equation)]


def _unit(table: Table) -> str:
    return (f"Đơn vị: {table.unit or 'chưa xác định'}; hệ số đơn vị: {table.unit_scale}. "
            "Số liệu chưa nhân hệ số đơn vị.")


def _sheet_name(workbook: Workbook, section: str, page: int) -> str:
    base = f"{section} tr{page}"[:31]
    name, index = base, 2
    while name.casefold() in {title.casefold() for title in workbook.sheetnames}:
        suffix = f" ({index})"
        name = base[:31 - len(suffix)] + suffix
        index += 1
    return name


def _add_formulas(equations: list[Equation], cells: dict[str, tuple[Cell, ExcelCell, str | None]]) -> None:
    for equation in equations:
        match = SUM_FORMULA.fullmatch(equation.formula)
        ids = equation.involved_cells
        if equation.status not in ("pass", "fail") or not match or len(ids) < 2:
            continue
        if any(cell_id not in cells for cell_id in ids):
            continue
        involved = [cells[cell_id] for cell_id in ids]
        totals = [item for item in involved if item[2] and item[2].lower() == match[1].lower()]
        if len(totals) != 1:
            continue
        source, target, _ = totals[0]
        terms = [item for item in involved if item[0].cell_id != source.cell_id]
        term_codes = {value.strip().lower() for value in match[2].split("+")}
        if len(term_codes) < 2:
            continue
        if any(c.numeric_value is None or c.col_index != source.col_index or row_code is None
               or row_code.lower() not in term_codes for c, _, row_code in terms):
            continue
        if source.numeric_value is None or not terms:
            continue
        if target.comment is None:
            _comment(target, f"OCR gốc: {source.text}")
        _comment(target, f"Giá trị trước khi xuất: {source.numeric_value}")
        target.value = "=SUM(" + ",".join(cell.coordinate for _, cell, _ in terms) + ")"


def build_workbook(parses: list[PageParseResult], audit: AuditResult) -> bytes:
    workbook = Workbook()
    summary = workbook.active
    summary.title = "Tổng hợp"
    score = audit.audit_score
    counts = Counter(e.status for e in audit.equations)
    summary_rows = [
        ["Tổng hợp kiểm chứng"], ["Điểm kiểm chứng", score.pass_rate],
        ["Số phương trình đạt", score.passed], ["Tổng phương trình kiểm chứng", score.total],
        ["Số phương trình lệch", score.fail_count], ["Số phương trình nhập nhằng", score.ambiguous_count],
        *[[f"Trạng thái: {label}", counts[status]] for status, label in STATUS_LABELS.items()],
        [], ["Mã", "Trang", "Công thức", "Vế trái", "Vế phải", "Chênh lệch", "Trạng thái", "Đề xuất"],
        *[_equation_values(equation) for equation in audit.equations],
    ]
    for row_index, values in enumerate(summary_rows, 1):
        for column, value in enumerate(values, 1):
            _write(summary.cell(row_index, column), value)
    summary["B2"].number_format = "0.0%"
    for column, width in {"A": 38, "B": 14, "C": 50, "D": 22, "E": 22, "F": 22, "G": 18, "H": 70}.items():
        summary.column_dimensions[column].width = width

    statuses: dict[str, str] = {}
    for equation in audit.equations:
        if equation.status not in STATUS_PRIORITY:
            continue
        for cell_id in equation.involved_cells:
            previous = statuses.get(cell_id, "pass")
            if STATUS_PRIORITY[equation.status] >= STATUS_PRIORITY[previous]:
                statuses[cell_id] = equation.status

    for parse in parses:
        for table in parse.tables:
            sheet = workbook.create_sheet(_sheet_name(workbook, table.section, parse.page))
            _write(sheet.cell(1, 1), _unit(table))
            for column, title in enumerate(table.columns, 1):
                cell = sheet.cell(2, column)
                _write(cell, title)
                cell.font = Font(bold=True)
                sheet.column_dimensions[get_column_letter(column)].width = 24
            cells = {}
            for row_index, row in enumerate(table.rows, 3):
                for cell in row.cells:
                    target = sheet.cell(row_index, cell.col_index + 1)
                    role = table.column_roles[cell.col_index] if cell.col_index < len(table.column_roles) else None
                    value = cell.numeric_value if cell.numeric_value is not None else cell.corrected_text
                    if role in ("label", "code"):
                        value = cell.corrected_text
                    _write(target, value)
                    if isinstance(value, int):
                        target.number_format = '#,##0;(#,##0);0'
                    if cell.corrected_text != cell.text:
                        _comment(target, f"OCR gốc: {cell.text or '(trống)'}")
                    if status := statuses.get(cell.cell_id):
                        target.fill = PatternFill("solid", fgColor=STATUS_COLORS[status])
                    cells[cell.cell_id] = (cell, target, row.code)
                for column, role in enumerate(table.column_roles, 1):
                    if role == "label":
                        _write(sheet.cell(row_index, column), row.label)
                    elif role == "code":
                        _write(sheet.cell(row_index, column), row.code)
            _add_formulas(audit.equations, cells)
            sheet.freeze_panes = "A3"
            if table.columns:
                sheet.auto_filter.ref = f"A2:{get_column_letter(len(table.columns))}{max(2, len(table.rows) + 2)}"
            for column, role in enumerate(table.column_roles, 1):
                if role == "label":
                    sheet.column_dimensions[get_column_letter(column)].width = 60
                elif role == "code":
                    sheet.column_dimensions[get_column_letter(column)].width = 12
    buffer = io.BytesIO()
    workbook.save(buffer)
    workbook.close()
    return buffer.getvalue()


def _html(value: object) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        value = format_number(value, parens=False)
    return escape("" if value is None else str(value), quote=True)


def _html_table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{_html(value)}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{_html(value)}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_report_html(parses: list[PageParseResult], audit: AuditResult, document_name: str) -> str:
    score = audit.audit_score
    rate = "Chưa có" if score.pass_rate is None else f"{score.pass_rate:.1%}"
    parts = [
        '<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">',
        f"<title>Báo cáo kiểm chứng — {_html(document_name)}</title>",
        """<style>
        body { font-family: sans-serif; color: #202920; margin: 28px; font-size: 11pt; }
        h1 { font-size: 22pt; } h2 { font-size: 16pt; margin-top: 24px; }
        h3 { font-size: 12pt; } table { border-collapse: collapse; width: 100%; margin: 12px 0; }
        th, td { border: 1px solid #ccd4cc; padding: 6px; text-align: left; overflow-wrap: anywhere; }
        th { background: #eef2ee; } .fail { border-left: 4px solid #b64232; padding-left: 12px; }
        .ambiguous { border-left: 4px solid #bb8b16; padding-left: 12px; }
        p, td { white-space: pre-wrap; } summary { cursor: pointer; font-weight: bold; }
        @media print { body { margin: 0; font-size: 9pt; } details > * { display: block; } }
        </style></head><body>""",
        f"<h1>Báo cáo kiểm chứng tài chính</h1><p>Tài liệu: {_html(document_name)}</p>",
        f"<h2>Tổng hợp</h2><p>Điểm kiểm chứng: {rate} · Đạt: {score.passed}/{score.total}"
        f" · Lệch: {score.fail_count} · Nhập nhằng: {score.ambiguous_count}</p>",
        f"<p>Số trang đã phân tích: {len(parses)}</p>",
    ]
    if audit.explanation:
        parts.append(f"<p>{_html(audit.explanation)}</p>")
    for status, title in (("fail", "Phương trình lệch"), ("ambiguous", "Phương trình nhập nhằng")):
        parts.append(f"<h2>{title}</h2>")
        equations = [e for e in audit.equations if e.status == status]
        if not equations:
            parts.append("<p>Không có.</p>")
        for equation in equations:
            parts.append(
                f'<div class="{status}"><h3>{_html(equation.id)} · Trang {_html(equation.page)}</h3>'
                f"<p>{_html(equation.formula)}</p><p>Vế trái: {_html(equation.lhs)}; "
                f"vế phải: {_html(equation.rhs)}; chênh lệch: {_html(equation.delta)}</p>"
                f"<p>Diễn giải: {_html(equation.reasoning_trace)}</p>"
                f"<p>Đề xuất: {_html(_suggestion(equation) or 'Cần đối chiếu tài liệu gốc.')}</p></div>"
            )
    headers = ["Mã", "Trang", "Công thức", "Vế trái", "Vế phải", "Chênh lệch", "Trạng thái", "Đề xuất"]
    passed = [_equation_values(e) for e in audit.equations if e.status == "pass"]
    parts.append(f"<details><summary>Phương trình đạt ({len(passed)})</summary>"
                 + _html_table(headers, passed) + "</details>")
    skipped = [_equation_values(e) for e in audit.equations if e.status == "skipped"]
    if skipped:
        parts.append("<h2>Phương trình bỏ qua</h2>" + _html_table(headers, skipped))
    parts.append("<h2>Các phát hiện</h2><ul>")
    for finding in audit.findings:
        parts.append(f"<li>{_html(finding.get('message') or json.dumps(finding, ensure_ascii=False))}</li>")
    parts.append("</ul>" if audit.findings else "<li>Không có phát hiện bổ sung.</li></ul>")
    if audit.llm_usage is not None:
        parts.append("<h2>Thống kê sử dụng mô hình ngôn ngữ</h2>"
                     + _html_table(["Thông số", "Giá trị"], list(map(list, audit.llm_usage.items()))))
    parts.append("<h2>Số liệu được kiểm tra</h2>")
    for parse in parses:
        for table in parse.tables:
            parts.append(f"<h3>{_html(table.section)} · Trang {parse.page}</h3><p>{_html(_unit(table))}</p>")
            rows = []
            for row in table.rows:
                values = {cell.col_index: cell.corrected_text for cell in row.cells}
                for column, role in enumerate(table.column_roles):
                    if role == "label":
                        values[column] = row.label
                    elif role == "code":
                        values[column] = row.code
                rows.append([values.get(i, "") for i in range(len(table.columns))])
            parts.append(_html_table(table.columns, rows))
    return "".join(parts) + "</body></html>"


def build_report_pdf(html: str) -> bytes:
    archive = fitz.Archive()
    css = "body { font-size: 9pt !important; margin: 0 !important; } table { font-size: 8pt; }"
    font_paths = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    font = next((path for path in font_paths if path.is_file()), None)
    if font:
        archive.add(str(font.parent))
        css += (f'@font-face {{ font-family: Report; src: url("{font.name}"); }} '
                'body { font-family: Report !important; }')
    else:
        archive.add((fitz.Font("cjk").buffer, "report.ttf"))
        css += ('@font-face { font-family: Report; src: url("report.ttf"); } '
                'body { font-family: Report !important; }')
    story = fitz.Story(html=html.replace("<details>", "<details open>"), user_css=css, archive=archive)
    page = fitz.paper_rect("a4-l")

    def layout(rect_num, filled):
        return page, page + (36, 36, -36, -36), None

    with story.write_with_links(layout) as document:
        return document.tobytes(garbage=4, deflate=True)
