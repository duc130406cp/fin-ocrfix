import hashlib
import http.client
import io
import re
import sys
from pathlib import Path
from unittest.mock import patch

import pymupdf
import pytest
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo/api"))

from fin2.contracts import AuditResult, AuditScore, Cell, Equation, PageParseResult, Row, Suggestion, Table
from fin2.export import STATUS_COLORS, build_report_html, build_report_pdf, build_workbook
from fin2.sessions import DocumentStore


@pytest.fixture
def audited_document():
    rows = []
    for index, (code, label, value) in enumerate([
        ("110", "Tài sản ngắn hạn", 70),
        ("120", "Tài sản dài hạn", 30),
        ("100", "Tổng tài sản", 110),
    ]):
        rows.append(Row(row_index=index, code=code, label=label, cells=[
            Cell(cell_id=f"t-r{index}-c0", col_index=0, text=label, corrected_text=label, source_engine="test"),
            Cell(cell_id=f"t-r{index}-c1", col_index=1, text=code, corrected_text=code,
                 numeric_value=int(code), source_engine="test"),
            Cell(cell_id=f"t-r{index}-c2", col_index=2, text="7O" if index == 0 else str(value),
                 corrected_text=str(value), numeric_value=value, source_engine="test"),
        ]))
    table = Table(table_id="t", section="B01", unit="VND", unit_scale=1000,
                  columns=["Chỉ tiêu", "Mã số", "Số cuối năm"], column_roles=["label", "code", "current"],
                  rows=rows)
    parse = PageParseResult(document_id="doc_test", page=6, kind="digital", section="B01", width=600,
                            height=800, engine="pdf-text", tables=[table], prose_lines=[])
    equation = Equation(id="eq-100", page=6, table_id="t", column="current", formula="100 == 110 + 120",
                        lhs=110, rhs=100, delta=10, status="fail",
                        involved_cells=["t-r2-c2", "t-r0-c2", "t-r1-c2"],
                        reasoning_trace="Tổng tài sản lệch < 20 & cần đối chiếu.",
                        suggestion=Suggestion(cell_id="t-r2-c2", current_text="110", proposed_value=100,
                                              proposed_text="100", rule="Đối chiếu <bản gốc>", unique=True))
    audit = AuditResult(document_id="doc_test", mode="local",
                        audit_score=AuditScore(passed=0, total=1, pass_rate=0, ambiguous_count=0, fail_count=1),
                        equations=[equation], highlights=[], findings=[{"message": "Kiểm tra <tài sản>"}],
                        llm_usage={"calls": 1, "model": "<mô hình>"})
    return parse, audit


def test_workbook_numbers_formulas_comments_and_unique_sheets(audited_document):
    parse, audit = audited_document
    duplicate = parse.tables[0].model_copy(deep=True, update={"table_id": "second"})
    for row in duplicate.rows:
        for cell in row.cells:
            cell.cell_id = "second-" + cell.cell_id
    parse.tables.append(duplicate)
    book = load_workbook(io.BytesIO(build_workbook([parse], audit)))
    assert book.sheetnames == ["Tổng hợp", "B01 tr6", "B01 tr6 (2)"]
    assert len(set(book.sheetnames)) == len(book.sheetnames)
    assert all(len(name) <= 31 for name in book.sheetnames)
    sheet = book["B01 tr6"]
    assert "VND" in sheet["A1"].value and "1000" in sheet["A1"].value
    assert [c.value for c in sheet[2]] == parse.tables[0].columns
    assert sheet["A5"].value == "Tổng tài sản"
    assert sheet["B3"].value == "110" and sheet["B3"].data_type == "s"
    assert sheet["C3"].value == 70 and sheet["C3"].data_type == "n"
    assert sheet["C4"].value == 30 and sheet["C4"].data_type == "n"
    assert sheet["C5"].value == "=SUM(C3,C4)"
    assert sheet["C5"].data_type == "f"
    assert "OCR gốc: 110" in sheet["C5"].comment.text
    assert "7O" in sheet["C3"].comment.text
    assert all(sheet[f"C{row}"].fill.fgColor.rgb[-6:] == STATUS_COLORS["fail"] for row in (3, 4, 5))
    assert book["B01 tr6 (2)"]["C5"].value == 110
    assert book.calculation.fullCalcOnLoad
    assert any(cell.value == audit.equations[0].formula for row in book["Tổng hợp"] for cell in row)
    book.close()


@pytest.mark.parametrize("status", ["pass", "ambiguous", "skipped"])
def test_workbook_status_fills_and_formula_eligibility(audited_document, status):
    parse, audit = audited_document
    audit.equations[0].status = status
    book = load_workbook(io.BytesIO(build_workbook([parse], audit)))
    target = book["B01 tr6"]["C5"]
    if status == "skipped":
        assert target.fill.patternType is None
    else:
        assert target.fill.fgColor.rgb[-6:] == STATUS_COLORS[status]
    assert target.value == ("=SUM(C3,C4)" if status == "pass" else 110)
    book.close()


def test_workbook_failure_takes_precedence_and_external_text_stays_text(audited_document):
    parse, audit = audited_document
    audit.equations.extend([
        audit.equations[0].model_copy(update={"id": "pass", "status": "pass"}),
        audit.equations[0].model_copy(update={"id": "ambiguous", "status": "ambiguous"}),
    ])
    parse.tables[0].rows[0].label = "=1+1"
    audit.equations[0].id = "=1+1"
    book = load_workbook(io.BytesIO(build_workbook([parse], audit)))
    assert book["B01 tr6"]["A3"].value == "=1+1"
    assert book["B01 tr6"]["A3"].data_type == "s"
    assert book["B01 tr6"]["C3"].fill.fgColor.rgb[-6:] == STATUS_COLORS["fail"]
    assert all(cell.data_type == "s" for row in book["Tổng hợp"] for cell in row if cell.value == "=1+1")
    book.close()


@pytest.mark.parametrize("formula,foreign_cell", [
    ("100 == 110 - 120", False),
    ("B01.100 == B02.110", False),
    ("100 == 110 + 120", True),
])
def test_workbook_keeps_values_for_non_sum_and_cross_sheet_equations(audited_document, formula, foreign_cell):
    parse, audit = audited_document
    equation = audit.equations[0]
    equation.formula = formula
    if foreign_cell:
        equation.involved_cells.append("another-table-cell")
    book = load_workbook(io.BytesIO(build_workbook([parse], audit)))
    assert book["B01 tr6"]["C5"].value == 110
    book.close()


def test_html_is_self_contained_and_escapes_all_sections(audited_document):
    parse, audit = audited_document
    audit.equations.append(audit.equations[0].model_copy(update={"id": "ambiguous", "status": "ambiguous"}))
    audit.equations.append(audit.equations[0].model_copy(update={"id": "passed", "status": "pass"}))
    html = build_report_html([parse], audit, "Báo cáo <script>alert(1)</script>")
    assert audit.equations[0].formula in html
    assert "Tổng tài sản" in html
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "&lt; 20 &amp;" in html
    assert "&lt;bản gốc&gt;" in html and "&lt;tài sản&gt;" in html and "&lt;mô hình&gt;" in html
    assert "Phương trình nhập nhằng" in html
    assert "<details><summary>Phương trình đạt (1)</summary>" in html
    assert 'src="http' not in html and 'href="http' not in html


@pytest.mark.parametrize("system_font", [True, False])
def test_pdf_vietnamese_round_trip(audited_document, monkeypatch, system_font):
    parse, audit = audited_document
    if not system_font:
        monkeypatch.setattr("fin2.export.Path.is_file", lambda self: False)
    pdf = build_report_pdf(build_report_html([parse], audit, "Tổng tài sản"))
    assert pdf.startswith(b"%PDF")
    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        text = " ".join(" ".join(page.get_text().split()) for page in document)
        assert "Tổng tài sản" in text
        assert "100 == 110 + 120" in text


def test_export_api_cached_audit_and_local_fallback(audited_document, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import app as api

    store = DocumentStore(tmp_path)
    source = pymupdf.open()
    source.new_page()
    session = store.create(source.tobytes(), 'Tài liệu "<bản gốc>".pdf')
    source.close()
    parse, audit = audited_document
    parse.document_id = audit.document_id = session.document_id
    parse.page = 1
    store.save_parse(parse, parse.engine)
    audit.mode = "hybrid"
    store.save_audit(audit)
    monkeypatch.setattr(api, "store", store)
    client = TestClient(api.app)
    formats = [
        ("export.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", b"PK"),
        ("report.html", "text/html", b"<!DOCTYPE html>"),
        ("report.pdf", "application/pdf", b"%PDF"),
    ]
    with patch.object(api.fin2_service, "run_audit", side_effect=AssertionError("Must use cached audit")):
        for file, media_type, magic in formats:
            response = client.get(f"/api/document/{session.document_id}/{file}")
            assert response.status_code == 200, response.text if file.endswith("html") else response.status_code
            assert response.headers["content-type"].split(";")[0] == media_type
            assert response.content.startswith(magic)
            assert re.fullmatch(r'attachment; filename="[A-Za-z0-9_.-]+"', response.headers["content-disposition"])
            if file.endswith("html"):
                assert "&lt;bản gốc&gt;" in response.text and "100 == 110 + 120" in response.text
            if file.endswith("pdf"):
                with pymupdf.open(stream=response.content, filetype="pdf") as document:
                    assert "Tổng tài sản" in " ".join(" ".join(page.get_text().split()) for page in document)
    (store.path(session.document_id) / "audit.json").unlink()
    with patch.object(api.fin2_service, "run_audit", wraps=api.fin2_service.run_audit) as run:
        for file, _, _ in formats:
            assert client.get(f"/api/document/{session.document_id}/{file}").status_code == 200
        run.assert_called_once_with(store, session.document_id, mode="local")
    assert store.cached_audit(session.document_id).mode == "local"
    for file, _, _ in formats:
        assert client.get(f"/api/document/doc_missing/{file}").status_code == 404


def test_real_trial_fetches_pdfs_only_with_the_recorded_hash(tmp_path):
    from fin2 import real_trial

    data = b"%PDF-1.4 trial"
    row = {"url": "https://example.invalid/a.pdf", "sha256": hashlib.sha256(data).hexdigest()}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch.object(real_trial.urllib.request, "urlopen", return_value=Response(data)):
        assert real_trial.fetch_pdf(row, tmp_path / "ok.pdf")
    assert (tmp_path / "ok.pdf").read_bytes() == data
    with patch.object(real_trial.urllib.request, "urlopen", return_value=Response(b"other")):
        assert not real_trial.fetch_pdf(row, tmp_path / "bad.pdf")
    assert not (tmp_path / "bad.pdf").exists()
    (tmp_path / "cut.pdf").write_bytes(data[:5])
    for error in (OSError, ValueError, http.client.IncompleteRead(b"")):
        with patch.object(real_trial.urllib.request, "urlopen", side_effect=error):
            assert not real_trial.fetch_pdf(row, tmp_path / "down.pdf")
            assert not real_trial.fetch_pdf(row, tmp_path / "cut.pdf")
            assert real_trial.fetch_pdf(row, tmp_path / "ok.pdf")


def test_workbook_keeps_the_sum_when_a_total_is_also_checked_against_another_total(audited_document):
    parse, audit = audited_document
    audit.equations[0].status = "pass"
    audit.equations.append(audit.equations[0].model_copy(update={
        "id": "eq-cross", "formula": "100 == 110", "involved_cells": ["t-r2-c2", "t-r0-c2"]}))
    book = load_workbook(io.BytesIO(build_workbook([parse], audit)))
    assert book["B01 tr6"]["C5"].value == "=SUM(C3,C4)"
    book.close()
