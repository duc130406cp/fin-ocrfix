import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo/api"))

from fin2 import llm  # noqa: E402
from fin2.contracts import BBox, Cell, Row, Table  # noqa: E402
from fin2.engine import audit, variants  # noqa: E402
from fin2.normalize import column_role, detect_separator, detect_unit, format_number, parse_number  # noqa: E402
from fin2.pipeline import statement_block  # noqa: E402
from fin2.triage import detect_section, text_kind  # noqa: E402

FIXTURE = ROOT / "demo/fixtures/bctc-mini.pdf"


@pytest.mark.parametrize("text,sep,value", [
    ("1.820.000.000", ".", 1_820_000_000),
    ("(1.820.000.000)", ".", -1_820_000_000),
    ("1,820,000", ",", 1_820_000),
    ("-", ".", 0),
    ("–1.234", ".", -1_234),
    ("12,5", ".", 13),
])
def test_parse_number(text, sep, value):
    assert parse_number(text, sep).value == value


@pytest.mark.parametrize("text", ["1.25O.000", "12.34.567", "abc", ""])
def test_parse_number_rejects_broken_amounts(text):
    assert parse_number(text) is None


def test_separator_unit_and_roles():
    assert detect_separator(["1.234.567", "(9.876)", "12"]) == "."
    assert detect_separator(["1,234,567", "9,876"]) == ","
    assert detect_unit("Đơn vị tính: triệu đồng") == ("VND", 10**6)
    assert detect_unit("VND million") == ("VND", 10**6)
    assert format_number(-1234567) == "(1.234.567)"
    assert column_role("Số cuối năm") == column_role("So cuoi nam") == "current"
    assert column_role("Năm trước") == "prior"
    assert column_role("Mã số") == "code"


def test_section_needs_title_and_codes():
    codes = "\n".join(["100", "110", "111", "112", "120"])
    assert detect_section("BẢNG CÂN ĐỐI KẾ TOÁN\n" + codes) == "B01"
    assert detect_section("BẢNG CÂN ĐỐI KẾ TOÁN được trình bày ở trang sau") == "other"
    assert detect_section("Mẫu số B03-DN\n" + codes) == "B03"
    assert detect_section("THUYẾT MINH BÁO CÁO TÀI CHÍNH") == "B09"
    assert detect_section("MỤC LỤC\nBẢNG CÂN ĐỐI KẾ TOÁN\n" + codes) == "other"


def test_stray_codes_on_note_pages_do_not_make_a_statement():
    from fin2.contracts import Row, Table
    from fin2.pipeline import infer_section

    def table(codes, labels=None):
        labels = labels or ["dòng"] * len(codes)
        return Table(table_id="t", section="other", columns=["Chỉ tiêu", "Mã số"], column_roles=["label", "code"],
                     rows=[Row(row_index=i, code=c, label=label, cells=[]) for i, (c, label) in
                           enumerate(zip(codes, labels))])

    prose = table(["30", "570", "42", "68"])
    assert infer_section(prose, "B09") == "B09"
    assert infer_section(prose, "B02") == "B02"
    balance = table(["100", "110", "111", "112", "120", "130", "131"])
    assert infer_section(balance, "B09") == "B01"
    assert infer_section(table(["411", "411a", "411b", "412", "413"]), "B09") == "B01"
    contents = table(["01", "04", "09", "11"], ["Thông tin chung", "Báo cáo kiểm toán", "Báo cáo kết quả",
                                                "Báo cáo lưu chuyển tiền tệ"])
    assert infer_section(contents, "other") == "other"
    assert text_kind("Tæng tµi s¶n ng¾n h¹n cña c«ng ty " * 3) == "broken_font"
    assert text_kind("Tổng tài sản ngắn hạn của công ty " * 3) is None


def test_statement_block_keeps_longest_run():
    assert statement_block([3, 91, 144, 145, 147, 149, 151, 160]) == [144, 145, 147, 149, 151]


def table(rows, section="B01", scale=1):
    out = []
    for index, (code, current, prior) in enumerate(rows):
        cells = [Cell(cell_id=f"t-r{index}-c1", col_index=1, text=code, corrected_text=code, source_engine="x")]
        for col, value in ((3, current), (4, prior)):
            if value is not None:
                text = format_number(value)
                cells.append(Cell(cell_id=f"t-r{index}-c{col}", col_index=col, text=text, corrected_text=text,
                                  numeric_value=value, bbox=BBox(x=0, y=index, width=1, height=1),
                                  source_engine="x"))
        out.append(Row(row_index=index, code=code, cells=cells))
    return Table(table_id="t", section=section, unit_scale=scale, columns=["", "", "", "Số cuối năm", "Số đầu năm"],
                 column_roles=["label", "code", "note", "current", "prior"], rows=out)


B01_ROWS = [("100", 300, 200), ("110", 180, 120), ("111", 80, 70), ("112", 100, 50), ("120", 120, 80),
            ("270", 500, 400), ("200", 200, 200), ("300", 100, 100), ("400", 400, 300), ("440", 500, 400)]


def test_engine_passes_balanced_sheet():
    result = audit("d", [(1, table(B01_ROWS))])
    assert result.audit_score.total > 0
    assert result.audit_score.passed == result.audit_score.total


def test_solver_unique_repair_and_three_equations():
    rows = [("100", 3_150_000, None), ("110", 1_820_000, None), ("111", 820_000, None), ("112", 1_000_000, None),
            ("120", 330_000, None), ("130", 1_000_000, None)]
    rows[1] = ("110", 1_320_000, None)
    result = audit("d", [(1, table(rows))])
    bad = [e for e in result.equations if e.status != "pass"]
    assert {e.id for e in bad} == {"eq-b01-100-current", "eq-b01-110-current"}
    assert all(e.suggestion and e.suggestion.proposed_value == 1_820_000 for e in bad)
    assert any(h.level == "error_red" for h in result.highlights)


def test_solver_marks_ambiguous_instead_of_guessing():
    rows = [("110", 1_000_000, None), ("111", 300_000, None), ("112", 200_000, None)]
    (equation,) = audit("d", [(1, table(rows))]).equations
    assert equation.status == "ambiguous" and equation.candidates == 2
    assert equation.suggestion is None


def test_low_confidence_breaks_ties():
    tbl = table([("110", 1_820_000, None), ("111", 320_000, None), ("112", 1_000_000, None)])
    for index, conf in enumerate((99.0, 35.0, 99.0)):
        tbl.rows[index].cells[1].ocr_conf = conf
    (equation,) = audit("d", [(1, tbl)]).equations
    assert equation.suggestion is not None and equation.suggestion.cell_id == "t-r1-c3"
    assert equation.suggestion.proposed_value == 820_000


def test_a_dash_read_as_a_small_number_is_blamed_instead_of_a_correct_amount():
    rows = [("210", 1_000_000_005, None), ("211", 3, None), ("215", 400_000_000, None), ("216", 600_000_005, None)]
    (equation,) = audit("d", [(1, table(rows))]).equations
    assert equation.status == "fail" and equation.suggestion is not None
    assert equation.suggestion.cell_id == "t-r1-c3" and equation.suggestion.proposed_value == 0


def test_variants_cover_ocr_error_families():
    cell = Cell(cell_id="x", col_index=3, text="", corrected_text="", source_engine="x")
    values = dict(variants(cell, 1_320))
    assert 1_820 in values and -1_320 in values and 1_320_000 in values


def test_b02_signed_convention_and_deferred_tax_sign():
    rows = [("01", 1000, None), ("02", -100, None), ("10", 900, None), ("11", -500, None), ("20", 400, None),
            ("30", 400, None), ("50", 400, None), ("51", -80, None), ("52", -5, None), ("60", 325, None)]
    result = audit("d", [(1, table(rows, section="B02"))])
    assert result.audit_score.passed == result.audit_score.total


def test_llm_formulas_are_kept_only_when_python_confirms():
    tbl = table([("a", 10, 20), ("b", 5, 7), ("c", 15, 27)], section="B09")
    good = {"t": [{"total_row": 2, "terms": [{"row": 0, "sign": 1}, {"row": 1, "sign": 1}]}]}
    wrong = {"t": [{"total_row": 0, "terms": [{"row": 1, "sign": 1}]}]}
    assert audit("d", [(1, tbl)], formulas=good).audit_score.passed == 2
    assert audit("d", [(1, tbl)], formulas=wrong).audit_score.total == 0


def test_llm_cache_serves_offline(tmp_path):
    client = llm.LLMClient(model="m", api_key="", cache_dir=tmp_path, offline=True)
    payload = {"system": "s", "user": "u", "schema": {"type": "object"}, "temperature": 0}
    digest = client.key(payload)
    path = tmp_path / digest[:2] / f"{digest}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"output": {"ok": True}}), encoding="utf-8")
    assert client.complete_json("s", "u", {"type": "object"}, "n") == {"ok": True}
    with pytest.raises(llm.LLMUnavailable):
        client.complete_json("s", "other", {"type": "object"}, "n")


def test_api_upload_parse_audit_and_edit(tmp_path, monkeypatch):
    pytest.importorskip("pymupdf")
    from fastapi.testclient import TestClient

    import app as api
    from fin2.sessions import DocumentStore

    monkeypatch.setattr(api, "store", DocumentStore(tmp_path))
    client = TestClient(api.app)
    session = client.post("/api/document/upload", files={"file": ("bctc.pdf", FIXTURE.read_bytes())}).json()
    doc = session["document_id"]
    assert [p["detected_section"] for p in session["pages"]] == ["B01", "B02"]
    assert client.get(f"/api/document/{doc}/page/1/thumb").headers["content-type"] == "image/png"
    for page in (1, 2):
        assert client.post(f"/api/document/{doc}/page/{page}/parse", json={}).status_code == 200
    score = client.post(f"/api/document/{doc}/audit", json={}).json()["audit_score"]
    assert score["passed"] == score["total"] == 28
    parse = client.post(f"/api/document/{doc}/page/1/parse", json={}).json()
    cell = next(c for r in parse["tables"][0]["rows"] if r["code"] == "110" for c in r["cells"] if c["col_index"] == 3)
    edited = client.post(f"/api/document/{doc}/cells", json={"edits": [{"cell_id": cell["cell_id"],
                                                                         "text": "1.320.000.000"}]}).json()
    suggestions = {e["suggestion"]["proposed_text"] for e in edited["equations"] if e["suggestion"]}
    assert suggestions == {"1.820.000.000"}
    assert client.post(f"/api/document/{doc}/cells", json={"edits": [{"cell_id": cell["cell_id"],
                                                                      "text": "abc"}]}).status_code == 422
    def saved_cell():
        page = client.post(f"/api/document/{doc}/page/1/parse", json={}).json()
        return next(c for r in page["tables"][0]["rows"] for c in r["cells"] if c["cell_id"] == cell["cell_id"])

    def edit(text, source="manual"):
        return client.post(f"/api/document/{doc}/cells", json={"edits": [
            {"cell_id": cell["cell_id"], "text": text, "source": source}]}).json()["audit_score"]["passed"]

    # The first value is remembered through several edits, and putting it back clears the edit
    assert (saved_cell()["before_edit"], saved_cell()["edited_by"]) == ("1.820.000.000", "manual")
    edit("1.420.000.000", "suggestion")
    assert (saved_cell()["before_edit"], saved_cell()["edited_by"]) == ("1.820.000.000", "suggestion")
    assert edit("1.820.000.000") == 28
    assert saved_cell() == cell
    edit("1.320.000.000")
    client.post(f"/api/document/{doc}/page/1/parse", json={"engine": "pdf-text", "lang": "en"})
    assert client.post(f"/api/document/{doc}/page/1/parse", json={}).status_code == 200
    assert client.post(f"/api/document/{doc}/audit", json={}).json()["audit_score"]["passed"] < 28
    client.post("/api/document/upload", files={"file": ("bctc.pdf", FIXTURE.read_bytes())})
    for page in (1, 2):
        client.post(f"/api/document/{doc}/page/{page}/parse", json={})
    assert client.post(f"/api/document/{doc}/audit", json={}).json()["audit_score"]["passed"] == 28
    assert client.get("/api/document/doc_missing").status_code == 404
    assert client.post("/api/document/upload", files={"file": ("x.pdf", b"")}).status_code == 415


def test_api_edits_names_lines_and_numbers_missing_from_the_table(tmp_path, monkeypatch):
    pytest.importorskip("pymupdf")
    from fastapi.testclient import TestClient

    import app as api
    from fin2.sessions import DocumentStore

    store = DocumentStore(tmp_path)
    monkeypatch.setattr(api, "store", store)
    client = TestClient(api.app)
    doc = client.post("/api/document/upload", files={"file": ("bctc.pdf", FIXTURE.read_bytes())}).json()["document_id"]
    first = client.post(f"/api/document/{doc}/page/1/parse", json={}).json()
    row = next(r for r in first["tables"][0]["rows"] if r["code"] == "111")
    name, amount = (next(c for c in row["cells"] if c["col_index"] == k) for k in (0, 3))
    line = first["prose_lines"][0]

    def edit(item_id, text, status=200):
        response = client.post(f"/api/document/{doc}/cells", json={"edits": [{"cell_id": item_id, "text": text}]})
        assert response.status_code == status
        return response.json()

    def page():
        return client.post(f"/api/document/{doc}/page/1/parse", json={}).json()

    def row_now():
        return next(r for r in page()["tables"][0]["rows"] if r["code"] == "111")

    # A row name and a line of text take any words, and the name also changes in the row used by the exports
    edit(name["cell_id"], "Tên gõ tay")
    edit(line["id"], "Dòng gõ tay")
    assert row_now()["label"] == "Tên gõ tay"
    assert "Tên gõ tay" in client.get(f"/api/document/{doc}/report.html").text
    assert (page()["prose_lines"][0]["corrected_text"], page()["prose_lines"][0]["before_edit"]) == \
        ("Dòng gõ tay", line["corrected_text"])
    edit(name["cell_id"], name["corrected_text"])
    edit(line["id"], line["corrected_text"])
    assert page() == first

    # OCR left the number out: the equation says where the gap is, and the number can be typed in
    def leave_out(parse):
        for r in parse.tables[0].rows:
            r.cells = [c for c in r.cells if c.cell_id != amount["cell_id"]]
        return parse.page == 1

    store.edit_cells(doc, leave_out)
    failing = [e for e in client.post(f"/api/document/{doc}/audit", json={}).json()["equations"] if e["status"] == "fail"]
    assert any("Ô đang trống: mã 111" in e["reasoning_trace"] for e in failing)
    edit(amount["cell_id"], "abc", 422)
    edit(amount["cell_id"].rsplit("-c", 1)[0] + "-c9", "5", 422)
    audited = edit(amount["cell_id"], amount["text"])
    assert audited["audit_score"]["fail_count"] == 0
    typed = next(c for c in row_now()["cells"] if c["cell_id"] == amount["cell_id"])
    assert (typed["numeric_value"], typed["before_edit"], typed["text"]) == (amount["numeric_value"], "", "")
    assert abs(typed["bbox"]["x"] + typed["bbox"]["width"] - amount["bbox"]["x"] - amount["bbox"]["width"]) < 5
    assert abs(typed["bbox"]["y"] - amount["bbox"]["y"]) < 5
    edit(amount["cell_id"], "")
    assert all(c["cell_id"] != amount["cell_id"] for c in row_now()["cells"])


def test_merge_numbers_keeps_paddle_digits_and_vietocr_letters():
    from fin2.service import merge_numbers

    assert merge_numbers("Thuyết minh số 9,3 tại ngày", "Thuyt minh s 9.3 ti ngày") == "Thuyết minh số 9.3 tại ngày"
    assert merge_numbers("khoảng 217,86 tỷ đồng, Năm 1996", "khong 217,86 t đòng.") == "khoảng 217,86 tỷ đồng, Năm 1996"
    assert merge_numbers("Doanh thu thuần", "Doanh thu thun") == "Doanh thu thuần"


def test_merge_numbers_keeps_numbers_without_paddle_evidence():
    from fin2.service import merge_numbers

    assert merge_numbers("Tong doanh thu 100 dong va 2024", "7 Tong doanh thu dong va 2024") == \
        "Tong doanh thu 100 dong va 2024"
    assert merge_numbers("Tong 5 gia tri A100 la dong", "Tong 5 gia tri A la dong") == "Tong 5 gia tri A100 la dong"
    assert merge_numbers("Nam 2024", "Nam") == "Nam 2024"
    assert merge_numbers("Nam 2024 doanh thu 100", "Nam 2024 doanh thu") == "Nam 2024 doanh thu 100"
    assert merge_numbers("Tong doanh thu 5 dong va 2024", "7 Tong doanh thu dong va 2024") == \
        "Tong doanh thu 5 dong va 2024"


def test_merge_numbers_aligns_in_order_and_joins_split_paddle_digits():
    from fin2.service import merge_numbers

    vietocr = "Tại ngày 31 tháng 12 năm 2024, tổng số nợ gốc vay là 61.566 tỷ"
    paddle = "Tai ngay 3 1 thang 12 nam 2024, tong so no goc vay la 61.566 ty 31"
    assert merge_numbers(vietocr, paddle) == vietocr
    assert (merge_numbers("kết thúc ngày 31/12/2023 và 31/12/2024", "ket thuc ngay 31/12/2023 va 31/12/2024 7")
            == "kết thúc ngày 31/12/2023 và 31/12/2024")
    assert merge_numbers("Doanh thu 1.234 và 999 khác", "Doanh thu 1,234") == "Doanh thu 1,234 và 999 khác"
    assert merge_numbers("Ngày 31 tháng 12 năm 2024", "Ngay 3 1 thang 12 nam") == "Ngày 31 tháng 12 năm 2024"
    assert merge_numbers("Tong 12.345 dong", "Tong 12.346 dong") == "Tong 12.346 dong"
    assert merge_numbers("Doanhthu banhang 10 12.345", "Doanh thu ban hang 10 12.346") == "Doanhthu banhang 10 12.346"
    assert merge_numbers("Tổng 12.345 và 6.789 đồng", "Tong 12.346 va 6.789 dong") == "Tổng 12.346 và 6.789 đồng"
    assert merge_numbers("Mục 5 gồm 7 khoản và 9 dòng", "Muc 5 gom khoan va 9 dong") == "Mục 5 gồm 7 khoản và 9 dòng"


def test_ocr_eval_explain_discrepancy_and_scan_eval_guard(tmp_path):
    from fin2.ocr_eval import explain_discrepancy, main, score_predictions

    rows = [
        {"id": "a", "target": "Tổng tài sản 100", "ocr": "Tông tai san 100", "has_number": True},
        {"id": "b", "target": "MẪU SỐ B02 - DN", "ocr": "MAU SO B02 - DN", "has_number": True},
    ]
    page_preds = ["Tổng tài sản 100", "MẪU SỐ B02 - DN"]
    crop_preds = ["Xã Tổng tài sản 100", ""]
    disc = explain_discrepancy(rows, page_preds, crop_preds)
    assert disc["empty_crop_lines"] == 1
    assert disc["empty_page_lines"] == 0
    assert disc["attribution"]["missed_detection_empty_crops"]["extra_edits"] == len("MẪU SỐ B02 - DN")
    assert disc["attribution"]["crop_edge_hallucination_bleed"]["lines"] == 1
    scored = score_predictions(page_preds, rows, "vi")
    assert scored["cer"] == 0.0 and scored["num_acc_token"] == 1.0 and scored["num_acc_line"] == 1.0
    with pytest.raises(SystemExit):
        main(["--labels", str(tmp_path / "scan_eval_vi.jsonl")])


def test_byt5_decision_b_evaluate_slice_preserves_numbers():
    from fin2.byt5_decision_b import evaluate_slice

    def fake_runner(model, sources, lang, save_scores=False):
        return ["Tổng tài sản năm 2024 là 999 tỷ đồng", "Giữ nguyên dòng sạch"]

    res = evaluate_slice(
        "dev",
        ["Tông tai san năm 2O24 là 100 tỷ đồng", "Giữ nguyên dòng sạch"],
        ["Tổng tài sản năm 2024 là 100 tỷ đồng", "Giữ nguyên dòng sạch"],
        "vi",
        batch_runner=fake_runner,
    )
    assert res["byt5_guarded"]["value_change_introduced"] == 0
    assert res["byt5_raw"]["value_change_introduced"] >= 1
    assert res["byt5_guarded"]["cer"] < res["ocr"]["cer"]
    assert res["byt5_guarded"]["changed_rate"] == 0.5


def test_ocr_eval_resumes_from_per_engine_checkpoints(tmp_path, monkeypatch):
    import json

    from fin2 import ocr_eval

    labels = tmp_path / "scan_app_x.jsonl"
    labels.write_text(json.dumps({"id": "a", "target": "Tổng 100", "page": 1}) + "\n", encoding="utf-8")
    crops = tmp_path / "crops.jsonl"
    crops.write_text(json.dumps({"id": "a", "pair": "p", "bbox": [0, 0, 1, 1]}) + "\n", encoding="utf-8")
    calls = []

    def fake_crops(rows, engines, **_):
        calls.append(engines)
        return {e: ["Tổng 100"] for e in engines}, {e: 0.1 for e in engines}, {}

    monkeypatch.setattr(ocr_eval, "evaluate_crops", fake_crops)
    args = dict(crops_path=crops, engines=("tesseract", "rapidocr"), modes=("crop",),
                partial_dir=tmp_path / "partial")
    first, _ = ocr_eval.run_benchmark(labels, **args)
    second, _ = ocr_eval.run_benchmark(labels, **args)
    assert calls == [("tesseract",), ("rapidocr",)]
    assert first == second
    assert sorted(p.name for p in (tmp_path / "partial").iterdir()) == ["crop-rapidocr.json",
                                                                       "crop-tesseract.json"]


def statement_words(lines):
    from fin2.tables import Word

    words = []
    for y, code, label, note, current, prior in lines:
        if code:
            words.append(Word(code, 362, y - 20, 90, 40, None))
        x = 500
        for token in label.split():
            words.append(Word(token, x, y - 20, 20 * len(token), 40, None))
            x += 20 * len(token) + 25
        for text, right in ((note, 1320), (current, 1772), (prior, 2186)):
            if text:
                words.append(Word(text, right - 18 * len(text), y - 20, 18 * len(text), 40, None))
    return words


def parse_statement(lines, page_text="BẢNG CÂN ĐỐI KẾ TOÁN\n100\n110\n111\n112\n120"):
    from fin2.pipeline import parse_words

    return parse_words("doc", 7, statement_words(lines), width=2480, height=3508, kind="scan", engine="ocr",
                       builder="borderless", page_text=page_text)


def test_wrapped_label_keeps_the_amounts_of_its_second_line():
    from fin2.engine import audit as run_audit

    lines = [
        (717, "100", "A. TÀI SẢN NGẮN HẠN", None, "1.406.664.056.957", "1.450.368.646.470"),
        (814, "110", "1. Tiền và các khoản", None, None, None),
        (860, None, "tương đương tiền", "5", "1.406.664.056.957", "1.450.368.646.470"),
        (910, "111", "1. Tiền", None, "172.694.601.477", "186.908.731.279"),
        (958, "112", "2. Các khoản tương đương tiền", None, "1.233.969.455.480", "1.263.459.915.191"),
    ]
    result = parse_statement(lines)
    rows = {row.code: row for row in result.tables[0].rows}
    assert rows["110"].label == "1. Tiền và các khoản tương đương tiền"
    assert [c.numeric_value for c in rows["110"].cells if c.numeric_value] == [1406664056957, 1450368646470]
    report = run_audit("doc", [(7, result.tables[0])])
    assert {e.id: e.status for e in report.equations}["eq-b01-110-current"] == "pass"



def test_note_reference_read_into_the_label_goes_to_the_note_cell():
    lines = [(717, "100", "A. TÀI SẢN NGẮN HẠN", None, "500.000", "400.000"),
             (765, "110", "Phải thu dài hạn khác 8(b)", None, "300.000", "200.000"),
             (813, "120", "Vay ngắn hạn", None, "200.000", "200.000"),
             (861, "130", "Tiền", None, "1.000", "2.000")]
    rows = {row.code: row for row in parse_statement(lines).tables[0].rows}
    assert rows["110"].label == "Phải thu dài hạn khác"
    assert [c.text for c in rows["110"].cells if c.col_index == 2] == ["8(b)"]
    assert rows["120"].label == "Vay ngắn hạn"


def test_wrapped_label_merge_stops_at_subtotals_items_and_gaps():
    base = [(717, "100", "A. TÀI SẢN NGẮN HẠN", None, "500.000", "400.000"),
            (910, "111", "1. Tiền", None, "300.000", "200.000"),
            (958, "112", "2. Các khoản tương đương tiền", None, "200.000", "200.000")]

    def amounts(extra):
        rows = {row.code: row for row in parse_statement(sorted(base + extra)).tables[0].rows}
        return [c.numeric_value for c in rows["110"].cells if c.numeric_value]

    assert amounts([(814, "110", "1. Tiền và các khoản", None, None, None),
                    (860, None, "Tổng cộng", None, "500.000", "400.000")]) == []
    assert amounts([(814, "110", "1. Tiền và các khoản", None, None, None),
                    (860, None, "2. Khoản khác", None, "500.000", "400.000")]) == []
    assert amounts([(760, "110", "1. Tiền và các khoản", None, None, None),
                    (860, None, "tương đương tiền", None, "500.000", "400.000")]) == []
    assert amounts([(814, "110", "1. Tiền và các khoản", None, None, None),
                    (860, None, "a)Khoản khác", None, "500.000", "400.000")]) == []
    assert amounts([(770, "110", "1. Tiền và các khoản", None, None, None),
                    (816, None, "tương đương tiền và", None, None, None),
                    (862, None, "khoản khác", None, "500.000", "400.000")]) == [500000, 400000]


def test_contents_and_continuation_pages():
    lines = [(717, "50", "Lưu chuyển tiền thuần trong năm", None, "500.000", "400.000"),
             (765, "60", "Tiền đầu năm", None, "300.000", "200.000"),
             (813, "61", "Ảnh hưởng tỷ giá", None, "1.000", "2.000"),
             (861, "70", "Tiền cuối năm", None, "801.000", "602.000")]
    continued = parse_statement(lines, "BÁO CÁO LƯU CHUYỂN TIỀN TỆ (tiếp theo)\nThuyết minh")
    assert {t.section for t in continued.tables} == {"B03"}
    quoted = parse_statement(lines, "Các chỉ tiêu trên Báo cáo lưu chuyển tiền tệ được trình bày\nThuyết minh")
    assert {t.section for t in quoted.tables} != {"B03"}
    from fin2.triage import page_title

    assert page_title("Xem Báo cáo lưu chuyển tiền tệ") == "other"
    assert page_title("See cash flows for details") == "other"
    assert page_title("STATEMENT OF CASH\nFLOWS (continued)") == "B03"
    assert page_title("Consolidated statement of cash flows") == "B03"
    assert page_title("Mẫu số B03-DN") == "B03"
    assert page_title("Unaudited consolidated statement of cash flows") == "B03"
    assert page_title("BÁO CÁO LƯU CHUYỂN TIỀN TỆ HỢP NHẤT (tiếp theo)") == "B03"
    assert page_title("VI. THÔNG TIN BỔ SUNG CHO CÁC KHOẢN MỤC TRÌNH BÀY TRONG BÁO CÁO KẾT\n"
                      "QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT") == "other"
    assert page_title("CÔNG TY CỔ PHẦN NAM VIỆT\nBÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH HỢP NHẤT") == "B02"
    assert page_title("CÔNG TY CỔ PHẦN NAM VIỆT BÁO CÁO LƯU CHUYỂN TIỀN TỆ HỢP NHẤT (tiếp theo)") == "B03"
    assert page_title("MẪU SỐ: B03-DN") == "B03"
    assert page_title("MẪU SỐ B03–DN/HN BÁO CÁO LƯU CHUYỂN TIỀN TỆ") == "B03"
    assert page_title("STANDALONE STATEMENT OF CASH FLOWS (continued)") == "B03"
    assert page_title("COMBINED STATEMENT OF CASH FLOWS (continued)") == "B03"
    assert page_title("37. THUYẾT MINH CHO CÁC KHOẢN MỤC TRÊN BÁO CÁO LƯU\nCHUYỂN TIỀN TỆ HỢP NHẤT") == "other"
    assert page_title("26. CÁC KHOẢN MỤC NGOÀI BẢNG CÂN ĐỐI KẾ TOÁN") == "other"
    contents = parse_statement(lines, "MỤC LỤC\nBÁO CÁO LƯU CHUYỂN TIỀN TỆ\n50\n60\n61\n70\n80")
    assert {t.section for t in contents.tables} == {"other"}


def reader(monkeypatch, texts):
    from fin2 import service

    queue = iter(texts)
    monkeypatch.setattr(service, "paddle_raw", lambda image, lang, orientation=True: [
        {"text": next(queue), "x": 0.0, "y": 0.0, "width": 10.0, "height": 10.0, "conf": 0.9}])


def test_trim_overlaps_drops_digit_repeated_from_left_box(monkeypatch):
    from PIL import Image

    from fin2.service import trim_overlaps

    reader(monkeypatch, ["52.617.900.827.385"])
    raw = [{"x": 1001.0, "y": 580.0, "width": 258.0, "height": 30.0, "conf": 1.0},
           {"x": 1242.0, "y": 578.0, "width": 285.0, "height": 32.0, "conf": 1.0}]
    out = trim_overlaps(Image.new("RGB", (1600, 700)), "vi", ["62.848.794.351.367", "752.617.900.827.385"], raw)
    assert [t for t, _ in out] == ["62.848.794.351.367", "52.617.900.827.385"]
    assert out[1][1]["x"] == 1259.0


def test_trim_overlaps_keeps_the_number_when_the_re_read_disagrees(monkeypatch):
    from PIL import Image

    from fin2.service import trim_overlaps

    reader(monkeypatch, ["567.890"])
    box = {"y": 10.0, "height": 30.0, "conf": 0.9}
    raw = [{**box, "x": 0.0, "width": 70.0}, {**box, "x": 60.0, "width": 70.0}]
    assert trim_overlaps(Image.new("RGB", (200, 50)), "vi", ["123.455", "567.890"], raw)[1][0] == "567.890"


def test_trim_overlaps_keeps_text_and_separate_numbers(monkeypatch):
    from PIL import Image

    from fin2.service import trim_overlaps

    reader(monkeypatch, [])
    image = Image.new("RGB", (400, 50))
    box = {"y": 10.0, "height": 30.0, "conf": 0.9}
    raw = [{**box, "x": 0.0, "width": 200.0}, {**box, "x": 190.0, "width": 150.0}]
    assert trim_overlaps(image, "vi", ["Doanh thu 7", "7 tỷ đồng"], raw)[1][0] == "7 tỷ đồng"
    assert trim_overlaps(image, "vi", ["1.234", "567.890"], raw)[1][0] == "567.890"
    far = [{**box, "x": 0.0, "width": 100.0}, {**box, "x": 150.0, "width": 100.0}]
    assert trim_overlaps(image, "vi", ["123", "345"], far)[1][0] == "345"


def test_drop_stamp_clears_red_ink_and_keeps_black_and_dark_text():
    from PIL import Image

    from fin2.service import drop_stamp

    image = Image.new("RGB", (3, 1))
    image.putpixel((0, 0), (200, 40, 50))
    image.putpixel((1, 0), (20, 20, 20))
    image.putpixel((2, 0), (90, 20, 25))
    out = drop_stamp(image)
    assert [out.getpixel((x, 0)) for x in range(3)] == [(255, 255, 255), (20, 20, 20), (90, 20, 25)]


def test_unify_separators_fixes_a_number_read_with_mixed_separators():
    from fin2.service import unify_separators
    from fin2.tables import Word

    words = [Word(t, 0, 0, 1, 1) for t in ("190.125.532.153", "81,631.536,906", "855.084.674.254", "Năm 2024,")]
    assert [w.text for w in unify_separators(words)] == ["190.125.532.153", "81.631.536.906", "855.084.674.254",
                                                         "Năm 2024,"]


def test_split_tall_boxes_splits_a_box_two_lines_high(monkeypatch):
    from PIL import Image

    from fin2 import service

    def box(text, x, y, h=30.0, w=100.0):
        return {"text": text, "x": x, "y": y, "width": w, "height": h, "conf": 1.0}

    raw = [box("3132", 10.0, 100.0, h=64.0, w=40.0), box("1", 300.0, 100.0, h=64.0, w=20.0)]
    raw += [box(f"Chỉ tiêu {i}", 80.0, 100.0 + 34 * i) for i in range(2)]
    raw += [box("1.000", 400.0, 100.0 + 34 * i) for i in range(2)]
    reader(monkeypatch, ["31", "32"])
    out = service.split_tall_boxes(Image.new("RGB", (600, 400), "white"), "vi", raw)
    assert [w["text"] for w in out if w["x"] == 10.0] == ["31", "32"]
    assert [w["text"] for w in out if w["x"] == 300.0] == ["1"]


def test_a_bracketed_note_reference_is_not_joined_to_the_label():
    from fin2.tables import NOTE, Word, segments

    line = [Word("Vay", 0, 0, 40, 20), Word("ngắn", 45, 0, 50, 20), Word("hạn", 100, 0, 40, 20),
            Word("19(a)", 150, 0, 50, 20), Word("8.549.901.782.085", 400, 0, 200, 20)]
    assert [w.text for w in segments(line)] == ["Vay ngắn hạn", "19(a)", "8.549.901.782.085"]
    assert NOTE.match("19(a)") and NOTE.match("5b") and not NOTE.match("Vay")


def code_page():
    def box(text, x, y, h=30.0, w=100.0):
        return {"text": text, "x": x, "y": y, "width": w, "height": h, "conf": 1.0}

    raw = [box("21223 242526", 10.0, 100.0, h=200.0, w=40.0)]
    raw += [box(f"Chỉ tiêu {i}", 80.0, 100.0 + 34 * i) for i in range(6)]
    raw += [box("1.000", 400.0, 100.0 + 34 * i) for i in range(6)]
    return raw


def test_split_tall_boxes_reads_a_merged_code_column_line_by_line(monkeypatch):
    from PIL import Image

    from fin2 import service

    reader(monkeypatch, ["21", "22", "23", "24", "25", "26"])
    out = service.split_tall_boxes(Image.new("RGB", (600, 400), "white"), "vi", code_page())
    assert [w["text"] for w in out if w["x"] == 10.0] == ["21", "22", "23", "24", "25", "26"]
    assert all(w["height"] < 40 and w["conf"] == 0.9 for w in out if w["x"] == 10.0)


def test_split_tall_boxes_keeps_the_box_when_a_row_is_missing_or_garbled(monkeypatch):
    from PIL import Image

    from fin2 import service

    image = Image.new("RGB", (600, 400), "white")
    for texts in (["21", "22", "", "24", "25", "26"], ["21", "22", "??", "24", "25", "26"],
                  ["21", "22", "23", "22", "25", "26"]):
        reader(monkeypatch, texts)
        out = service.split_tall_boxes(image, "vi", code_page())
        assert [w["text"] for w in out if w["x"] == 10.0] == ["21223 242526"]


def test_split_tall_boxes_ignores_a_separate_table_far_to_the_right(monkeypatch):
    from PIL import Image

    from fin2 import service

    raw = code_page() + [{"text": "9", "x": 1500.0, "y": 117.0 + 34 * i, "width": 50.0, "height": 30.0, "conf": 1.0}
                         for i in range(5)]
    reader(monkeypatch, ["21", "22", "23", "24", "25", "26"])
    out = service.split_tall_boxes(Image.new("RGB", (2000, 400), "white"), "vi", raw)
    assert [w["text"] for w in out if w["x"] == 10.0] == ["21", "22", "23", "24", "25", "26"]
