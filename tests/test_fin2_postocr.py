import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin2 import postocr  # noqa: E402
from fin2.contracts import BBox, Cell, PageParseResult, ProseLine, Row, Table  # noqa: E402


def _page(prose, cells):
    table = Table(table_id="p1-t1", section="B01", columns=["Chỉ tiêu", "Mã số", "TM", "Cuối năm"],
                  column_roles=["label", "code", "note", "current"],
                  rows=[Row(row_index=0, code="110", label=cells[0].text, cells=cells)])
    lines = [ProseLine(id=f"p1-l{i}", text=t, corrected_text=t, ocr_conf=c,
                       bbox=BBox(x=0, y=10 * i, width=100, height=8)) for i, (t, c) in enumerate(prose)]
    return PageParseResult(document_id="doc", page=1, kind="scan", section="B01", width=100, height=100,
                           engine="pp-ocrv5", tables=[table], prose_lines=lines)


def test_selection_skips_confident_numeric_and_short_lines():
    assert postocr.needs_correction("Tong tai san ngan han", 99.0, "vi")
    assert postocr.needs_correction("Tổng tài sản ngắn hạn", 70.0, "vi")
    assert not postocr.needs_correction("Tổng tài sản ngắn hạn", 99.0, "vi")
    assert not postocr.needs_correction("1.820.000.000", 10.0, "vi")
    assert not postocr.needs_correction("Total current assets", 99.0, "en")
    assert not postocr.needs_correction("Đơn vị tính", None, "vi")


def test_apply_corrects_only_selected_text_and_keeps_numbers():
    seen = []

    def runner(model, lines, lang):
        seen.extend(lines)
        return [line.replace("Tông tai san", "Tổng tài sản").replace("100", "900") for line in lines]

    cells = [
        Cell(cell_id="c0", col_index=0, text="Tông tai san ngan han", corrected_text="Tông tai san ngan han",
             ocr_conf=60.0, source_engine="pp-ocrv5"),
        Cell(cell_id="c3", col_index=3, text="1.820.000.000", corrected_text="1.820.000.000",
             numeric_value=1_820_000_000, ocr_conf=40.0, source_engine="pp-ocrv5"),
    ]
    page = _page([("Tông tai san năm nay là 100 tỷ đồng", 50.0), ("Báo cáo đã được kiểm toán", 98.0)], cells)
    out = postocr.apply(page, "vi", runner=runner)
    assert seen == ["Tông tai san năm nay là 100 tỷ đồng", "Tông tai san ngan han"]
    fixed = out.prose_lines[0]
    assert fixed.corrected_text.startswith("Tổng tài sản") and "100" in fixed.corrected_text
    assert fixed.text == "Tông tai san năm nay là 100 tỷ đồng" and fixed.edits
    assert out.prose_lines[1].corrected_text == "Báo cáo đã được kiểm toán"
    assert out.tables[0].rows[0].label == out.tables[0].rows[0].cells[0].corrected_text
    assert out.tables[0].rows[0].cells[1].corrected_text == "1.820.000.000"


def test_apply_without_targets_does_not_load_model():
    def runner(*_args, **_kwargs):
        raise AssertionError("model should not run")

    page = _page([("Báo cáo đã được kiểm toán", 99.0)],
                 [Cell(cell_id="c0", col_index=0, text="Tiền", corrected_text="Tiền", ocr_conf=99.0,
                       source_engine="pp-ocrv5")])
    assert postocr.apply(page, "vi", runner=runner).prose_lines[0].corrected_text == "Báo cáo đã được kiểm toán"



def test_post_ocr_parses_are_cached_per_model(tmp_path):
    import pymupdf

    from fin2 import postocr, service
    from fin2.sessions import DocumentStore, SessionError

    store = DocumentStore(tmp_path)
    source = pymupdf.open()
    source.new_page()
    session = store.create(source.tobytes(), "scan.pdf")
    source.close()
    keys = []

    def cached(document_id, page, key):
        keys.append(key)
        raise SessionError("stop")

    store.cached_parse = cached
    with pytest.raises(SessionError):
        service.parse_page(store, session.document_id, 1, engine="rapidocr", post_ocr=True)
    assert keys == [f"rapidocr+{postocr.MODEL_LABEL}"] and postocr.MODEL_LABEL == "byt5-base-ocr"
