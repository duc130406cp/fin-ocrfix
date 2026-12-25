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
    assert keys == [f"vi.rapidocr+{postocr.MODEL_LABEL}"] and postocr.MODEL_LABEL == "byt5-base-ocr"
    with pytest.raises(SessionError):
        service.parse_page(store, session.document_id, 1, engine="rapidocr", post_ocr=True, model="qwen-0.8b")
    assert keys[-1] == "vi.rapidocr+qwen-0.8b"
    with pytest.raises(SessionError):
        service.parse_page(store, session.document_id, 1, lang="en", engine="rapidocr", post_ocr=True)
    assert keys[-1] == f"en.rapidocr+{postocr.MODEL_LABEL}"
    with pytest.raises(SessionError, match="không hỗ trợ"):
        service.parse_page(store, session.document_id, 1, engine="rapidocr", post_ocr=True, model="coedit")


def test_selected_model_runs_on_uncertain_lines():
    from fin2 import postocr

    calls = []

    def runner(model, lines, lang):
        calls.append(model)
        return lines

    assert postocr.correct_texts(["doanh thu thuan"], "vi", runner, model="qwen-0.8b") == ["doanh thu thuan"]
    assert calls == ["qwen-0.8b"]


def test_vietnamese_never_falls_back_to_an_ocr_without_accented_letters(monkeypatch):
    import ocr_engines
    from fin2 import service

    calls = []
    monkeypatch.setattr(ocr_engines, "vietocr_weights", lambda download=False: calls.append(download))
    monkeypatch.setattr(service, "paddle_available", lambda: False)
    assert service.default_engine("vi") == "rapidocr+vietocr"
    assert service.default_engine("en") == "rapidocr"
    monkeypatch.setattr(service, "paddle_available", lambda: True)
    assert service.default_engine("vi") == "pp-ocrv5+vietocr"
    assert service.default_engine("en") == "pp-ocrv5"
    assert calls == [True, True]

    def missing(download=False):
        raise ocr_engines.EngineUnavailable("offline")

    monkeypatch.setattr(ocr_engines, "vietocr_weights", missing)
    with pytest.raises(service.SessionError, match="VietOCR"):
        service.default_engine("vi")


def test_rule_option_uses_the_rule_corrector_and_the_guard(monkeypatch):
    from fin2 import postocr

    monkeypatch.setattr(postocr, "rule_corrector", lambda lang: lambda texts: [t.replace("thuân", "thuần").replace("100", "900") for t in texts])

    def runner(*args, **kwargs):
        raise AssertionError("the rule option must not load a model")

    out = postocr.correct_texts(["Doanh thu thuân năm 2024", "Doanh thu thuân 100 tỷ"], "vi", runner, model="rule")
    assert out[0] == "Doanh thu thuần năm 2024"
    assert "100" in out[1] and "900" not in out[1]


def test_raw_ocr_stays_clean_and_the_active_parse_only_moves_on_success(tmp_path, monkeypatch):
    import pymupdf

    from fin2 import service
    from fin2.sessions import DocumentStore, SessionError

    store = DocumentStore(tmp_path)
    source = pymupdf.open()
    source.new_page()
    data = source.tobytes()
    source.close()
    session = store.create(data, "scan.pdf")
    doc = session.document_id
    cells = [Cell(cell_id="c3", col_index=3, text="1.820.000.000", corrected_text="1.820.000.000",
                  numeric_value=1_820_000_000, ocr_conf=99.0, source_engine="rapidocr")]
    ocr_calls = []
    monkeypatch.setattr(service, "page_rotation", lambda image: None)
    monkeypatch.setattr(service, "ocr_words", lambda image, lang, engine: ocr_calls.append(engine) or [])
    monkeypatch.setattr(service, "parse_words", lambda *a, **k: _page([], [c.model_copy() for c in cells]).model_copy(
        update={"document_id": doc}))
    monkeypatch.setattr(postocr, "apply", lambda result, lang, model: result)

    def active():
        return store._latest(doc)[1].name

    service.parse_page(store, doc, 1, engine="rapidocr")
    assert active() == "1.vi.rapidocr.json"

    def edit(parse):
        parse.tables[0].rows[0].cells[0].numeric_value = 999
        return True

    store.edit_cells(doc, edit)
    (tmp_path / doc / "audit.json").write_text("{}", encoding="utf-8")
    fixed = service.parse_page(store, doc, 1, engine="rapidocr", post_ocr=True)
    assert ocr_calls == ["rapidocr"]
    assert fixed.tables[0].rows[0].cells[0].numeric_value == 1_820_000_000
    assert active() == "1.vi.rapidocr+byt5-base-ocr.json"
    assert not (tmp_path / doc / "audit.json").exists()

    def broken(result, lang, model):
        raise SessionError("Chế độ Luật cần dữ liệu huấn luyện", 503)

    monkeypatch.setattr(postocr, "apply", broken)
    with pytest.raises(SessionError):
        service.parse_page(store, doc, 1, engine="rapidocr", post_ocr=True, model="rule")
    assert active() == "1.vi.rapidocr+byt5-base-ocr.json"

    store.create(data, "scan.pdf")
    assert not (tmp_path / doc / "parse" / "1.vi.rapidocr.json").exists()
    assert (tmp_path / doc / "parse" / "1.vi.rapidocr.ocr").exists()


def test_touching_bracketed_amounts_are_two_numbers():
    from fin2.service import split_line

    box = {"x": 981.0, "y": 0.0, "width": 551.0, "height": 40.0, "conf": 99.0}
    left, right = split_line("(41.956.569.113.369)(33.536.189.070.356)", box)
    assert (left.text, right.text) == ("(41.956.569.113.369)", "(33.536.189.070.356)")
    assert 1240 < left.x + left.width < 1262 < right.x + right.width <= 1532
    assert [w.text for w in split_line(")(6.548.374.165.711)", box)] == ["(6.548.374.165.711)"]
    # Brackets that do not hold two amounts stay as they were read
    for text in ("5(a)(b)", "(1)(2)", "(50=30+40)", "(280.683.727.283)"):
        assert [w.text for w in split_line(text, box)] == [text]


def test_words_vietocr_made_up_around_a_line_are_dropped():
    from fin2.service import drop_invented

    def read(*words):
        text = " ".join(w for w, _ in words)
        return text, [p for i, (w, p) in enumerate(words) for p in [p] * (len(w) + (i < len(words) - 1))]

    line = [("Giá", .95), ("vốn", .9), ("hàng", .97), ("bán", .96)]
    assert drop_invented(*read(("Trong", .5), *line, ("thế", .2), ("trị", .2)), "Giá vn hàng bán") == "Giá vốn hàng bán"
    # Kept: words it is sure of, unsure words that Paddle also read, unsure words inside the line, a lone word
    assert drop_invented(*read(*line, ("ra", .9)), "Giá vn hàng bán") == "Giá vốn hàng bán ra"
    assert drop_invented(*read(*line, ("lẻ", .3)), "Giá vn hàng bán l") == "Giá vốn hàng bán lẻ"
    assert drop_invented(*read(line[0], ("vốn", .2), *line[2:]), "Giá hàng bán") == "Giá vốn hàng bán"
    assert drop_invented(*read(("thế", .2)), "O") == "thế"
