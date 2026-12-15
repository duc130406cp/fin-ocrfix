from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from document_ocr import DocumentError, parse_region, recognize_lines, render_document


def png_bytes(size=(200, 120)):
    stream = io.BytesIO()
    Image.new("RGB", size, "white").save(stream, format="PNG")
    return stream.getvalue()


def pdf_bytes():
    with pymupdf.open() as document:
        for text in ("Revenue in 2024", "Profit after tax"):
            page = document.new_page(width=400, height=300)
            page.insert_text((30, 50), text, fontsize=16)
        return document.tobytes()


def test_pdf_renders_selected_page_without_reading_embedded_text(monkeypatch):
    data = pdf_bytes()
    monkeypatch.setattr(
        pymupdf.Page,
        "get_text",
        lambda *args, **kwargs: pytest.fail("PDF text must not bypass OCR"),
    )
    first, second = render_document(data, 1), render_document(data, 2)
    assert first.kind == "pdf" and first.page_count == 2
    assert first.digest == second.digest
    assert first.image.tobytes() != second.image.tobytes()
    assert first.image.width * first.image.height <= 12_000_000
    preview = first.preview("report.pdf")
    image = Image.open(io.BytesIO(base64.b64decode(preview["image_url"].split(",", 1)[1])))
    assert image.size == (preview["width"], preview["height"])
    with pytest.raises(DocumentError):
        render_document(data, 3)


def test_encrypted_and_invalid_documents_are_rejected():
    with pymupdf.open() as document:
        document.new_page()
        encrypted = document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="reader"
        )
    with pytest.raises(DocumentError, match="mật khẩu"):
        render_document(encrypted)
    with pytest.raises(DocumentError) as error:
        render_document(b"not a document")
    assert error.value.status == 415


def test_image_orientation_and_transparency_are_resolved_before_coordinates():
    source = Image.new("RGBA", (80, 40), (255, 0, 0, 0))
    stream = io.BytesIO()
    source.save(stream, format="PNG")
    page = render_document(stream.getvalue())
    assert page.image.mode == "RGB"
    assert page.image.getpixel((0, 0)) == (255, 255, 255)
    exif = Image.Exif()
    exif[274] = 6
    stream = io.BytesIO()
    Image.new("RGB", (80, 40)).save(stream, format="JPEG", exif=exif)
    assert render_document(stream.getvalue()).image.size == (40, 80)


@pytest.mark.parametrize(
    "region",
    [
        "[]",
        "null",
        "bad json",
        '{"x":0}',
        '{"x":0,"y":0,"width":0,"height":1}',
        '{"x":0.9,"y":0,"width":0.2,"height":1}',
        '{"x":0,"y":0,"width":NaN,"height":1}',
        '{"x":true,"y":0,"width":1,"height":1}',
    ],
)
def test_invalid_regions_are_rejected(region):
    with pytest.raises(DocumentError):
        parse_region(region)


def fake_ocr(*args, **kwargs):
    return {
        "text": ["", "Net", "revenue", "Profit"],
        "block_num": [0, 1, 1, 1],
        "par_num": [0, 1, 1, 2],
        "line_num": [0, 1, 1, 1],
        "left": [0, 5, 30, 5],
        "top": [0, 4, 4, 20],
        "width": [0, 20, 40, 30],
        "height": [0, 10, 10, 10],
    }


def test_cropped_ocr_boxes_keep_page_coordinates(monkeypatch):
    import pytesseract

    monkeypatch.setattr(pytesseract, "image_to_data", fake_ocr)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.4")
    page = render_document(png_bytes((200, 120)))
    result = recognize_lines(page, "en", {"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.5}, two_pass=False)
    assert result["text"] == "Net revenue\nProfit"
    assert result["lines"] == 2
    assert result["line_boxes"][0]["bbox"] == {"x": 55, "y": 64, "width": 65, "height": 10}
    assert result["line_boxes"][0]["id"] != result["line_boxes"][1]["id"]
    assert result["width"] == 200 and result["height"] == 120


@pytest.fixture
def client(monkeypatch):
    spec = importlib.util.spec_from_file_location("document_api_tests", ROOT / "demo/api/app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_tesseract_version", lambda: "test")
    monkeypatch.setattr(module.core, "tesseract_languages", lambda: ["vie", "eng"])
    monkeypatch.setattr(module.settings, "ocr_engine", {"vi": "tesseract", "en": "tesseract"})
    import pytesseract

    monkeypatch.setattr(pytesseract, "image_to_data", fake_ocr)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.4")
    return TestClient(module.app)


def test_preview_and_ocr_api_agree_on_page_dimensions_and_identity(client):
    data = pdf_bytes()
    upload = {"file": ("report.pdf", data, "application/pdf")}
    preview = client.post("/api/document", files=upload, data={"page": "2"})
    assert preview.status_code == 200
    region = {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.5}
    result = client.post(
        "/api/ocr", files=upload, data={"page": "2", "lang": "en", "region": json.dumps(region)}
    )
    assert result.status_code == 200
    for key in ("page", "page_count", "width", "height", "sha256"):
        assert result.json()[key] == preview.json()[key]
    assert result.json()["line_boxes"][0]["id"].startswith("p2-")


def test_api_validates_page_and_region(client):
    upload = {"file": ("report.pdf", pdf_bytes(), "application/pdf")}
    assert client.post("/api/document", files=upload, data={"page": "0"}).status_code == 422
    assert client.post("/api/document", files=upload, data={"page": "3"}).status_code == 422
    assert client.post("/api/ocr", files=upload, data={"region": "[]"}).status_code == 422


def word_data(texts, confidences, *, left=3, top=3):
    count = len(texts)
    return {"text": texts, "conf": confidences, "block_num": [1] * count,
            "par_num": [1] * count, "line_num": [1] * count,
            "left": [left + i * 10 for i in range(count)], "top": [top] * count,
            "width": [8] * count, "height": [8] * count}


def test_two_pass_uses_line_text_confidence_and_padded_page_coordinates(monkeypatch):
    import pytesseract

    layout = word_data(["layout"], [99], left=10, top=20)
    layout["width"], layout["height"] = [60], [10]
    calls = []

    def fake(image, **kwargs):
        calls.append((image.size, kwargs))
        if kwargs["config"] == "--psm 6":
            return layout
        return word_data(["net", "revenue", "in", "the", "year"], [40, 80, 90, 95, 99])

    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.4")
    result = recognize_lines(render_document(png_bytes()), "en")
    assert [call[1]["config"] for call in calls] == ["--psm 6", "--psm 7"]
    assert calls[1][0] == (66, 16)
    assert result["text"] == "net revenue in the year"
    line = result["line_boxes"][0]
    assert line["confidence"] == {"min": 40, "mean": pytest.approx(80.8)}
    assert line["words"][0] == {"text": "net", "conf": 40, "x": 10, "y": 20,
                                 "width": 8, "height": 8, "span": {"start": 0, "end": 3}}
    assert not line["bypass"]
    assert result["tesseract_version"] == "5.3.4"
    assert result["two_pass"]
    assert not result["tessdata_best"]
    assert not any(result["preprocessing"][key] for key in ("deskew", "denoise", "binarise"))


def test_two_pass_reads_each_region_line_and_offsets_word_boxes(monkeypatch):
    import pytesseract

    layout = word_data(["first", "second"], [99, 99], left=5, top=4)
    layout.update(left=[5, 5], top=[4, 24], width=[60, 60], height=[10, 10], line_num=[1, 2])
    calls = []

    def fake(image, **kwargs):
        calls.append(kwargs["config"])
        if len(calls) == 1:
            return layout
        return word_data(["heading" if len(calls) == 2 else "footer"], [90 if len(calls) == 2 else 20])

    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "test")
    result = recognize_lines(render_document(png_bytes()), "en", {"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.5})
    assert calls == ["--psm 6", "--psm 7", "--psm 7"]
    assert result["text"] == "heading\nfooter"
    first, second = result["line_boxes"]
    assert (first["words"][0]["x"], first["words"][0]["y"]) == (55, 64)
    assert (second["words"][0]["x"], second["words"][0]["y"]) == (55, 84)
    assert not first["needs_review"] and second["needs_review"]


@pytest.mark.parametrize("texts,confs,reasons,needs_review", [
    (["a", "short", "line"], [95, 95, 95], ["short_line"], False),
    (["a", "short", "line"], [95, 40, 95], ["short_line"], True),
    (["1.000", "2.000", "3.000", "4.000", "5.000"], [30] * 5, ["number_only"], True),
    (["1.000"], [95], ["short_line", "number_only"], False),
    (["31/12/2024", "31/12/2023", "1.250", "(300)", "$5"], [95] * 5, ["number_only"], False),
    (["1.000"], [-1], ["short_line", "number_only"], True),
    (["heading"], ["nan"], ["short_line"], True),
])
def test_word_confidence_and_bypass(monkeypatch, texts, confs, reasons, needs_review):
    import pytesseract

    calls = []

    def fake(*args, **kwargs):
        calls.append(kwargs["config"])
        return word_data(texts, confs)

    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "local-engine")
    result = recognize_lines(render_document(png_bytes()), "en", two_pass=False)
    assert calls == ["--psm 6"]
    line = result["line_boxes"][0]
    assert line["bypass_reasons"] == reasons
    assert line["bypass"]
    assert line["needs_review"] == needs_review
    assert len(line["words"]) == len(texts)
    assert result["tesseract_version"] == "local-engine"


def test_missing_and_invalid_confidence_are_not_treated_as_certain(monkeypatch):
    import pytesseract

    data = word_data(["one", "two", "three"], ["92.5", "-1", "bad"])
    monkeypatch.setattr(pytesseract, "image_to_data", lambda *a, **kw: data)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "test")
    line = recognize_lines(render_document(png_bytes()), "en", two_pass=False)["line_boxes"][0]
    assert [w["conf"] for w in line["words"]] == [92.5, None, None]
    assert line["confidence"] == {"min": 92.5, "mean": 92.5}
    assert line["needs_review"]


def test_empty_second_pass_does_not_silently_reuse_layout_text(monkeypatch):
    import pytesseract

    def fake(*args, **kwargs):
        return word_data(["layout"], [99]) if kwargs["config"] == "--psm 6" else word_data([], [])

    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "test")
    result = recognize_lines(render_document(png_bytes()), "en")
    assert result["text"] == ""
    assert result["line_boxes"][0]["words"] == []
    assert result["line_boxes"][0]["needs_review"]


def test_optional_preprocessing_and_best_data_are_explicit(monkeypatch, tmp_path):
    import pytesseract

    (tmp_path / "eng.traineddata").write_bytes(b"stub")
    monkeypatch.setenv("TESSDATA_BEST", str(tmp_path))
    configs = []

    def fake(image, **kwargs):
        assert image.mode == "L"
        configs.append(kwargs["config"])
        return word_data(["heading"], [95])

    monkeypatch.setattr(pytesseract, "image_to_data", fake)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "test")
    result = recognize_lines(render_document(png_bytes()), "en", deskew=True, denoise=True,
                             binarise=True, tessdata_best=True)
    assert result["preprocessing"] == {"deskew": True, "denoise": True, "binarise": True, "deskew_angle": 0}
    assert result["tessdata_best"]
    assert len(configs) == 2 and all("--tessdata-dir" in c and "--oem 1" in c for c in configs)


def test_ocr_api_exposes_options_and_review_metadata(client):
    response = client.post("/api/ocr", files={"file": ("page.png", png_bytes(), "image/png")},
                           data={"lang": "en", "two_pass": "false", "denoise": "true"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert not result["two_pass"] and result["preprocessing"]["denoise"]
    assert result["tesseract_version"] == "5.3.4"
    assert "words" in result["line_boxes"][0]
    assert "confidence" in result["line_boxes"][0]
    assert "needs_review" in result["line_boxes"][0]


def raw_line(box, text, conf=90.0, char_conf=None):
    import ocr_engines

    return ocr_engines.RawLine(box, text, conf, char_conf)


def test_rows_merge_boxes_on_one_line_from_left_to_right():
    import ocr_engines

    cells = [raw_line((120, 11, 40, 10), "2.024"), raw_line((5, 10, 60, 12), "Doanh thu"),
             raw_line((5, 30, 60, 12), "Lợi nhuận")]
    rows = ocr_engines.merge_rows(cells)
    assert [[line.text for line in row] for row in rows] == [["Doanh thu", "2.024"], ["Lợi nhuận"]]


def test_engine_words_follow_character_positions_and_confidence():
    import ocr_engines

    line = raw_line((10, 20, 100, 8), "ab  cd", conf=50.0, char_conf=[1.0, 0.5, 0, 0, 0.2, 0.4])
    words = ocr_engines.line_words(line)
    assert [w["text"] for w in words] == ["ab", "cd"]
    assert [w["conf"] for w in words] == pytest.approx([75.0, 30.0])
    assert words[0]["x"] == 10 and words[1]["x"] + words[1]["width"] == 110
    assert ocr_engines.line_words(raw_line((0, 0, 10, 5), "x y"))[1]["conf"] == 90.0


def test_new_engine_lines_keep_page_coordinates_and_schema(monkeypatch):
    import ocr_engines

    seen = {}

    def fake(image, lang, engine):
        seen.update(size=image.size, lang=lang, engine=engine)
        return [raw_line((5, 4, 50, 10), "Doanh thu thuần", char_conf=[0.9] * 15),
                raw_line((60, 5, 20, 10), "2.024", conf=40.0),
                raw_line((5, 20, 30, 10), "Lợi nhuận")]

    monkeypatch.setattr(ocr_engines, "recognize", fake)
    page = render_document(png_bytes((200, 120)))
    result = recognize_lines(page, "vi", {"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.5},
                             engine="rapidocr+vietocr")
    assert seen == {"size": (100, 60), "lang": "vi", "engine": "rapidocr+vietocr"}
    assert result["engine"] == "rapidocr+vietocr" and result["engine_fallback"] is None
    assert result["tesseract_version"] is None and "VietOCR" in result["engine_version"]
    assert result["text"] == "Doanh thu thuần 2.024\nLợi nhuận"
    first = result["line_boxes"][0]
    assert first["id"] == "p1-l0"
    assert first["bbox"] == {"x": 55, "y": 64, "width": 75, "height": 11}
    assert [w["text"] for w in first["words"]] == first["text"].split()
    assert first["words"][-1]["span"] == {"start": 16, "end": 21}
    assert first["confidence"]["min"] == 40.0


def test_unavailable_engine_falls_back_to_tesseract(monkeypatch):
    import ocr_engines
    import pytesseract
    import demo

    configured = []
    monkeypatch.setattr(demo, "configure_tesseract", lambda: configured.append(True))

    def missing(*args):
        raise ocr_engines.EngineUnavailable("no model")

    monkeypatch.setattr(ocr_engines, "recognize", missing)
    monkeypatch.setattr(pytesseract, "image_to_data", fake_ocr)
    monkeypatch.setattr(pytesseract, "get_tesseract_version", lambda: "5.3.4")
    result = recognize_lines(render_document(png_bytes()), "en", engine="rapidocr", two_pass=False)
    assert result["engine"] == "tesseract" and result["engine_fallback"] == "no model"
    assert result["tesseract_version"] == "5.3.4" and result["text"] == "Net revenue\nProfit"
    assert configured == [True]
    with pytest.raises(ocr_engines.EngineUnavailable, match="no model"):
        recognize_lines(render_document(png_bytes()), "en", engine="rapidocr", allow_fallback=False)
    monkeypatch.delenv("TESSDATA_BEST", raising=False)
    with pytest.raises(DocumentError, match="tessdata_best"):
        recognize_lines(render_document(png_bytes()), "en", engine="rapidocr", tessdata_best=True)
    with pytest.raises(DocumentError):
        recognize_lines(render_document(png_bytes()), "en", engine="paddle")


def test_ocr_api_runs_selected_engine_without_tesseract(client, monkeypatch):
    import ocr_engines

    monkeypatch.setattr(ocr_engines, "ensure", lambda engine, lang: None)
    monkeypatch.setattr(ocr_engines, "recognize", lambda *a: [raw_line((5, 4, 50, 10), "Net revenue")])
    module = sys.modules["document_api_tests"]
    monkeypatch.setattr(module, "_tesseract_version", lambda: None)
    upload = {"file": ("page.png", png_bytes(), "image/png")}
    response = client.post("/api/ocr", files=upload, data={"lang": "en", "engine": "rapidocr"})
    assert response.status_code == 200, response.text
    assert response.json()["engine"] == "rapidocr"
    monkeypatch.setattr(module.settings, "ocr_engine", {"vi": "rapidocr+vietocr", "en": "tesseract"})
    assert client.post("/api/ocr", files=upload, data={"lang": "vi"}).json()["engine"] == "rapidocr+vietocr"
    assert client.post("/api/ocr", files=upload, data={"engine": "paddle"}).status_code == 422

    def missing(engine, lang):
        raise ocr_engines.EngineUnavailable("no model")

    monkeypatch.setattr(ocr_engines, "ensure", missing)
    response = client.post("/api/ocr", files=upload, data={"lang": "en", "engine": "rapidocr"})
    assert response.status_code == 503
    assert response.json()["detail"] == "no model"


def test_vietocr_weights_are_checked_before_use(monkeypatch, tmp_path):
    import ocr_engines

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(ocr_engines.urllib.request, "urlopen", lambda *a, **kw: Response(b"bad"))
    with pytest.raises(ocr_engines.EngineUnavailable, match="--download"):
        ocr_engines.vietocr_weights(tmp_path)
    with pytest.raises(ocr_engines.EngineUnavailable, match="sha256"):
        ocr_engines.vietocr_weights(tmp_path, download=True)
    assert not list((tmp_path / "vietocr").iterdir())
    existing = tmp_path / "vietocr" / "vgg_transformer.pth"
    existing.write_bytes(b"x")
    assert ocr_engines.vietocr_weights(tmp_path) == existing


def test_vietocr_model_matches_original_layout_and_decodes(monkeypatch):
    torch = pytest.importorskip("torch")
    import ocr_engines

    torch.manual_seed(0)
    model = ocr_engines._vietocr_model(len(ocr_engines.VIETOCR_VOCAB) + 4).eval()
    keys = model.state_dict().keys()
    for key in ("cnn.model.features.0.weight", "cnn.model.features.50.running_var",
                "cnn.model.last_conv_1x1.weight", "transformer.embed_tgt.weight",
                "transformer.pos_enc.pe", "transformer.transformer.decoder.norm.weight",
                "transformer.fc.bias"):
        assert key in keys
    recognizer = object.__new__(ocr_engines.VietOCRRecognizer)
    recognizer.model, recognizer.device, recognizer.max_width = model, "cpu", 64
    monkeypatch.setattr(ocr_engines, "VIETOCR_MAX_CHARS", 4)
    results = recognizer([Image.new("RGB", (120, 30), "white"), Image.new("RGB", (40, 30), "black")])
    assert len(results) == 2
    for text, probs in results:
        assert len(text) == len(probs) <= 5 and set(text) <= set(ocr_engines.VIETOCR_VOCAB)


def test_normalized_engine_words_keep_detected_boxes_and_confidences(monkeypatch):
    import ocr_engines

    text = "  Gia\u0301 thu  "
    raw = raw_line((10, 20, 100, 10), text, char_conf=[0.9] * len(text))
    monkeypatch.setattr(ocr_engines, "recognize", lambda *a: [raw])
    monkeypatch.delenv("TESSDATA_BEST", raising=False)
    result = recognize_lines(render_document(png_bytes()), "vi", engine="rapidocr+vietocr",
                             tessdata_best=True)
    line = result["line_boxes"][0]
    assert line["bbox"] == {"x": 10, "y": 20, "width": 100, "height": 10}
    assert line["text"] == "Giá thu"
    assert [w["span"] for w in line["words"]] == [{"start": 0, "end": 3}, {"start": 4, "end": 7}]
    assert line["words"][0]["x"] == 10
    assert line["words"][-1]["x"] + line["words"][-1]["width"] == 110
    assert line["confidence"]["mean"] == pytest.approx(raw.conf)
    assert not result["tessdata_best"]


@pytest.mark.parametrize("text", ["", "one two three four five six"])
def test_failed_reread_requires_review_even_for_long_lines(monkeypatch, text):
    import ocr_engines

    monkeypatch.setattr(ocr_engines, "recognize", lambda *a: [raw_line((10, 20, 100, 10), text, 0)])
    result = recognize_lines(render_document(png_bytes()), "vi", engine="rapidocr+vietocr")
    assert result["lines"] == 1
    assert result["line_boxes"][0]["needs_review"]
    assert result["line_boxes"][0]["bbox"]["width"] == 100


@pytest.mark.parametrize("stage", ["ensure", "recognize"])
def test_api_default_fallback_reports_reason_and_uses_lock(client, monkeypatch, stage):
    import ocr_engines

    module = sys.modules["document_api_tests"]
    monkeypatch.setattr(module.settings, "ocr_engine", {"vi": "rapidocr+vietocr", "en": "tesseract"})
    calls = []

    def ensure(engine, lang):
        assert module._inference_lock.locked()
        calls.append("ensure")
        if stage == "ensure":
            raise ocr_engines.EngineUnavailable("thiếu trọng số VietOCR")

    def recognize(*args):
        assert module._inference_lock.locked()
        calls.append("recognize")
        raise ocr_engines.EngineUnavailable("thiếu trọng số VietOCR")

    monkeypatch.setattr(ocr_engines, "ensure", ensure)
    monkeypatch.setattr(ocr_engines, "recognize", recognize)
    upload = {"file": ("page.png", png_bytes(), "image/png")}
    response = client.post("/api/ocr", files=upload)
    assert response.status_code == 200, response.text
    assert response.json()["engine"] == "tesseract"
    assert response.json()["engine_fallback"] == "thiếu trọng số VietOCR"
    assert calls == (["ensure"] if stage == "ensure" else ["ensure", "recognize"])
    assert not module._inference_lock.locked()

    monkeypatch.setattr(module, "_tesseract_version", lambda: None)
    response = client.post("/api/ocr", files=upload)
    assert response.status_code == 503
    assert "thiếu trọng số VietOCR" in response.json()["detail"]
    assert not module._inference_lock.locked()


@pytest.mark.parametrize("error,status", [("unavailable", 503), ("runtime", 500)])
def test_api_selected_engine_runtime_error_is_not_a_tesseract_error(client, monkeypatch, error, status):
    import ocr_engines

    module = sys.modules["document_api_tests"]
    monkeypatch.setattr(ocr_engines, "ensure", lambda *a: None)

    def fail(*args):
        assert module._inference_lock.locked()
        kind = ocr_engines.EngineUnavailable if error == "unavailable" else RuntimeError
        raise kind("ONNX bị lỗi")

    monkeypatch.setattr(ocr_engines, "recognize", fail)
    monkeypatch.setattr(module, "_tesseract_version", lambda: pytest.fail("unexpected Tesseract fallback"))
    response = client.post("/api/ocr", files={"file": ("page.png", png_bytes(), "image/png")},
                           data={"engine": "rapidocr", "tessdata_best": "true"})
    assert response.status_code == status
    assert "ONNX bị lỗi" in response.json()["detail"]
    assert "gói ngôn ngữ" not in response.json()["detail"]
    assert not module._inference_lock.locked()


def test_ocr_api_respects_queue_timeout(client, monkeypatch):
    module = sys.modules["document_api_tests"]
    monkeypatch.setattr(module.settings, "queue_timeout", 0)
    with module._inference_lock:
        response = client.post("/api/ocr", files={"file": ("page.png", png_bytes(), "image/png")})
    assert response.status_code == 503
    assert "đang bận" in response.json()["detail"]


def test_correct_compares_normalized_lines_and_words(client):
    response = client.post("/api/correct", json={
        "lang": "vi", "models": ["baseline"], "text": "Giá bán",
        "line_boxes": [{"text": "  Gia\u0301 bán  ",
                        "words": [{"text": " Gia\u0301 ", "conf": 40}, {"text": "bán", "conf": 90}]}],
    })
    assert response.status_code == 200, response.text
    assert response.json()["lines"] == ["Giá bán"]
    assert response.json()["line_reviews"][0]["needs_review"]
    response = client.post("/api/correct", json={
        "lang": "vi", "models": ["baseline"], "text": "Giá bán",
        "line_boxes": [{"text": "Giá bán", "words": [{"text": "khác", "conf": 90}]}],
    })
    assert response.status_code == 422


def test_health_preload_snapshot_does_not_share_mutable_state(client, monkeypatch):
    module = sys.modules["document_api_tests"]
    monkeypatch.setattr(module, "_runtime_info", lambda: {})
    monkeypatch.setattr(module, "_preload_state", {"running": True, "done": ["one"], "failed": {}})
    snapshot = module.health()["preload"]
    module._preload_state["done"].append("two")
    module._preload_state["failed"]["three"] = "failed"
    assert snapshot == {"running": True, "done": ["one"], "failed": {}}
