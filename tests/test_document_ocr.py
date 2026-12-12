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
    page = render_document(png_bytes((200, 120)))
    result = recognize_lines(page, "en", {"x": 0.25, "y": 0.5, "width": 0.5, "height": 0.5})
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
    import pytesseract

    monkeypatch.setattr(pytesseract, "image_to_data", fake_ocr)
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
