# Sideways pages: found from the text layer or the orientation model, turned upright before reading

import io
import sys
import threading
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo/api")]

pymupdf = pytest.importorskip("pymupdf")

from fin2 import service  # noqa: E402
from fin2.pipeline import pdf_words  # noqa: E402
from fin2.sessions import DocumentStore, SessionError  # noqa: E402
from fin2.triage import text_rotation  # noqa: E402

LINES = ["Report on the subsidiaries of the group", "Second line with the ownership ratio", "Third line below"]


def text_pdf(turned: int = 0, page_rotation: int = 0) -> bytes:
    # turned: how far the text itself is turned clockwise on the page
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    for index, line in enumerate(LINES):
        step = 40 * index
        point = {0: (60, 100 + step), 90: (500 - step, 60), 180: (540, 700 - step), 270: (100 + step, 740)}[turned]
        page.insert_text(point, line, rotate=-turned % 360)
    page.set_rotation(page_rotation)
    return doc.tobytes()


def scan_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page(width=600, height=800)
    return doc.tobytes()


@pytest.mark.parametrize("turned", [0, 90, 180, 270])
@pytest.mark.parametrize("page_rotation", [0, 90, 180, 270])
def test_text_pages_are_turned_until_they_read_left_to_right(tmp_path, turned, page_rotation):
    data = text_pdf(turned, page_rotation)
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        assert text_rotation(doc[0]) == -(turned + page_rotation) % 360
    store = DocumentStore(tmp_path)
    doc_id = store.create(data, "a.pdf").document_id
    result = service.parse_page(store, doc_id, 1)
    assert [line.text for line in result.prose_lines] == LINES
    info = store.page_info(doc_id, 1)
    image = store.render(doc_id, 1)
    assert abs(image.width - info.width) <= 1 and abs(image.height - info.height) <= 1
    # The boxes sit on the ink of the rendered page
    for line in result.prose_lines:
        box = line.bbox
        crop = image.convert("L").crop((int(box.x), int(box.y), int(box.x + box.width), int(box.y + box.height)))
        assert crop.getextrema()[0] < 100 and box.width > box.height


def test_a_page_without_a_text_direction_is_left_alone():
    with pymupdf.open(stream=scan_pdf(), filetype="pdf") as doc:
        assert text_rotation(doc[0]) is None


def test_pdf_words_keep_unrotated_positions_by_default():
    with pymupdf.open(stream=text_pdf(0, 90), filetype="pdf") as doc:
        first = pdf_words(doc[0], 1.0)[0]
        assert first.x == pytest.approx(60, abs=1)
        assert pdf_words(doc[0], 1.0, displayed=True)[0].x != pytest.approx(60, abs=1)


def test_scans_are_turned_before_ocr_and_only_checked_once(tmp_path, monkeypatch):
    store = DocumentStore(tmp_path)
    doc_id = store.create(scan_pdf(), "scan.pdf").document_id
    checks, sizes = [], []
    monkeypatch.setattr(service, "page_rotation", lambda image: checks.append(image.size) or 90)
    monkeypatch.setattr(service, "ocr_words", lambda image, lang, engine: sizes.append(image.size) or [])
    before = store.page_info(doc_id, 1)
    result = service.parse_page(store, doc_id, 1, engine="rapidocr")
    after = store.page_info(doc_id, 1)
    assert (after.width, after.height) == (before.height, before.width)
    assert sizes[0][0] > sizes[0][1] and result.rotation == after.rotation == 90
    assert after.image_url != before.image_url
    service.parse_page(store, doc_id, 1, engine="rapidocr", force=True)
    assert len(checks) == 1


def test_an_unknown_orientation_keeps_the_page_as_it_is(tmp_path, monkeypatch):
    store = DocumentStore(tmp_path)
    doc_id = store.create(scan_pdf(), "scan.pdf").document_id
    monkeypatch.setattr(service, "page_rotation", lambda image: None)
    monkeypatch.setattr(service, "ocr_words", lambda image, lang, engine: [])
    assert service.parse_page(store, doc_id, 1, engine="rapidocr").rotation == 0


def test_a_manual_turn_sets_results_aside_and_turning_back_restores_them(tmp_path, monkeypatch):
    store = DocumentStore(tmp_path)
    doc_id = store.create(scan_pdf(), "scan.pdf").document_id
    monkeypatch.setattr(service, "page_rotation", lambda image: pytest.fail("the user already chose the turn"))
    calls = []
    monkeypatch.setattr(service, "ocr_words", lambda image, lang, engine: calls.append(engine) or [])
    store.set_rotation(doc_id, 1, 0)
    service.parse_page(store, doc_id, 1, engine="rapidocr")
    store.set_rotation(doc_id, 1, 90)
    assert store.all_parses(doc_id) == []
    for turn in (180, 270, 0):
        store.set_rotation(doc_id, 1, turn)
    assert len(store.all_parses(doc_id)) == 1
    service.parse_page(store, doc_id, 1, engine="rapidocr")
    assert calls == ["rapidocr"]
    with pytest.raises(SessionError):
        store.set_rotation(doc_id, 1, 45)


def test_sessions_stored_before_page_turning_are_updated_on_upload(tmp_path):
    store = DocumentStore(tmp_path)
    data = text_pdf(270)
    session = store.create(data, "a.pdf")
    old = session.model_copy(deep=True)
    page = old.pages[0]
    page.rotation, page.rotation_known, page.width, page.height = 0, False, page.height, page.width
    store._write_session(tmp_path / session.document_id, old)
    assert store.create(data, "a.pdf").pages == session.pages


def test_api_turns_a_page(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import app as api

    monkeypatch.setattr(api, "store", DocumentStore(tmp_path))
    client = TestClient(api.app)
    page = client.post("/api/document/upload", files={"file": ("s.pdf", scan_pdf())}).json()["pages"][0]
    doc_id = page["image_url"].split("/")[3]
    turned = client.post(f"/api/document/{doc_id}/page/1/rotate", json={"rotation": 90}).json()["pages"][0]
    assert (turned["width"], turned["height"], turned["rotation"]) == (page["height"], page["width"], 90)
    assert client.get(turned["image_url"]).status_code == 200
    assert client.post(f"/api/document/{doc_id}/page/1/rotate", json={"rotation": 45}).status_code == 422
    assert client.post(f"/api/document/{doc_id}/page/9/rotate", json={"rotation": 90}).status_code == 404


def test_a_page_can_be_turned_while_its_image_and_results_are_being_read(tmp_path):
    store = DocumentStore(tmp_path)
    doc_id = store.create(text_pdf(), "a.pdf").document_id
    service.parse_page(store, doc_id, 1)
    store.png(doc_id, 1)
    handles = [open(tmp_path / doc_id / "pages/1.png", "rb"), open(tmp_path / doc_id / "parse/1.vi.pdf-text.json", "rb")]
    timer = threading.Timer(0.2, handles[1].close)  # results are read for a moment, the image for much longer
    timer.start()
    store.set_rotation(doc_id, 1, 90)
    timer.join()
    handles[0].close()
    with Image.open(io.BytesIO(store.png(doc_id, 1))) as image:
        assert image.width > image.height
    store.set_rotation(doc_id, 1, 0)
    with Image.open(io.BytesIO(store.png(doc_id, 1))) as image:
        assert image.width < image.height
    assert len(store.all_parses(doc_id)) == 1


@pytest.mark.parametrize("turned", [0, 90, 180, 270])
def test_one_wrong_answer_of_the_orientation_model_is_outvoted(monkeypatch, turned):
    from types import SimpleNamespace

    import numpy as np
    from fin2 import paddle_worker

    calls = []

    class Model:
        def predict(self, view):
            # The bright corner is top left on an upright page; the first answer is wrong and confident
            corners = [view[0, 0], view[0, -1], view[-1, -1], view[-1, 0]]
            label = 90 * int(np.argmax([c.sum() for c in corners]))
            calls.append(label)
            label = (label + 90) % 360 if len(calls) == 1 else label
            return [SimpleNamespace(json={"res": {"label_names": [str(label)], "scores": [0.9]}})]

    monkeypatch.setattr(paddle_worker, "orientation_model", Model)
    page = Image.new("RGB", (60, 80), "black")
    page.paste("white", (0, 0, 10, 10))
    buffer = io.BytesIO()
    page.rotate(-turned, expand=True).save(buffer, format="PNG")
    buffer.seek(0)
    found = paddle_worker.orientation(SimpleNamespace(file=buffer))
    assert sorted(calls) == [0, 90, 180, 270]
    assert found == {"rotation": -turned % 360, "score": 0.75}
