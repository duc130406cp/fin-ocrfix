"""Kiểm thử tool so sánh OCR bằng ảnh, nhãn và engine giả, không mở tập test thật."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ocr_engines_scan_app as tool
import ocr_engines


CSV_FIELDS = ["mode", "engine", "n_lines", "cer", "wer", "der_fixed", "syl_er", "num_n",
              "num_errors", "num_tokens_missed", "num_tokens_extra", "seconds_per_page"]


@pytest.fixture
def comparison(monkeypatch, tmp_path):
    def setup(lang="vi", filename="scan_app_vi.jsonl"):
        target = "Tổng 123" if lang == "vi" else "Total 123"
        source = "Tông 123" if lang == "vi" else "Tota1 123"
        pair = "RAL_vi" if lang == "vi" else "ABC_en"
        image = Image.new("RGB", (120, 30), "white")
        image.save(tmp_path / "crop.png")
        row = {"id": "line1", "lang": lang, "page": 2, "crop_path": "crop.png",
               "ocr": source, "target": target, "has_number": True}
        crop = {"id": row["id"], "pair": pair, "bbox": [0, 0, 120, 30],
                "crop_pixel_sha256": "locked"}
        labels = tmp_path / filename
        labels.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        crops = tmp_path / "scan_crops.jsonl"
        crops.write_text(json.dumps(crop) + "\n", encoding="utf-8")
        monkeypatch.setattr(tool, "GOLD", labels)
        monkeypatch.setattr(tool, "CROPS", crops)
        monkeypatch.setattr(tool, "DATA_ROOT", tmp_path)

        rendered, tesseract_calls, engine_calls, vietocr_calls = [], [], [], []

        def render(path, page):
            assert path == tmp_path / f"{pair}.pdf"
            rendered.append(page)
            return image.copy(), 1.0, 3

        monkeypatch.setitem(sys.modules, "scan_set", SimpleNamespace(
            read_sources=lambda: [{"pair": pair, "scan_file": f"{pair}.pdf"}],
            render_page=render))
        monkeypatch.setitem(sys.modules, "datagen_v2", SimpleNamespace(
            pixel_sha256=lambda image: "locked"))

        def tesseract(image, **kwargs):
            tesseract_calls.append(kwargs)
            return {"text": target.split(), "conf": [95, 95], "left": [5, 65],
                    "top": [5, 5], "width": [50, 30], "height": [15, 15],
                    "block_num": [1, 1], "par_num": [1, 1], "line_num": [1, 1]}

        monkeypatch.setitem(sys.modules, "pytesseract", SimpleNamespace(
            pytesseract=SimpleNamespace(tesseract_cmd=""),
            get_tesseract_version=lambda: "stub", image_to_data=tesseract,
            Output=SimpleNamespace(DICT="dict")))
        monkeypatch.setitem(sys.modules, "demo", SimpleNamespace(
            find_tesseract=lambda: "tesseract", configure_tesseract=lambda: None))

        def recognize(image, lang, engine):
            engine_calls.append((lang, engine))
            return [ocr_engines.RawLine((5, 5, 90, 15), target, 95)]

        def vietocr(images):
            vietocr_calls.append(len(images))
            return [(target, None) for image in images]

        monkeypatch.setattr(ocr_engines, "recognize", recognize)
        monkeypatch.setattr(ocr_engines, "vietocr_recognizer", lambda: vietocr)
        monkeypatch.setattr(ocr_engines, "rapidocr_version", lambda: "stub")
        metric_languages = []
        number_fidelity = tool.metrics_v2.number_fidelity

        def numbers(preds, sources, targets, lang):
            metric_languages.append(lang)
            return number_fidelity(preds, sources, targets, lang)

        monkeypatch.setattr(tool.metrics_v2, "number_fidelity", numbers)
        monkeypatch.setattr(tool, "environment", lambda seconds: {
            "seconds_per_page": {engine: {"mean": 0.01, "pages": len(values)}
                                 for engine, values in seconds.items()}})
        return SimpleNamespace(labels=labels, source=source, rendered=rendered,
                               tesseract=tesseract_calls, engines=engine_calls,
                               vietocr=vietocr_calls, metric_languages=metric_languages)

    return setup


def test_default_vi_unchanged(comparison, tmp_path):
    state = comparison()
    out = tmp_path / "out"
    assert tool.main(["--out", str(out)]) == 0
    result = json.loads((out / "scan_app.json").read_text(encoding="utf-8"))
    assert result["set"] == "scan_app_vi"
    assert result["gold"] == state.labels.as_posix()
    assert tuple(result["page"]) == tool.ENGINES
    assert tuple(result["crop"]) == tool.CROP_ENGINES
    assert state.rendered == [1, 2]
    assert state.vietocr == [1]
    assert {lang for lang, engine in state.engines} == {"vi"}
    assert {call["lang"] for call in state.tesseract} == {"vie"}
    assert set(state.metric_languages) == {"vi"}
    assert result["page"]["tesseract"]["cer"] == 0
    assert result["crop"]["tesseract"]["cer"] == pytest.approx(1 / 8)
    assert result["crop"]["tesseract"]["wer"] == pytest.approx(1 / 2)
    assert result["crop"]["tesseract"]["number_lines"]["num_errors"] == 0
    with (out / "scan_app.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.reader(stream))
    assert records[0] == CSV_FIELDS
    assert len(records) == 8


@pytest.mark.parametrize("filename,flags", [
    ("custom_en.jsonl", []),
    ("scan_eval_en.jsonl", ["--official_test"]),
])
def test_english_comparison(comparison, monkeypatch, tmp_path, filename, flags):
    state = comparison("en", filename)
    monkeypatch.setattr(tool, "GOLD", tmp_path / "unused_default.jsonl")
    out = tmp_path / "out"
    assert tool.main(["--labels", str(state.labels), "--lang", "en", "--out", str(out),
                      "--name", "english", *flags]) == 0
    result = json.loads((out / "english.json").read_text(encoding="utf-8"))
    assert result["set"] == state.labels.stem
    assert result["gold"] == state.labels.as_posix()
    assert state.rendered == [2, 2]
    assert not state.vietocr
    assert set(state.engines) == {("en", "rapidocr")}
    assert set(state.metric_languages) == {"en"}
    assert {call["lang"] for call in state.tesseract} == {"eng"}
    assert {call["config"] for call in state.tesseract} == {"--psm 6", "--psm 7"}
    assert all(call["timeout"] == 30 for call in state.tesseract)
    for mode in ("page", "crop"):
        assert tuple(result[mode]) == ("tesseract", "rapidocr")
        assert result[mode]["rapidocr"]["cer"] == 0
        assert result[mode]["rapidocr"]["num_errors"] == 0
    assert result["page"]["tesseract"]["cer"] == 0
    with (out / "english.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.reader(stream))
    assert records[0] == CSV_FIELDS
    assert len(records) == 5
    assert not (out / "scan_app.json").exists()


@pytest.mark.parametrize("engines", [["vietocr"], ["rapidocr+vietocr"],
                                    ["tesseract", "rapidocr+vietocr"]])
def test_english_rejects_vietocr_before_reading_labels(monkeypatch, capsys, engines):
    monkeypatch.setattr(tool, "read_jsonl", lambda path: pytest.fail("Không được đọc nhãn"))
    with pytest.raises(SystemExit) as error:
        tool.main(["--lang", "en", "--engines", *engines])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "VietOCR chỉ hỗ trợ tiếng Việt" in message


@pytest.mark.parametrize("filename", ["scan_eval_vi.jsonl", "scan_eval_en.jsonl"])
def test_scan_eval_requires_official_test_before_reading_labels(monkeypatch, capsys, filename):
    monkeypatch.setattr(tool, "read_jsonl", lambda path: pytest.fail("Không được đọc nhãn"))
    with pytest.raises(SystemExit) as error:
        tool.main(["--labels", str(Path("data/v2") / filename)])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--official_test" in message
    assert "docs/eval_protocol_v2_changes.md lần 13" in message
