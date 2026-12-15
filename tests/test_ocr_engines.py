from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import ocr_engines


@pytest.mark.parametrize("models,data", [(None, None), (None, "data-root"), ("ocr-root", "data-root")])
def test_portable_model_directory_and_environment_overrides(monkeypatch, models, data):
    for key, value in (("FIN_OCRFIX_OCR_MODELS", models), ("FIN_OCRFIX_DATA", data)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location("ocr_directory_test", ROOT / "src/ocr_engines.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    expected = Path(models) if models else (Path(data) / "models" if data else
                                            Path.home() / ".cache/fin-ocrfix/models")
    assert module.OCR_MODEL_DIR == expected


def test_nfc_and_trimming_preserve_character_probabilities_and_word_geometry():
    line = ocr_engines.RawLine((10, 20, 100, 10), "  a\u0301 bc  ", None,
                               [0, 0, 0.6, 0.8, 0, 0.9, 0.7, 0, 0])
    assert line.text == "á bc"
    assert line.char_conf == pytest.approx([0.7, 0, 0.9, 0.7])
    words = ocr_engines.line_words(line)
    assert [w["text"] for w in words] == ["á", "bc"]
    assert [w["conf"] for w in words] == pytest.approx([70, 80])
    assert line.conf == pytest.approx(75)
    assert words[0]["x"] == 10
    assert words[-1]["x"] + words[-1]["width"] == 110


@pytest.mark.parametrize("fallback_text", ["  Gia\u0301 bán ", ""])
def test_empty_vietocr_reread_keeps_rapidocr_text_and_marks_low_confidence(monkeypatch, fallback_text):
    calls = []
    points = [[10, 20], [110, 20], [110, 30], [10, 30]]

    def rapid(image, **kwargs):
        calls.append(kwargs)
        if kwargs["use_det"]:
            return SimpleNamespace(boxes=[points])
        assert image.size == (100, 10)
        return SimpleNamespace(txts=[fallback_text])

    monkeypatch.setattr(ocr_engines, "rapidocr_engine", lambda: rapid)
    monkeypatch.setattr(ocr_engines, "vietocr_recognizer", lambda: lambda crops: [("  ", [0.9, 0.9])])
    image = Image.new("RGB", (200, 120))
    line, = ocr_engines.recognize(image, "vi", "rapidocr+vietocr")
    assert line.box == (10, 20, 100, 10)
    assert line.text == ("Giá bán" if fallback_text else "")
    assert line.conf == 0 and line.char_conf is None
    ocr_engines.recognize(image, "vi", "rapidocr+vietocr")
    assert calls == [{"use_det": True, "use_rec": False}, {"use_det": False, "use_rec": True}] * 2


@pytest.mark.parametrize("engine", ["rapidocr", "rapidocr+vietocr"])
def test_concurrent_lazy_initialization_constructs_one_model(monkeypatch, engine):
    calls = []
    start = threading.Barrier(4)
    model = object()

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        time.sleep(0.02)
        return model

    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=factory))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(ocr_engines, "VietOCRRecognizer", factory)
    monkeypatch.setattr(ocr_engines, "vietocr_weights", lambda: Path("stub.pth"))
    monkeypatch.delenv("FIN_OCRFIX_OCR_DEVICE", raising=False)
    cache = ocr_engines._rapidocr_engine if engine == "rapidocr" else ocr_engines._vietocr_recognizer
    load = ocr_engines.rapidocr_engine if engine == "rapidocr" else ocr_engines.vietocr_recognizer
    cache.cache_clear()

    def run():
        start.wait(timeout=5)
        return load()

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: run(), range(4)))
        assert all(result is model for result in results)
        assert len(calls) == 1
        if engine == "rapidocr":
            assert calls[0][1]["params"]["Global.model_root_dir"] == str(ocr_engines.OCR_MODEL_DIR / "rapidocr")
    finally:
        cache.cache_clear()


@pytest.mark.parametrize("error", [IncompleteRead(b"partial", 10), HTTPError("url", 503, "unavailable", {}, None)])
def test_download_http_failures_are_reported_and_temp_files_removed(monkeypatch, tmp_path, error):
    class Response(io.BytesIO):
        def read(self, *args):
            raise error

    monkeypatch.setattr(ocr_engines.urllib.request, "urlopen", lambda *a, **kw: Response())
    with pytest.raises(ocr_engines.EngineUnavailable, match="Không tải được"):
        ocr_engines.vietocr_weights(tmp_path, download=True)
    assert not list((tmp_path / "vietocr").iterdir())


@pytest.mark.parametrize("workers", [2, 8])
def test_concurrent_downloads_use_unique_temp_files_and_publish_verified_weights(monkeypatch, tmp_path, workers):
    barrier = threading.Barrier(workers)
    target = tmp_path / "vietocr/vgg_transformer.pth"
    temporary = []
    payload = b"verified weights"
    replace = Path.replace
    publication_lock = threading.Lock()
    published = []

    def response(*args, **kwargs):
        barrier.wait(timeout=5)
        assert not target.exists()
        temporary.extend(target.parent.glob("*.part"))
        barrier.wait(timeout=5)
        return io.BytesIO(payload)

    monkeypatch.setattr(ocr_engines.urllib.request, "urlopen", response)
    monkeypatch.setattr(ocr_engines, "VIETOCR_SHA256", hashlib.sha256(payload).hexdigest())
    with ExitStack() as readers:
        def publish(source, destination):
            with publication_lock:
                result = replace(source, destination)
                published.append(readers.enter_context(result.open("rb")))
                return result

        monkeypatch.setattr(Path, "replace", publish)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda _: ocr_engines.vietocr_weights(tmp_path, download=True), range(workers)))
        assert len(published) == 1
        assert published[0].read() == payload
    assert results == [target] * workers
    assert len(set(temporary)) == workers
    assert target.read_bytes() == payload
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("engine", ["tesseract", "rapidocr", "rapidocr+vietocr"])
def test_scan_environment_loads_vietocr_only_when_selected(monkeypatch, engine):
    spec = importlib.util.spec_from_file_location("scan_ocr_test", ROOT / "tools/ocr_engines_scan_app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(__version__="test"))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="test", cuda=SimpleNamespace(is_available=lambda: False)))
    calls = []

    def load():
        calls.append(True)
        return SimpleNamespace(device="cpu")

    monkeypatch.setattr(ocr_engines, "vietocr_recognizer", load)
    result = module.environment({engine: [0.1]})
    assert calls == ([True] if engine == "rapidocr+vietocr" else [])
    assert result["vietocr_device"] == ("cpu" if calls else None)
