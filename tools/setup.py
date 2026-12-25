# Cài PaddleOCR, VietOCR, mô hình rồi tự kiểm tra trên một trang mẫu

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
WINDOWS = os.name == "nt"
PADDLE_VENV = ROOT / ".venv-paddle"
PADDLE_PYTHON = PADDLE_VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")
PADDLE_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/cpu/"
PADDLE_PYTHONS = ((3, 13), (3, 12), (3, 11), (3, 10))
SAMPLES = {
    "vi": (ROOT / "demo/fixtures/report-vi.png", "Doanh thu thuần năm 2024 đạt 100 tỷ đồng. Lợi nhuận sau thuế đạt 15 tỷ đồng."),
    "en": (ROOT / "demo/fixtures/report-en.png", "Revenue in 2024 was VND 100 billion. Profit after tax was VND 15 billion."),
}
DEFAULT_ENGINES = {"vi": "pp-ocrv5+vietocr", "en": "pp-ocrv5"}
MAX_SAMPLE_CER = 5.0

results: list[tuple[str, bool, str]] = []


def report(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok, detail))
    print(f"[{'ok' if ok else 'LỖI'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def run(cmd: list[str]) -> bool:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def main_env() -> bool:
    if sys.version_info < (3, 11):
        return report("Python", False, f"cần 3.11 trở lên, đang dùng {sys.version.split()[0]}")
    try:
        import fastapi  # noqa: F401
        import pymupdf  # noqa: F401
        import torch
        import transformers  # noqa: F401
    except ImportError as exc:
        return report("Môi trường chính", False, f"{exc.name} chưa cài; chạy pip install -r requirements.txt")
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU (chậm)"
    return report("Môi trường chính", True, f"Python {sys.version.split()[0]}, torch {torch.__version__}, {device}")


def paddle_installed() -> bool:
    if not PADDLE_PYTHON.is_file():
        return False
    probe = subprocess.run([str(PADDLE_PYTHON), "-c", "import paddleocr, paddle, fastapi, uvicorn"],
                           capture_output=True)
    return probe.returncode == 0


def find_paddle_python() -> list[str] | None:
    if sys.version_info[:2] in PADDLE_PYTHONS:
        return [sys.executable]
    for major, minor in PADDLE_PYTHONS:
        cmd = ["py", f"-{major}.{minor}"] if WINDOWS else [f"python{major}.{minor}"]
        if shutil.which(cmd[0]) and subprocess.run(cmd + ["-c", "pass"], capture_output=True).returncode == 0:
            return cmd
    return None


def install_paddle() -> bool:
    if paddle_installed():
        return report("PaddleOCR", True, "đã cài trong .venv-paddle")
    python = find_paddle_python()
    if python is None:
        return report("PaddleOCR", False, "cần Python 3.10-3.13 để tạo .venv-paddle")
    if not PADDLE_PYTHON.is_file() and not run(python + ["-m", "venv", str(PADDLE_VENV)]):
        return report("PaddleOCR", False, "không tạo được .venv-paddle")
    ok = run([str(PADDLE_PYTHON), "-m", "pip", "install", "-q", "-r", "requirements-paddle.txt",
              "-i", PADDLE_INDEX, "--extra-index-url", "https://pypi.org/simple"])
    return report("PaddleOCR", ok and paddle_installed(), "" if ok else "pip install lỗi, xem log ở trên")


def install_vietocr(download: bool) -> bool:
    import ocr_engines

    try:
        path = ocr_engines.vietocr_weights(download=download)
    except ocr_engines.EngineUnavailable as exc:
        return report("VietOCR", False, str(exc))
    return report("VietOCR", True, str(path))


def install_models(names: list[str], download: bool) -> bool:
    from huggingface_hub import snapshot_download

    import model_catalog

    ok = True
    for name in names:
        source = model_catalog.MODEL_CATALOG[name]["path"]
        if Path(source).is_dir():
            report(f"Mô hình {name}", True, source)
            continue
        try:
            snapshot_download(source, local_files_only=not download)
            report(f"Mô hình {name}", True, source)
        except Exception as exc:  # noqa: BLE001
            ok = report(f"Mô hình {name}", False, f"{source}: {type(exc).__name__}") and ok
    return ok


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def cer(hyp: str, ref: str) -> float:
    from rapidfuzz.distance import Levenshtein

    def norm(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())

    return 100 * Levenshtein.distance(norm(hyp), norm(ref)) / len(norm(ref))


def self_test() -> bool:
    from PIL import Image

    worker = None
    port = free_port()
    os.environ["FIN_PADDLE_URL"] = f"http://127.0.0.1:{port}"
    if paddle_installed():
        env = {**os.environ, "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True"}
        worker = subprocess.Popen([str(PADDLE_PYTHON), "src/fin2/paddle_worker.py", "--port", str(port)],
                                  cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        from fin2 import postocr, service

        if worker is not None:
            deadline = time.time() + 120
            while not service.paddle_available() and time.time() < deadline and worker.poll() is None:
                time.sleep(1)
        for lang, (sample, gold) in SAMPLES.items():
            engine = service.default_engine(lang)
            expected = DEFAULT_ENGINES[lang]
            report(f"Bộ OCR mặc định ({lang})", engine == expected,
                   engine if engine == expected else f"{engine}; PaddleOCR chưa chạy được")
            words = service.ocr_words(Image.open(sample).convert("RGB"), lang, engine)
            text = " ".join(word.text for word in words)
            score = cer(text, gold)
            report(f"OCR trang mẫu ({lang})", score <= MAX_SAMPLE_CER, f"CER {score:.1f}%: {text}")
        corrected = postocr.correct_texts(["Doanh thu thuân năm 2024 đạt 100 tỷ đồng"], "vi")[0]
        report("Sửa lỗi ByT5", corrected == "Doanh thu thuần năm 2024 đạt 100 tỷ đồng", corrected)
    except Exception as exc:  # noqa: BLE001
        report("Tự kiểm tra", False, f"{type(exc).__name__}: {exc}")
    finally:
        if worker is not None:
            worker.terminate()
            worker.wait(timeout=30)
    return all(ok for _, ok, _ in results)


def main() -> int:
    parser = argparse.ArgumentParser(description='Cài PaddleOCR, VietOCR, mô hình rồi tự kiểm tra trên một trang mẫu')
    parser.add_argument("--check", action="store_true", help="chỉ kiểm tra, không cài hay tải gì")
    parser.add_argument("--all-models", action="store_true", help="tải cả ByT5-base và Qwen3.5-0.8B")
    parser.add_argument("--no-data", action="store_true", help="bỏ qua tải tập đánh giá và dữ liệu train cho chế độ Luật")
    args = parser.parse_args()
    if not main_env():
        return 1
    install = not args.check
    if args.check:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if install:
        install_paddle()
        if not args.no_data:
            report("Dữ liệu", run([sys.executable, "tools/download_data.py", "--train"]))
    else:
        report("PaddleOCR", paddle_installed(), "" if paddle_installed() else "chạy python tools/setup.py")
    install_vietocr(install)
    models = ["byt5-base-ocr", "byt5-base", "qwen-0.8b"] if args.all_models else ["byt5-base-ocr"]
    install_models(models, install)
    if args.check and not all(passed for _, passed, _ in results):
        ok = False
    else:
        ok = self_test()
    failed = [name for name, passed, _ in results if not passed]
    print("\nSẵn sàng chạy demo." if ok else f"\nChưa đạt: {', '.join(failed)}.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
