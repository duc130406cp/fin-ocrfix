#!/usr/bin/env python3
"""API mô hình cho demo fin-ocrfix (FastAPI).

Giao diện Next.js ở demo/web gọi các endpoint /api/* của server này.
Chạy: python demo/api/app.py  (mặc định http://127.0.0.1:8000)

Cấu hình qua biến môi trường (hoặc tham số dòng lệnh, xem --help):
  DEMO_DTYPE              auto | fp16 | bf16 | fp32                (mặc định auto)
  DEMO_MAX_LOADED_MODELS  số model giữ trong bộ nhớ cùng lúc        (mặc định 2)
  DEMO_PRELOAD            danh sách model nạp sẵn, cách nhau dấu phẩy
  DEMO_QUEUE_TIMEOUT      số giây chờ tối đa khi GPU đang bận       (mặc định 300)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import demo as core  # noqa: E402  (src/demo.py)
from correction_policy import POLICY_VERSION, review_correction  # noqa: E402
from document_ocr import (  # noqa: E402
    MAX_DOCUMENT_BYTES, MAX_IMAGE_BYTES, MAX_PAGES, DocumentError, DocumentPage,
    parse_region, recognize_lines, render_document,
)

log = logging.getLogger("fin-ocrfix.api")

MAX_LINES = 20
MAX_CHARS_PER_LINE = 600


class Settings:
    dtype: str = os.environ.get("DEMO_DTYPE", "auto")
    max_loaded_models: int = int(os.environ.get("DEMO_MAX_LOADED_MODELS", "2"))
    preload: list[str] = [m.strip() for m in os.environ.get("DEMO_PRELOAD", "").split(",") if m.strip()]
    queue_timeout: float = float(os.environ.get("DEMO_QUEUE_TIMEOUT", "300"))


settings = Settings()

# Chỉ một yêu cầu được dùng GPU tại một thời điểm; yêu cầu khác xếp hàng.
_inference_lock = threading.Lock()
_preload_state: dict[str, Any] = {"running": False, "done": [], "failed": {}}


# --------------------------------------------------------------------------------------
# Tiện ích
# --------------------------------------------------------------------------------------
def _is_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return "out of memory" in str(exc).lower()


def _run_one(model: str, lines: list[str], lang: str) -> list[str]:
    """Chạy một mô hình; nếu tràn VRAM thì giải phóng toàn bộ cache và thử lại một lần."""
    try:
        return core.run_model_on_lines(model, lines, lang=lang, dtype=settings.dtype)
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc):
            raise
        log.warning("Tràn bộ nhớ GPU khi chạy %s, giải phóng cache và thử lại.", model)
        core.unload_models(keep=0)
        return core.run_model_on_lines(model, lines, lang=lang, dtype=settings.dtype)


def _friendly_error(model: str, exc: BaseException) -> str:
    text = str(exc)
    if _is_oom(exc):
        return f"{model}: GPU không đủ bộ nhớ. Bỏ bớt mô hình hoặc chạy với DEMO_MAX_LOADED_MODELS=1."
    if "offline" in text.lower() or "couldn't connect" in text.lower() or "connection" in text.lower():
        return f"{model}: chưa tải được checkpoint. Kiểm tra mạng rồi chạy lại để tải về."
    return f"{model}: {type(exc).__name__}: {text[:300]}"


def _tesseract_version() -> str | None:
    if core.configure_tesseract() is None:
        return None
    try:
        import pytesseract

        return str(pytesseract.get_tesseract_version())
    except Exception:  # noqa: BLE001
        return None


def _runtime_info() -> dict[str, Any]:
    info: dict[str, Any] = {"device": "cpu", "gpu": None, "torch": None, "transformers": None}
    try:
        import torch
        import transformers

        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def _preload(models: list[str]) -> None:
    _preload_state["running"] = True
    for model in models:
        lang = "vi" if model in core.AVAILABLE_MODELS["vi"] else "en"
        try:
            with _inference_lock:
                t0 = time.time()
                _run_one(model, ["khởi động" if lang == "vi" else "warm up"], lang)
            _preload_state["done"].append(model)
            log.info("Đã nạp sẵn %s (%.1fs)", model, time.time() - t0)
        except Exception as exc:  # noqa: BLE001
            _preload_state["failed"][model] = _friendly_error(model, exc)
            log.warning("Không nạp sẵn được %s: %s", model, exc)
    _preload_state["running"] = False


@asynccontextmanager
async def lifespan(_: FastAPI):
    core.MAX_LOADED_MODELS = max(1, settings.max_loaded_models)
    if settings.preload:
        threading.Thread(target=_preload, args=(settings.preload,), daemon=True).start()
    yield
    core.unload_models(keep=0)


app = FastAPI(title="fin-ocrfix demo API", version="1.0", lifespan=lifespan)


# --------------------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------------------
class CorrectRequest(BaseModel):
    lang: Literal["vi", "en"]
    text: str = Field(..., description="Văn bản OCR, mỗi dòng một câu.")
    target: str | None = Field(None, description="Đáp án (tuỳ chọn), cùng số dòng với text.")
    models: list[str] = Field(..., min_length=1, max_length=6)
    conservative: bool = False


# --------------------------------------------------------------------------------------
# Endpoint
# --------------------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        **_runtime_info(),
        "dtype": settings.dtype,
        "tesseract": _tesseract_version(),
        "tesseract_languages": [lang for lang in core.tesseract_languages() if lang in ("vie", "eng")],
        "loaded": core.loaded_model_keys(),
        "max_loaded_models": core.MAX_LOADED_MODELS,
        "busy": _inference_lock.locked(),
        "preload": _preload_state,
        "limits": {"max_lines": MAX_LINES, "max_chars_per_line": MAX_CHARS_PER_LINE,
                   "max_document_bytes": MAX_DOCUMENT_BYTES, "max_image_bytes": MAX_IMAGE_BYTES,
                   "max_pages": MAX_PAGES},
    }


@app.get("/api/models")
def models() -> dict[str, Any]:
    loaded = " ".join(core.loaded_model_keys())
    out: dict[str, Any] = {"defaults": core.DEFAULT_MODELS, "models": {}}
    for lang, ids in core.AVAILABLE_MODELS.items():
        out["models"][lang] = [
            {
                "id": m,
                **{k: v for k, v in core.MODEL_INFO[m].items() if k != "hf_repo"},
                "downloaded": core.is_model_downloaded(m),
                "loaded": m == "baseline" or (core.MODEL_INFO[m]["hf_repo"] or "") in loaded,
            }
            for m in ids
        ]
    return out


@app.get("/api/examples")
def examples() -> dict[str, Any]:
    return {
        lang: [{"title": t, "source": s, "target": g} for t, s, g in items]
        for lang, items in core.EXAMPLES.items()
    }


@app.post("/api/correct")
def correct(req: CorrectRequest) -> dict[str, Any]:
    lines = core.split_input_lines(req.text)
    if not lines:
        raise HTTPException(422, "Chưa có văn bản OCR. Dán ít nhất một dòng hoặc chọn một ví dụ.")
    if len(lines) > MAX_LINES:
        raise HTTPException(422, f"Tối đa {MAX_LINES} dòng mỗi lần chạy (đang có {len(lines)}).")
    long_lines = [i + 1 for i, ln in enumerate(lines) if len(ln) > MAX_CHARS_PER_LINE]
    if long_lines:
        raise HTTPException(
            422, f"Dòng {', '.join(map(str, long_lines))} dài quá {MAX_CHARS_PER_LINE} ký tự. Tách thành nhiều dòng."
        )

    unknown = [m for m in req.models if m not in core.AVAILABLE_MODELS[req.lang]]
    if unknown:
        raise HTTPException(422, f"Mô hình không dùng được cho '{req.lang}': {', '.join(unknown)}.")

    warnings: list[str] = []
    targets = core.split_input_lines(req.target or "")
    if targets and len(targets) != len(lines):
        raise HTTPException(422, f"Đáp án có {len(targets)} dòng, OCR có {len(lines)} dòng. Kiểm tra lại trước khi chấm.")

    if not _inference_lock.acquire(timeout=settings.queue_timeout):
        raise HTTPException(503, "Máy chủ mô hình đang bận quá lâu. Thử lại sau ít phút.")
    try:
        results = []
        for model in dict.fromkeys(req.models):  # bỏ trùng, giữ thứ tự
            t0 = time.time()
            entry: dict[str, Any] = {"model": model, "name": core.MODEL_INFO[model]["name"]}
            try:
                preds = _run_one(model, lines, req.lang)
                if len(preds) != len(lines):
                    raise RuntimeError(f"trả về {len(preds)} dòng, cần {len(lines)}")
                entry.update(
                    predictions=preds,
                    stats=[
                        core.line_stats(s, p, targets[i] if targets else None)
                        for i, (s, p) in enumerate(zip(lines, preds))
                    ],
                    error=None,
                    load_seconds=round(core.last_load_seconds(), 2),
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("Lỗi khi chạy %s", model)
                entry.update(predictions=None, stats=None, error=_friendly_error(model, exc))
            entry["seconds"] = round(time.time() - t0, 2)
            results.append(entry)
            if req.conservative and entry.get("predictions") is not None and model != "baseline":
                decisions = [review_correction(s, p) for s, p in zip(lines, entry["predictions"])]
                results.append({
                    "model": f"{model}::{POLICY_VERSION}",
                    "name": f"{entry['name']} · lọc thận trọng",
                    "predictions": [d.text for d in decisions],
                    "stats": [core.line_stats(s, d.text, targets[i] if targets else None)
                              for i, (s, d) in enumerate(zip(lines, decisions))],
                    "policy": POLICY_VERSION,
                    "accepted": [d.accepted for d in decisions],
                    "abstention_reasons": [list(d.reasons) for d in decisions],
                    "error": None, "seconds": 0.0, "load_seconds": 0.0,
                })
    finally:
        _inference_lock.release()

    return {"mode": "live", "lang": req.lang, "lines": lines, "targets": targets or None,
            "results": results, "warnings": warnings}


def _render_upload(file: UploadFile, page: int) -> DocumentPage:
    try:
        return render_document(file.file.read(MAX_DOCUMENT_BYTES + 1), page)
    except DocumentError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@app.post("/api/document")
def document(file: UploadFile = File(...), page: int = Form(1, ge=1)) -> dict[str, Any]:
    return _render_upload(file, page).preview(file.filename or "Tài liệu")


@app.post("/api/ocr")
def ocr(file: UploadFile = File(...), lang: Literal["vi", "en"] = Form("vi"),
        page: int = Form(1, ge=1), region: str | None = Form(None)) -> dict[str, Any]:
    if _tesseract_version() is None:
        raise HTTPException(
            503,
            "Máy chủ chưa cài Tesseract OCR nên chưa đọc được ảnh. Cài Tesseract kèm gói tiếng Việt, "
            "hoặc dán văn bản trực tiếp.",
        )
    required = "vie" if lang == "vi" else "eng"
    if required not in core.tesseract_languages():
        raise HTTPException(503, f"Tesseract chưa có gói '{required}'. Cài thêm gói ngôn ngữ trước khi OCR.")
    rendered = _render_upload(file, page)
    try:
        return recognize_lines(rendered, lang, parse_region(region))
    except DocumentError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Tesseract lỗi: {exc}. Kiểm tra đã cài gói ngôn ngữ '{lang}'.") from exc


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="API mô hình cho demo fin-ocrfix.")
    parser.add_argument("--host", default=os.environ.get("DEMO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("DEMO_PORT", "8000")))
    parser.add_argument("--dtype", choices=("auto", "fp16", "bf16", "fp32"), default=settings.dtype)
    parser.add_argument("--max-loaded-models", type=int, default=settings.max_loaded_models)
    parser.add_argument("--preload", default=",".join(settings.preload),
                        help="Danh sách model nạp sẵn, ví dụ: bmd1905/vietnamese-correction-v2,grammarly/coedit-large")
    args = parser.parse_args(argv)

    settings.dtype = args.dtype
    settings.max_loaded_models = args.max_loaded_models
    settings.preload = [m.strip() for m in args.preload.split(",") if m.strip()]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # Bớt log mỗi lần huggingface_hub hỏi máy chủ, để các dòng quan trọng dễ thấy.
    for noisy in ("httpx", "httpx2", "huggingface_hub", "urllib3", "kernels"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
