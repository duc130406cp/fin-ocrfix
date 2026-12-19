#!/usr/bin/env python3
# API FastAPI phục vụ OCR, sửa lỗi và duyệt chỉnh sửa cho giao diện demo Next.js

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
import ocr_engines  # noqa: E402
from correction_policy import POLICY_VERSION, review_correction  # noqa: E402
from metrics import normalize_text  # noqa: E402
from document_ocr import (  # noqa: E402
    MAX_DOCUMENT_BYTES, MAX_IMAGE_BYTES, MAX_PAGES, DocumentError, DocumentPage,
    bypass_reasons, parse_region, recognize_lines, render_document,
)
from review import DEFAULT_CONFIG, apply_decisions, review_edits, split_edits  # noqa: E402
from fastapi.responses import Response  # noqa: E402
from fin2 import service as fin2_service  # noqa: E402
from fin2.export import build_report_html, build_report_pdf, build_workbook  # noqa: E402
from fin2.normalize import detect_separator, parse_number  # noqa: E402
from fin2.sessions import MAX_BYTES as SESSION_MAX_BYTES, DocumentStore, SessionError  # noqa: E402

log = logging.getLogger("fin-ocrfix.api")

BATCH_LINES = 20
MAX_LINES = 2000
MAX_CHARS_PER_LINE = 600
MAX_EXPORT_CHARS_PER_LINE = 4 * MAX_CHARS_PER_LINE


class Settings:
    dtype: str = os.environ.get("DEMO_DTYPE", "auto")
    max_loaded_models: int = int(os.environ.get("DEMO_MAX_LOADED_MODELS", "2"))
    preload: list[str] = [m.strip() for m in os.environ.get("DEMO_PRELOAD", "").split(",") if m.strip()]
    queue_timeout: float = float(os.environ.get("DEMO_QUEUE_TIMEOUT", "300"))
    ocr_engine: dict[str, str] = {
        "vi": os.environ.get("DEMO_OCR_ENGINE", "rapidocr+vietocr"),
        "en": os.environ.get("DEMO_OCR_ENGINE", "rapidocr"),
    }


settings = Settings()
OCR_ENGINE_OPTIONS = {"vi": ["rapidocr+vietocr", "rapidocr", "tesseract"], "en": ["rapidocr", "tesseract"]}

# Chỉ một yêu cầu được dùng GPU tại một thời điểm; yêu cầu khác xếp hàng.
_inference_lock = threading.Lock()
_preload_state: dict[str, Any] = {"running": False, "done": [], "failed": {}}
_preload_lock = threading.Lock()


# Tiện ích
def _is_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return "out of memory" in str(exc).lower()


def _run_one(model: str, lines: list[str], lang: str) -> list[str]:
    # Chạy một mô hình; nếu tràn VRAM thì giải phóng toàn bộ cache và thử lại một lần
    try:
        return core.run_model_on_lines(model, lines, lang=lang, dtype=settings.dtype, save_scores=True)
    except Exception as exc:  # noqa: BLE001
        if not _is_oom(exc):
            raise
        log.warning("Tràn bộ nhớ GPU khi chạy %s, giải phóng cache và thử lại.", model)
        core.unload_models(keep=0)
        return core.run_model_on_lines(model, lines, lang=lang, dtype=settings.dtype, save_scores=True)


def _friendly_error(model: str, exc: BaseException) -> str:
    text = str(exc)
    if _is_oom(exc):
        return f"{model}: GPU không đủ bộ nhớ. Bỏ bớt mô hình hoặc chạy với DEMO_MAX_LOADED_MODELS=1."
    if "offline" in text.lower() or "couldn't connect" in text.lower() or "connection" in text.lower():
        return f"{model}: chưa tải được checkpoint. Kiểm tra mạng rồi chạy lại để tải về."
    return f"{model}: {type(exc).__name__}: {text[:300]}"


def _tesseract_version() -> str | None:
    with ocr_engines.TESSERACT_LOCK:
        if core.configure_tesseract() is None:
            return None
        try:
            import pytesseract

            return str(pytesseract.get_tesseract_version())
        except Exception:  # noqa: BLE001
            return None


def _tesseract_languages() -> list[str]:
    with ocr_engines.TESSERACT_LOCK:
        return core.tesseract_languages()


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


def _warm_ocr() -> None:
    # Nạp sẵn PP-OCRv5 và VietOCR để trang đầu tiên không phải chờ
    if not fin2_service.paddle_available():
        return
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (640, 80), "white")
    ImageDraw.Draw(image).text((20, 30), "Doanh thu thuan 2024", fill="black")
    try:
        t0 = time.time()
        fin2_service.ocr_words(image, "vi", "pp-ocrv5+vietocr")
        log.info("Đã nạp sẵn bộ OCR (%.1fs)", time.time() - t0)
    except Exception as exc:  # noqa: BLE001
        log.warning("Không nạp sẵn được bộ OCR: %s", exc)


def _preload(models: list[str]) -> None:
    with _preload_lock:
        _preload_state["running"] = True
    for model in models:
        lang = "vi" if model in core.AVAILABLE_MODELS["vi"] else "en"
        try:
            with _inference_lock:
                t0 = time.time()
                _run_one(model, ["khởi động" if lang == "vi" else "warm up"], lang)
            with _preload_lock:
                _preload_state["done"].append(model)
            log.info("Đã nạp sẵn %s (%.1fs)", model, time.time() - t0)
        except Exception as exc:  # noqa: BLE001
            with _preload_lock:
                _preload_state["failed"][model] = _friendly_error(model, exc)
            log.warning("Không nạp sẵn được %s: %s", model, exc)
    with _inference_lock:
        _warm_ocr()
    with _preload_lock:
        _preload_state["running"] = False


@asynccontextmanager
async def lifespan(_: FastAPI):
    core.MAX_LOADED_MODELS = max(1, settings.max_loaded_models)
    if settings.preload:
        # Nhập transformers trước khi mở luồng: nhập song song từ hai luồng có thể lỗi
        import transformers

        _ = transformers.AutoModelForSeq2SeqLM, transformers.AutoTokenizer
        threading.Thread(target=_preload, args=(settings.preload,), daemon=True).start()
    yield
    core.unload_models(keep=0)


app = FastAPI(title="fin-ocrfix demo API", version="1.0", lifespan=lifespan)


# Schema
class OCRWord(BaseModel):
    text: str
    conf: float | None = Field(None, ge=-1, le=100, allow_inf_nan=False)


class OCRLine(BaseModel):
    text: str
    words: list[OCRWord]


class CorrectRequest(BaseModel):
    lang: Literal["vi", "en"]
    text: str = Field(..., description="Văn bản OCR, mỗi dòng một câu.")
    target: str | None = Field(None, description="Đáp án (tuỳ chọn), cùng số dòng với text.")
    models: list[str] = Field(default_factory=lambda: ["byt5-base-ocr"], min_length=1, max_length=6)
    conservative: bool = False
    mode: Literal["ocr", "grammar"] = "ocr"
    line_boxes: list[OCRLine] | None = None


class ExportRequest(BaseModel):
    source: str
    prediction: str
    decisions: dict[str, Literal["accept", "reject"]] = Field(
        default_factory=dict, description="Quyết định cuối theo edit_id, kể cả chỉnh sửa đã chọn sẵn."
    )


# Endpoint
def _ocr_ready() -> dict[str, bool]:
    try:
        ocr_engines.vietocr_weights()
        vietocr = True
    except ocr_engines.EngineUnavailable:
        vietocr = False
    return {"paddle": fin2_service.paddle_available(), "vietocr": vietocr}


@app.get("/api/health")
def health() -> dict[str, Any]:
    with _preload_lock:
        preload = {"running": _preload_state["running"], "done": list(_preload_state["done"]),
                   "failed": dict(_preload_state["failed"])}
    return {
        "status": "ok",
        **_runtime_info(),
        "dtype": settings.dtype,
        "tesseract": _tesseract_version(),
        "tesseract_languages": [lang for lang in _tesseract_languages() if lang in ("vie", "eng")],
        "ocr_engines": {"default": settings.ocr_engine, "options": OCR_ENGINE_OPTIONS},
        "ocr_ready": _ocr_ready(),
        "loaded": core.loaded_model_keys(),
        "max_loaded_models": core.MAX_LOADED_MODELS,
        "busy": _inference_lock.locked(),
        "preload": preload,
        "limits": {"max_lines": MAX_LINES, "max_chars_per_line": MAX_CHARS_PER_LINE,
                   "batch_lines": BATCH_LINES,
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

    unknown = [m for m in req.models if m not in core.AVAILABLE_MODELS[req.lang] or
               req.mode not in core.MODEL_CATALOG[m]["modes"]]
    if unknown:
        raise HTTPException(422, f"Mô hình không dùng được cho '{req.lang}/{req.mode}': {', '.join(unknown)}.")

    warnings: list[str] = []
    word_rows = None
    if req.line_boxes is not None:
        boxes = [box for box in req.line_boxes if box.text.strip()]
        if len(boxes) != len(lines) or any(normalize_text(box.text) != normalize_text(line)
                                         for box, line in zip(boxes, lines)):
            raise HTTPException(422, "Các dòng OCR không khớp văn bản nguồn.")
        word_rows = [[{**word.model_dump(), "text": normalize_text(word.text)} for word in box.words]
                     for box in boxes]
        if any([word["text"] for word in words] != line.split() for words, line in zip(word_rows, lines)):
            raise HTTPException(422, "Các từ OCR không khớp văn bản nguồn.")
    bypass = [bypass_reasons(line) if req.mode == "ocr" else [] for line in lines]
    line_reviews = []
    for index, reasons in enumerate(bypass):
        values = [word["conf"] for word in word_rows[index]] if word_rows is not None else []
        known = [value for value in values if value is not None and value >= 0]
        line_reviews.append({"bypass": bool(reasons), "bypass_reasons": reasons,
                             "needs_review": bool(reasons) and (not known or len(known) != len(values) or
                                                                 min(known) < DEFAULT_CONFIG.ocr_low)})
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
            review_mode = core.MODEL_CATALOG[model].get("review_mode", req.mode)
            try:
                preds = list(lines)
                scores = [None] * len(lines)
                active = [i for i, reasons in enumerate(bypass) if not reasons]
                load_seconds = 0.0
                for start in range(0, len(active), BATCH_LINES):
                    indices = active[start:start + BATCH_LINES]
                    batch = _run_one(model, [lines[i] for i in indices], req.lang)
                    if len(batch) != len(indices):
                        raise RuntimeError(f"trả về {len(batch)} dòng, cần {len(indices)}")
                    batch_scores = core.last_edit_scores()
                    load_seconds += core.last_load_seconds()
                    for position, (index, prediction) in enumerate(zip(indices, batch)):
                        if len(prediction.splitlines()) > 1:
                            # Đầu ra nhiều dòng làm lệch toạ độ chỉnh sửa theo dòng; giữ nguyên OCR.
                            warnings.append(f"{model}: dòng {index + 1} trả về nhiều dòng, giữ nguyên OCR.")
                            continue
                        preds[index] = prediction
                        if len(batch_scores) == len(indices):
                            scores[index] = batch_scores[position]
                source_text, prediction_text = "\n".join(lines), "\n".join(preds)
                # Thiếu điểm chỉnh sửa thì để trống độ tin cậy mô hình.
                flat_scores = [score for src, pred, row in zip(lines, preds, scores)
                               for score in (row if row is not None else [None] * len(split_edits(src, pred)))]
                edits = review_edits(source_text, prediction_text, lang=req.lang, mode=review_mode,
                                     words=[word for words in word_rows for word in words] if word_rows is not None else None,
                                     edit_scores=flat_scores)
                entry.update(
                    predictions=preds,
                    source=source_text,
                    prediction=prediction_text,
                    review_edits=edits,
                    review_mode=review_mode,
                    review_text=apply_decisions(source_text, edits),
                    stats=[
                        core.line_stats(s, p, targets[i] if targets else None)
                        for i, (s, p) in enumerate(zip(lines, preds))
                    ],
                    error=None,
                    load_seconds=round(load_seconds, 2),
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("Lỗi khi chạy %s", model)
                entry.update(predictions=None, stats=None, review_edits=None, review_text=None,
                             error=_friendly_error(model, exc))
            entry["seconds"] = round(time.time() - t0, 2)
            results.append(entry)
            if req.conservative and entry.get("predictions") is not None and model != "baseline":
                decisions = [review_correction(s, p) for s, p in zip(lines, entry["predictions"])]
                filtered_edits = review_edits("\n".join(lines), "\n".join(d.text for d in decisions),
                                              lang=req.lang, mode=review_mode)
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
                    "review_edits": filtered_edits,
                    "review_text": apply_decisions("\n".join(lines), filtered_edits),
                    "source": "\n".join(lines), "prediction": "\n".join(d.text for d in decisions),
                })
    finally:
        _inference_lock.release()

    return {"mode": "live", "lang": req.lang, "lines": lines, "targets": targets or None,
            "results": results, "warnings": warnings, "line_reviews": line_reviews, "review_mode": req.mode}


@app.post("/api/export")
def export(req: ExportRequest) -> dict[str, Any]:
    # Văn bản cuối chỉ dựng từ source, prediction và quyết định; id lạ bị từ chối trong apply_decisions.
    for text in (req.source, req.prediction):
        lines = text.splitlines()
        if len(lines) > MAX_LINES or any(len(line) > MAX_EXPORT_CHARS_PER_LINE for line in lines):
            raise HTTPException(422, f"Văn bản xuất vượt giới hạn {MAX_LINES} dòng hoặc "
                                     f"{MAX_EXPORT_CHARS_PER_LINE} ký tự mỗi dòng.")
    edits = review_edits(req.source, req.prediction)
    try:
        text = apply_decisions(req.source, edits, req.decisions)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    pending = [edit for edit in edits if edit["touches_number"] and edit["id"] not in req.decisions]
    if pending:
        raise HTTPException(409, {"pending_number_edits": pending})
    return {"text": text, "decisions": req.decisions}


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
        page: int = Form(1, ge=1), region: str | None = Form(None),
        engine: Literal["tesseract", "rapidocr", "rapidocr+vietocr"] | None = Form(None),
        two_pass: bool = Form(True), deskew: bool = Form(False), denoise: bool = Form(False),
        binarise: bool = Form(False), tessdata_best: bool = Form(False)) -> dict[str, Any]:
    explicit_engine = engine is not None
    engine = engine or settings.ocr_engine[lang]
    if engine not in ocr_engines.ENGINES:
        raise HTTPException(500, f"DEMO_OCR_ENGINE không hợp lệ: {engine}")
    rendered = _render_upload(file, page)
    fallback = None

    def read() -> dict[str, Any]:
        if engine == "tesseract":
            prefix = f"{fallback}. " if fallback else ""
            if _tesseract_version() is None:
                raise HTTPException(503, prefix + "Máy chủ chưa cài Tesseract OCR nên chưa đọc được ảnh. "
                                    "Cài Tesseract kèm gói ngôn ngữ, hoặc dán văn bản trực tiếp.")
            required = "vie" if lang == "vi" else "eng"
            if not tessdata_best and required not in _tesseract_languages():
                raise HTTPException(503, prefix + f"Tesseract chưa có gói '{required}'. "
                                    "Cài thêm gói ngôn ngữ trước khi OCR.")
        else:
            ocr_engines.ensure(engine, lang)
        return recognize_lines(rendered, lang, parse_region(region), engine=engine, two_pass=two_pass,
                               deskew=deskew, denoise=denoise, binarise=binarise,
                               tessdata_best=tessdata_best, low_confidence=DEFAULT_CONFIG.ocr_low,
                               allow_fallback=False)

    if not _inference_lock.acquire(timeout=settings.queue_timeout):
        raise HTTPException(503, "Máy chủ mô hình đang bận quá lâu. Thử lại sau ít phút.")
    try:
        try:
            result = read()
        except ocr_engines.EngineUnavailable as exc:
            if explicit_engine:
                raise HTTPException(503, str(exc)) from exc
            fallback, engine = str(exc), "tesseract"
            log.warning("Chuyển sang Tesseract: %s", exc)
            result = read()
        result["engine_fallback"] = fallback
        return result
    except HTTPException:
        raise
    except DocumentError as exc:
        detail = f"{fallback}. {exc}" if fallback else str(exc)
        raise HTTPException(exc.status, detail) from exc
    except Exception as exc:  # noqa: BLE001
        detail = f"{engine} lỗi: {exc}"
        if fallback:
            detail = f"{fallback}. {detail}"
        raise HTTPException(500, detail) from exc
    finally:
        _inference_lock.release()


# Workbench: upload once, then work by document_id.
store = DocumentStore()


def _session_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except SessionError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


class ParseRequest(BaseModel):
    lang: Literal["vi", "en"] = "vi"
    engine: Literal["auto", "pdf-text", "pp-ocrv5", "pp-ocrv5+vietocr", "rapidocr", "rapidocr+vietocr", "tesseract"] = "auto"
    force: bool = False
    post_ocr: bool = True
    model: Literal["byt5-base-ocr", "qwen-0.8b", "rule", "none"] = "byt5-base-ocr"


class AuditRequest(BaseModel):
    mode: Literal["local", "hybrid"] = "local"
    pages: list[int] | None = None
    report_year: int | None = Field(None, ge=1990, le=2100)


class CellEdit(BaseModel):
    cell_id: str
    text: str = Field(..., max_length=64)


class CellEditRequest(BaseModel):
    edits: list[CellEdit] = Field(..., min_length=1, max_length=200)
    mode: Literal["local", "hybrid"] = "local"


@app.post("/api/document/upload")
def document_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    data = file.file.read(SESSION_MAX_BYTES + 1)
    session = _session_call(store.create, data, file.filename or "Tài liệu")
    store.prune()
    return session.model_dump()


@app.get("/api/document/{document_id}")
def document_session(document_id: str) -> dict[str, Any]:
    return _session_call(store.session, document_id).model_dump()


@app.get("/api/document/{document_id}/page/{page}/{variant}")
def document_page_image(document_id: str, page: int, variant: Literal["image", "thumb"]) -> Response:
    data = _session_call(store.png, document_id, page, variant == "thumb")
    return Response(data, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/document/{document_id}/page/{page}/parse")
def document_parse(document_id: str, page: int, req: ParseRequest) -> dict[str, Any]:
    if not _inference_lock.acquire(timeout=settings.queue_timeout):
        raise HTTPException(503, "Máy chủ đang bận quá lâu. Thử lại sau ít phút.")
    try:
        return _session_call(fin2_service.parse_page, store, document_id, page, lang=req.lang,
                             engine=req.engine, force=req.force, post_ocr=req.post_ocr and req.model != "none",
                             model=req.model if req.model != "none" else fin2_service.POST_OCR_MODEL).model_dump()
    finally:
        _inference_lock.release()


@app.post("/api/document/{document_id}/audit")
def document_audit(document_id: str, req: AuditRequest) -> dict[str, Any]:
    return _session_call(fin2_service.run_audit, store, document_id, mode=req.mode, pages=req.pages,
                         report_year=req.report_year).model_dump()


@app.post("/api/document/{document_id}/cells")
def document_cells(document_id: str, req: CellEditRequest) -> dict[str, Any]:
    # Apply manual cell edits to the cached parse and re-run the audit (all arithmetic in Python)
    edits = {edit.cell_id: edit.text for edit in req.edits}
    found = {cell.cell_id for parse in _session_call(store.all_parses, document_id)
             for table in parse.tables for row in table.rows for cell in row.cells}
    unknown = sorted(set(edits) - found)
    if unknown:
        raise HTTPException(422, f"Không tìm thấy ô: {', '.join(unknown[:5])}")
    values = {}
    for parse in store.all_parses(document_id):
        for table in parse.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.cell_id in edits:
                        text = edits[cell.cell_id].strip()
                        parsed = parse_number(text, table.thousands or detect_separator([text]))
                        if cell.col_index >= 3 and parsed is None and text:
                            raise HTTPException(422, f"'{text}' không phải số hợp lệ cho ô {cell.cell_id}.")
                        values[cell.cell_id] = (text, parsed.value if parsed else None)

    def apply(parse) -> bool:
        changed = False
        for table in parse.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.cell_id in values:
                        cell.corrected_text, cell.numeric_value = values[cell.cell_id]
                        changed = True
        return changed

    _session_call(store.edit_cells, document_id, apply)
    return _session_call(fin2_service.run_audit, store, document_id, mode=req.mode).model_dump()


def _document_export(document_id: str, format: Literal["xlsx", "html", "pdf"]) -> Response:
    session = store.session(document_id)
    parses = store.all_parses(document_id)
    audit = store.cached_audit(document_id)
    if audit is None:
        audit = fin2_service.run_audit(store, document_id, mode="local")
    if format == "xlsx":
        content = build_workbook(parses, audit)
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    else:
        html = build_report_html(parses, audit, session.name)
        content = html if format == "html" else build_report_pdf(html)
        media_type = "text/html" if format == "html" else "application/pdf"
    safe_id = "".join(c for c in document_id if c.isascii() and (c.isalnum() or c in "_-"))[:64]
    filename = f"{safe_id}-{'export' if format == 'xlsx' else 'report'}.{format}"
    return Response(content, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"',
                             "Cache-Control": "no-store"})


@app.get("/api/document/{document_id}/export.xlsx")
def document_export_xlsx(document_id: str) -> Response:
    return _session_call(_document_export, document_id, "xlsx")


@app.get("/api/document/{document_id}/report.html")
def document_report_html(document_id: str) -> Response:
    return _session_call(_document_export, document_id, "html")


@app.get("/api/document/{document_id}/report.pdf")
def document_report_pdf(document_id: str) -> Response:
    return _session_call(_document_export, document_id, "pdf")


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
