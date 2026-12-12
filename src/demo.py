#!/usr/bin/env python3
"""Lõi demo hậu xử lý lỗi OCR báo cáo tài chính (R2).

Module này không có giao diện. Nó chạy mô hình, tính nhãn cho từng dòng và quản lý cache model;
API FastAPI ở demo/api/app.py dùng lại các hàm ở đây, giao diện Next.js nằm ở demo/web/.
Chạy demo: xem demo/README.md.
"""

from __future__ import annotations

import sys
import threading
import time
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import metrics  # noqa: E402
import run_llm  # noqa: E402
import run_seq2seq_en  # noqa: E402
import run_seq2seq_vi  # noqa: E402

AVAILABLE_MODELS: dict[str, list[str]] = {
    "vi": [
        "baseline",
        "bmd1905/vietnamese-correction-v2",
        "nrl-ai/vn-spell-correction-small",
        "Qwen/Qwen3.5-2B (basic)",
        "Qwen/Qwen3.5-2B (strict)",
    ],
    "en": [
        "baseline",
        "grammarly/coedit-large",
        "Qwen/Qwen3.5-2B (basic)",
        "Qwen/Qwen3.5-2B (strict)",
    ],
}

DEFAULT_MODELS: dict[str, list[str]] = {
    "vi": ["baseline", "bmd1905/vietnamese-correction-v2", "nrl-ai/vn-spell-correction-small"],
    "en": ["baseline", "grammarly/coedit-large"],
}

# Mô tả ngắn cho giao diện. hf_repo: checkpoint trên Hugging Face (None = không cần tải).
MODEL_INFO: dict[str, dict[str, Any]] = {
    "baseline": {"name": "Không sửa", "family": "baseline", "hf_repo": None,
                 "note": "Giữ nguyên dòng OCR, dùng làm mốc so sánh."},
    "bmd1905/vietnamese-correction-v2": {"name": "BARTpho · bmd1905", "family": "seq2seq",
                                         "hf_repo": "bmd1905/vietnamese-correction-v2",
                                         "note": "Seq2seq tiếng Việt, ~0,4B tham số."},
    "nrl-ai/vn-spell-correction-small": {"name": "BARTpho · nrl-ai small", "family": "seq2seq",
                                         "hf_repo": "nrl-ai/vn-spell-correction-small",
                                         "note": "Seq2seq tiếng Việt, ~0,1B, train trên nhiễu kiểu OCR."},
    "grammarly/coedit-large": {"name": "CoEdIT large", "family": "seq2seq",
                               "hf_repo": "grammarly/coedit-large",
                               "note": "Seq2seq tiếng Anh (Flan-T5), sửa ngữ pháp."},
    "Qwen/Qwen3.5-2B (basic)": {"name": "Qwen3.5-2B · prompt basic", "family": "llm",
                                "hf_repo": "Qwen/Qwen3.5-2B",
                                "note": "LLM nhỏ, prompt cơ bản."},
    "Qwen/Qwen3.5-2B (strict)": {"name": "Qwen3.5-2B · prompt strict", "family": "llm",
                                 "hf_repo": "Qwen/Qwen3.5-2B",
                                 "note": "LLM nhỏ, prompt yêu cầu giữ nguyên số liệu (RQ4)."},
}

# Ví dụ lấy nguyên văn từ data/vi_dev.jsonl và data/en_dev.jsonl (không dùng tập test).
EXAMPLES: dict[str, list[tuple[str, str, str]]] = {
    "vi": [
        (
            "Lỗi số và dấu",
            "QUẦN TRỊ CÔNG TY NĂM 2O24\nphúc lợi trạng nô 20Z& của.",
            "QUẢN TRỊ CÔNG TY NĂM 2024\nphúc lợi trong năm 2024 của",
        ),
        (
            "Lỗi dấu và ký tự",
            "Thách thức đối vôi ngành khai thác cảng biến:\n"
            "kịp thời các rùi rộ và bất:cận trong quản lý điều hành, duy trì hòạt động ổn đính của công tự.",
            "Thách thức đối với ngành khai thác cảng biển:\n"
            "kịp thời các rủi ro và bất cập trong quản lý điều hành, duy trì hoạt động ổn định của công ty.",
        ),
        (
            "Dòng đã đúng",
            "40.3 Điều chỉnh lại lãi cơ bản trên cổ phiếu cho cho năm kết thúc ngày 31 tháng 12 năm 2023\n"
            "phần theo Giấy chứng nhận đăng ký doanh nghiệp số 1400384433 lần đầu ngày 1 tháng 8",
            "40.3 Điều chỉnh lại lãi cơ bản trên cổ phiếu cho cho năm kết thúc ngày 31 tháng 12 năm 2023\n"
            "phần theo Giấy chứng nhận đăng ký doanh nghiệp số 1400384433 lần đầu ngày 1 tháng 8",
        ),
    ],
    "en": [
        (
            "Number and character errors",
            "of Shareholders,’in the second, phase of 2024, the\\Compaty paid:70% of tHe vatlable honus based on the EBITDA",
            "of Shareholders, in the second phase of 2024, the Company paid 70% of the variable bonus based on the EBITDA",
        ),
        (
            "Split and merged words",
            "The financial statemeitts of the assockates dre prepared for the.sarvie'reporting period anc use,",
            "The financial statements of the associates are prepared for the same reporting period and use",
        ),
        (
            "Already-correct lines",
            "14. REPORT OF THE BOARD OF DIRECTORS\n"
            "Circular 53 applies to credit institutions, foreign bank branches, and customers facing",
            "14. REPORT OF THE BOARD OF DIRECTORS\n"
            "Circular 53 applies to credit institutions, foreign bank branches, and customers facing",
        ),
    ],
}

# --------------------------------------------------------------------------------------
# Cache model (LRU): giữ tối đa N model trong bộ nhớ để không tràn VRAM.
# --------------------------------------------------------------------------------------
_MODEL_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_CACHE_LOCK = threading.RLock()
MAX_LOADED_MODELS = 2
_RUN_TIMING = threading.local()


def _free_accelerator_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def unload_models(keep: int = 0) -> list[str]:
    """Bỏ các model dùng lâu nhất cho tới khi chỉ còn `keep` model. Trả về các key đã bỏ."""
    removed: list[str] = []
    with _CACHE_LOCK:
        while len(_MODEL_CACHE) > max(keep, 0):
            key, _ = _MODEL_CACHE.popitem(last=False)
            removed.append(key)
    if removed:
        _free_accelerator_memory()
    return removed


def loaded_model_keys() -> list[str]:
    with _CACHE_LOCK:
        return list(_MODEL_CACHE.keys())


def _cached(key: str, loader) -> Any:
    with _CACHE_LOCK:
        if key in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(key)
            return _MODEL_CACHE[key]
    # Nhường chỗ trước khi load model mới.
    unload_models(keep=MAX_LOADED_MODELS - 1)
    started = time.perf_counter()
    value = loader()
    _RUN_TIMING.load_seconds = getattr(_RUN_TIMING, "load_seconds", 0.0) + time.perf_counter() - started
    with _CACHE_LOCK:
        _MODEL_CACHE[key] = value
        _MODEL_CACHE.move_to_end(key)
    return value


def _get_vi_seq2seq(model_id: str, dtype: str = "auto"):
    return _cached(
        f"vi_seq2seq::{model_id}::{dtype}",
        lambda: run_seq2seq_vi.load_model_and_tokenizer(model_id, dtype_arg=dtype),
    )


def _get_en_seq2seq(model_id: str, dtype: str = "auto"):
    # run_seq2seq_en.load_seq2seq_model_and_tokenizer -> (model, tokenizer, loaded_class, dtype)
    return _cached(
        f"en_seq2seq::{model_id}::{dtype}",
        lambda: run_seq2seq_en.load_seq2seq_model_and_tokenizer(model_id, dtype_arg=dtype),
    )


def _get_llm(model_id: str, dtype: str = "auto"):
    return _cached(
        f"llm::{model_id}::{dtype}",
        lambda: run_llm.load_model_and_tokenizer(model_id, dtype_arg=dtype),
    )


def is_model_downloaded(model_label: str) -> bool:
    """True nếu checkpoint đã có trong cache Hugging Face (không cần tải khi chạy lần đầu)."""
    repo = MODEL_INFO.get(model_label, {}).get("hf_repo")
    if repo is None:
        return True
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(repo, "config.json")
        return isinstance(path, str)
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------------------
# Tesseract
# --------------------------------------------------------------------------------------
def find_tesseract() -> str | None:
    """Đường dẫn tesseract: biến TESSERACT_CMD, PATH, rồi thư mục cài mặc định trên Windows.

    Bộ cài Tesseract cho Windows (UB-Mannheim) không tự thêm vào PATH nên phải tự tìm.
    """
    import os
    import shutil

    candidates = [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract")]
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"), os.environ.get("LOCALAPPDATA")):
        if base:
            candidates.append(os.path.join(base, "Tesseract-OCR", "tesseract.exe"))
            candidates.append(os.path.join(base, "Programs", "Tesseract-OCR", "tesseract.exe"))
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def configure_tesseract() -> str | None:
    """Trỏ pytesseract tới tesseract tìm được. Trả về đường dẫn, hoặc None nếu chưa cài."""
    path = find_tesseract()
    if path is None:
        return None
    try:
        import os
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = path
        local_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "fin-ocrfix/tessdata"
        if (local_data / "eng.traineddata").exists():
            os.environ.setdefault("TESSDATA_PREFIX", str(local_data))
    except ImportError:
        return None
    return path


def tesseract_languages() -> list[str]:
    """Các gói ngôn ngữ Tesseract đã cài (rỗng nếu chưa cài Tesseract)."""
    if configure_tesseract() is None:
        return []
    try:
        import pytesseract

        return sorted(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        return []


# --------------------------------------------------------------------------------------
# Chạy mô hình
# --------------------------------------------------------------------------------------
def ocr_image_to_text(image, lang: str = "vi") -> str:
    """Chạy Tesseract OCR trên ảnh đầu vào (PIL Image hoặc đường dẫn ảnh)."""
    if image is None:
        return ""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Thiếu thư viện pytesseract hoặc Pillow để chạy OCR ảnh."
        ) from exc
    if configure_tesseract() is None:
        raise RuntimeError("Chưa cài Tesseract OCR.")
    tess_lang = "vie" if lang == "vi" else "eng"
    if tess_lang not in tesseract_languages():
        raise RuntimeError(
            f"Tesseract chưa có gói ngôn ngữ '{tess_lang}'. Cài thêm {tess_lang}.traineddata vào thư mục tessdata."
        )

    img = Image.open(image) if isinstance(image, (str, Path)) else image
    raw = pytesseract.image_to_string(img, lang=tess_lang, config="--psm 6", timeout=30)
    lines = [
        unicodedata.normalize("NFC", line.strip())
        for line in raw.splitlines()
        if line.strip()
    ]
    return "\n".join(lines)


def split_input_lines(text: str) -> list[str]:
    return [
        unicodedata.normalize("NFC", line.strip())
        for line in text.splitlines()
        if line.strip()
    ]


def run_model_on_lines(
    model_label: str,
    lines: list[str],
    lang: str,
    dtype: str = "auto",
    max_new_tokens: int = 256,
) -> list[str]:
    _RUN_TIMING.load_seconds = 0.0
    if not lines:
        return []
    if model_label == "baseline":
        return [metrics.normalize_text(line) for line in lines]

    if model_label in ("bmd1905/vietnamese-correction-v2", "nrl-ai/vn-spell-correction-small"):
        model, tokenizer, _, device = _get_vi_seq2seq(model_label, dtype=dtype)
        max_len = run_seq2seq_vi.default_max_input_length(model_label)
        return run_seq2seq_vi.generate_batch(
            model=model,
            tokenizer=tokenizer,
            sources=lines,
            device=device,
            max_input_length=max_len,
            max_new_tokens=max_new_tokens,
        )

    if model_label == "grammarly/coedit-large":
        model, tokenizer, _, _ = _get_en_seq2seq(model_label, dtype=dtype)
        prefix = run_seq2seq_en.DEFAULT_COEDIT_PREFIX
        raw = run_seq2seq_en.generate_seq2seq_batch(
            model=model,
            tokenizer=tokenizer,
            sources=lines,
            prefix=prefix,
            max_new_tokens=max_new_tokens,
            max_source_length=512,
        )
        return [run_seq2seq_en.postprocess_seq2seq_output(r, prefix=prefix)[0] for r in raw]

    if model_label.startswith("Qwen/Qwen3.5-2B"):
        variant = "strict" if "strict" in model_label else "basic"
        prompt_path = ROOT / "prompts" / f"{lang}_{variant}.txt"
        template = prompt_path.read_text(encoding="utf-8")
        prompts = [run_llm.fill_prompt(template, s) for s in lines]
        model, tokenizer, _, _, is_multimodal = _get_llm("Qwen/Qwen3.5-2B", dtype=dtype)
        outputs = run_llm.generate_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            is_multimodal=is_multimodal,
            max_new_tokens=max_new_tokens,
        )
        return [run_llm.postprocess_output(clean)[0] for _, clean in outputs]

    raise ValueError(f"Mô hình không được hỗ trợ: {model_label}")


def last_load_seconds() -> float:
    return float(getattr(_RUN_TIMING, "load_seconds", 0.0))


# --------------------------------------------------------------------------------------
# Nhãn cho từng dòng & bảng tóm tắt (dùng metric của R5 để thống nhất với báo cáo)
# --------------------------------------------------------------------------------------
def line_stats(source: str, prediction: str, target: str | None = None) -> dict[str, Any]:
    """Nhãn cho một dòng: đổi gì, có đổi số không, và (nếu có đáp án) tốt lên hay tệ đi."""
    src = metrics.normalize_text(source)
    pred = metrics.normalize_text(prediction)
    numbers = metrics.number_diagnostics(src, pred, target)
    stats: dict[str, Any] = {
        "changed": pred != src,
        **numbers,
        "numbers_fixed": numbers["numbers_restored"],
        "numbers_wrong": numbers["numbers_remaining_wrong"],
        "exact": None,
        "worse_than_ocr": None,
        "corrupted_clean": None,
        "cer_ocr": None,
        "cer_pred": None,
    }
    if target is not None:
        tgt = metrics.normalize_text(target)
        cer_src, cer_pred = metrics.line_cer(src, tgt), metrics.line_cer(pred, tgt)
        stats.update(
            exact=pred == tgt,
            worse_than_ocr=cer_pred > cer_src,
            corrupted_clean=(src == tgt and pred != tgt),
            cer_ocr=round(cer_src, 4),
            cer_pred=round(cer_pred, 4),
        )
    return stats


def compare_outputs(
    source_lines: list[str],
    model_outputs: dict[str, list[str]],
    target_lines: list[str] | None = None,
) -> list[list[str]]:
    """Bảng tóm tắt: [Mô hình, Văn bản sau sửa, Dòng thay đổi, Giữ số liệu (so với OCR), Khớp đáp án]."""
    rows: list[list[str]] = []
    src_nums = [metrics.extract_numbers(line) for line in source_lines]
    n_num_lines = sum(1 for nums in src_nums if nums)
    has_target = bool(target_lines) and len(target_lines) == len(source_lines)

    for model_name, preds in model_outputs.items():
        changed = sum(
            1
            for s, p in zip(source_lines, preds)
            if metrics.normalize_text(s) != metrics.normalize_text(p)
        )
        if n_num_lines > 0:
            kept = sum(
                1
                for s_nums, p in zip(src_nums, preds)
                if s_nums and metrics.extract_numbers(p) == s_nums
            )
            num_status = f"{kept}/{n_num_lines}"
        else:
            num_status = "-"
        if has_target:
            exact = sum(
                1
                for p, t in zip(preds, target_lines)
                if metrics.normalize_text(p) == metrics.normalize_text(t)
            )
            exact_status = f"{exact}/{len(source_lines)}"
        else:
            exact_status = "-"
        rows.append(
            [model_name, "\n".join(preds), f"{changed}/{len(source_lines)}", num_status, exact_status]
        )
    return rows


if __name__ == "__main__":
    print(
        "Demo đã chuyển sang Next.js + FastAPI. Xem hướng dẫn chạy ở demo/README.md:\n"
        "  python demo/api/app.py          # API mô hình (cổng 8000)\n"
        "  cd demo/web && npm run dev      # giao diện (cổng 3000)"
    )
