"""Danh mục và bộ nạp mô hình cho ứng dụng; checkpoint của nhóm cấu hình qua biến môi trường."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HUB_BYT5_BASE = "duc130406cp/fin-ocrfix-byt5-base"
HUB_BYT5_OCR = "duc130406cp/fin-ocrfix-byt5-base-ocr"
HUB_QWEN = "duc130406cp/fin-ocrfix-qwen3.5-0.8b"


def checkpoint_path(env: str, local: str, hub: str | None = None) -> str:
    """Biến môi trường, rồi thư mục checkpoints/ trong repo, rồi id trên Hugging Face Hub."""
    if os.environ.get(env):
        return os.environ[env]
    path = ROOT / "checkpoints" / local
    return str(path) if path.is_dir() or hub is None else hub


def resolve_dtype(entry: dict[str, Any], requested: str = "auto") -> str:
    import torch

    if entry["dtype_rule"] == "t5":
        return "bf16" if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else "fp32"
    return requested


def load_byt5(entry: dict[str, Any], dtype: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from train_common import attach_saved_dsc

    path = entry["path"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "right"
    model = AutoModelForSeq2SeqLM.from_pretrained(
        path, torch_dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[dtype]
    ).to(device)
    attach_saved_dsc(model, path)
    model.eval()
    return model, tokenizer, dtype, device


def load_vi(entry: dict[str, Any], dtype: str):
    from run_seq2seq_vi import load_model_and_tokenizer

    return load_model_and_tokenizer(entry["path"], dtype_arg=dtype)


def load_en(entry: dict[str, Any], dtype: str):
    from run_seq2seq_en import load_seq2seq_model_and_tokenizer

    return load_seq2seq_model_and_tokenizer(entry["path"], dtype_arg=dtype)


def load_qwen(entry: dict[str, Any], dtype: str):
    from run_llm import load_model_and_tokenizer

    if (Path(entry["path"]) / "adapter_config.json").is_file():
        raise ValueError("Danh mục ứng dụng cần checkpoint Qwen đầy đủ, không nhận adapter LoRA.")
    return load_model_and_tokenizer(entry["path"], dtype_arg=dtype)


def run_vi(entry, loaded, lines, lang, max_new_tokens, score_rows):
    from run_seq2seq_vi import default_max_input_length, generate_batch

    model, tokenizer, _, device = loaded
    return generate_batch(
        model=model, tokenizer=tokenizer, sources=lines, device=device,
        max_input_length=entry.get("max_input_length", default_max_input_length(entry["path"])),
        max_new_tokens=max_new_tokens, prefix=entry.get("prefix", "").format(lang=lang),
        score_rows=score_rows,
    )


def run_en(entry, loaded, lines, lang, max_new_tokens, score_rows):
    from run_seq2seq_en import generate_seq2seq_batch, postprocess_seq2seq_output

    model, tokenizer, _, _ = loaded
    prefix = entry["prefix"]
    raw = generate_seq2seq_batch(model=model, tokenizer=tokenizer, sources=lines, prefix=prefix,
                                 max_new_tokens=max_new_tokens, max_source_length=512, score_rows=score_rows)
    return [postprocess_seq2seq_output(text, prefix=prefix)[0] for text in raw]


def run_qwen(entry, loaded, lines, lang, max_new_tokens, score_rows):
    from run_llm import fill_prompt, generate_batch, postprocess_output

    template = entry.get("template")
    if "trained_mode" in entry:
        from train_common import llm_template

        template = llm_template(entry["trained_mode"], lang)
    elif template is None:
        template = (ROOT / "prompts" / f"{lang}_{entry['prompt']}.txt").read_text(encoding="utf-8")
    prompts = [fill_prompt(template, line) for line in lines]
    model, tokenizer, _, _, multimodal = loaded
    outputs = generate_batch(model=model, tokenizer=tokenizer, prompts=prompts, is_multimodal=multimodal,
                             max_new_tokens=max_new_tokens, score_rows=score_rows)
    return [postprocess_output(clean)[0] for _, clean in outputs]


def _entry(id, family, path, dtype_rule, loader, runner, name, langs=("vi", "en"), **options):
    return {"id": id, "family": family, "path": path, "dtype_rule": dtype_rule,
            "api_family": {"baseline": "baseline", "qwen": "llm"}.get(family, "seq2seq"),
            "loader": loader, "runner": runner, "name": name, "langs": langs, "modes": ("ocr",), **options}


MODEL_CATALOG = {
    "baseline": _entry("baseline", "baseline", None, "none", None, None, "Không sửa"),
    "byt5-base": _entry(
        "byt5-base", "byt5", checkpoint_path("DEMO_BYT5_BASE_PATH", "byt5-base", HUB_BYT5_BASE),
        "t5", load_byt5, run_vi, "ByT5-base", prefix="ocr {lang}: ", max_input_length=320,
        note="Do nhóm fine-tune; tải về khi chạy lần đầu.",
    ),
    "byt5-base-ocr": _entry(
        "byt5-base-ocr", "byt5", checkpoint_path("DEMO_BYT5_OCR_PATH", "byt5-base-ocr", HUB_BYT5_OCR),
        "t5", load_byt5, run_vi, "ByT5-base (lỗi OCR thật)", prefix="ocr {lang}: ", max_input_length=320,
        note="ByT5-base fine-tune thêm trên lỗi OCR của BCTC scan; Workbench dùng mô hình này.",
    ),
    "qwen-0.8b": _entry(
        "qwen-0.8b", "qwen", checkpoint_path("DEMO_QWEN_PATH", "qwen-0.8b", HUB_QWEN),
        "auto", load_qwen, run_qwen, "Qwen3.5-0.8B", trained_mode="ocr",
        note="Do nhóm fine-tune; tải về khi chạy lần đầu.",
    ),
    "bmd1905/vietnamese-correction-v2": _entry(
        "bmd1905/vietnamese-correction-v2", "bart", "bmd1905/vietnamese-correction-v2", "auto",
        load_vi, run_vi, "BARTpho sửa chính tả", langs=("vi",), modes=("ocr", "grammar"), review_mode="grammar",
        note="Mô hình có sẵn, chưa fine-tune.",
    ),
    "nrl-ai/vn-spell-correction-small": _entry(
        "nrl-ai/vn-spell-correction-small", "bart", "nrl-ai/vn-spell-correction-small", "auto",
        load_vi, run_vi, "BARTpho sửa chính tả (bản nhỏ)", langs=("vi",), note="Mô hình có sẵn, chưa fine-tune.",
    ),
    "grammarly/coedit-large": _entry(
        "grammarly/coedit-large", "t5", "grammarly/coedit-large", "t5", load_en, run_en,
        "CoEdIT-large", langs=("en",), prefix="Fix grammatical errors in this sentence: ", note="Mô hình có sẵn, chưa fine-tune.",
        modes=("ocr", "grammar"), review_mode="grammar",
    ),
    "Qwen/Qwen3.5-2B (strict)": _entry(
        "Qwen/Qwen3.5-2B (strict)", "qwen", "Qwen/Qwen3.5-2B", "auto", load_qwen, run_qwen,
        "Qwen3.5-2B", prompt="strict", note="Mô hình có sẵn, chưa fine-tune.",
    ),
}
