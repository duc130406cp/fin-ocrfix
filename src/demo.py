#!/usr/bin/env python3
"""Demo Gradio hậu xử lý lỗi OCR báo cáo tài chính (R2)."""

from __future__ import annotations

import argparse
import sys
import unicodedata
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

_MODEL_CACHE: dict[str, Any] = {}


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

    img = Image.open(image) if isinstance(image, (str, Path)) else image
    tess_lang = "vie" if lang == "vi" else "eng"
    raw = pytesseract.image_to_string(img, lang=tess_lang, config="--psm 6")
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


def _get_vi_seq2seq(model_id: str, dtype: str = "auto"):
    key = f"vi_seq2seq::{model_id}::{dtype}"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = run_seq2seq_vi.load_model_and_tokenizer(model_id, dtype_arg=dtype)
    return _MODEL_CACHE[key]


def _get_en_seq2seq(model_id: str, dtype: str = "auto"):
    key = f"en_seq2seq::{model_id}::{dtype}"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = run_seq2seq_en.load_model_and_tokenizer(model_id, dtype_arg=dtype)
    return _MODEL_CACHE[key]


def _get_llm(model_id: str, dtype: str = "auto"):
    key = f"llm::{model_id}::{dtype}"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = run_llm.load_model_and_tokenizer(model_id, dtype_arg=dtype)
    return _MODEL_CACHE[key]


def run_model_on_lines(
    model_label: str,
    lines: list[str],
    lang: str,
    dtype: str = "auto",
    max_new_tokens: int = 256,
) -> list[str]:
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
        model, tokenizer, _, device = _get_en_seq2seq(model_label, dtype=dtype)
        prefix = run_seq2seq_en.DEFAULT_COEDIT_PREFIX
        results = run_seq2seq_en.generate_batch(
            model=model,
            tokenizer=tokenizer,
            sources=lines,
            prefix=prefix,
            device=device,
            max_input_length=512,
            max_new_tokens=max_new_tokens,
        )
        return [pred for pred, _ in results]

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


def compare_outputs(
    source_lines: list[str],
    model_outputs: dict[str, list[str]],
) -> list[list[str]]:
    """Tạo bảng so sánh: [Mô hình, Văn bản sau sửa, Số dòng đổi, Số liệu giữ nguyên]."""
    rows: list[list[str]] = []
    src_nums = [metrics.extract_numbers(line) for line in source_lines]
    n_num_lines = sum(1 for nums in src_nums if nums)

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
        rows.append([model_name, "\n".join(preds), f"{changed}/{len(source_lines)}", num_status])
    return rows


def build_interface(dtype: str = "auto"):
    import gradio as gr

    def _update_models(lang: str):
        choices = AVAILABLE_MODELS[lang]
        default = choices[:3] if lang == "vi" else choices[:2]
        return gr.update(choices=choices, value=default)

    def _run_demo(image, manual_text: str, lang: str, selected_models: list[str]):
        if image is not None:
            ocr_text = ocr_image_to_text(image, lang=lang)
        else:
            ocr_text = manual_text or ""

        lines = split_input_lines(ocr_text)
        if not lines:
            return ocr_text, [], "Chưa có văn bản đầu vào."
        if not selected_models:
            return ocr_text, [], "Hãy chọn ít nhất một mô hình để so sánh."

        outputs: dict[str, list[str]] = {}
        errors: list[str] = []
        for model_label in selected_models:
            try:
                outputs[model_label] = run_model_on_lines(
                    model_label=model_label,
                    lines=lines,
                    lang=lang,
                    dtype=dtype,
                )
            except Exception as exc:  # noqa: BLE001
                outputs[model_label] = [f"[Lỗi: {exc}]"]
                errors.append(f"{model_label}: {exc}")

        table = compare_outputs(lines, outputs)
        status = "Hoàn tất." if not errors else "Có lỗi: " + "; ".join(errors)
        return ocr_text, table, status

    with gr.Blocks(title="fin-ocrfix Demo") as demo:
        gr.Markdown("## fin-ocrfix — So sánh hậu xử lý lỗi OCR báo cáo tài chính")
        with gr.Row():
            with gr.Column():
                lang_radio = gr.Radio(["vi", "en"], value="vi", label="Ngôn ngữ")
                img_input = gr.Image(type="pil", label="Ảnh đoạn báo cáo (tùy chọn)")
                text_input = gr.Textbox(
                    lines=4,
                    label="Hoặc dán trực tiếp văn bản OCR (mỗi dòng một câu)",
                    placeholder="Doanh thu thuan nam 2025 dat 1.25O.000 trieu dong",
                )
                model_checks = gr.CheckboxGroup(
                    choices=AVAILABLE_MODELS["vi"],
                    value=AVAILABLE_MODELS["vi"][:3],
                    label="Mô hình so sánh",
                )
                run_btn = gr.Button("Chạy so sánh", variant="primary")
            with gr.Column():
                ocr_box = gr.Textbox(lines=4, label="Văn bản OCR đầu vào", interactive=False)
                result_table = gr.Dataframe(
                    headers=["Mô hình", "Bản sửa", "Dòng thay đổi", "Giữ số liệu (so với OCR)"],
                    datatype=["str", "str", "str", "str"],
                    wrap=True,
                )
                status_box = gr.Textbox(label="Trạng thái", interactive=False)

        lang_radio.change(_update_models, inputs=lang_radio, outputs=model_checks)
        run_btn.click(
            _run_demo,
            inputs=[img_input, text_input, lang_radio, model_checks],
            outputs=[ocr_box, result_table, status_box],
        )
    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy Demo Gradio fin-ocrfix (R2).")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--dtype", type=str, choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    demo = build_interface(dtype=args.dtype)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
