#!/usr/bin/env python3
"""Chạy inference Qwen3.5 để hậu xử lý OCR, hỗ trợ checkpoint cục bộ và LoRA."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import re
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import runner_v2
import train_common as tc
from v2paths import assert_v2_path

THINK_MARKERS = ("<think>", "</think>", "Thinking Process", "<|im_start|>think")
PREFIX_RE = re.compile(
    r"^\s*(Dòng đã sửa|Dong da sua|Corrected line|Corrected|Output)\s*:\s*",
    re.IGNORECASE,
)
QUOTE_PAIRS = (('"', '"'), ("“", "”"), ("'", "'"), ("«", "»"), ("`", "`"))
LEAK_MARKERS = ("Dòng OCR", "OCR line")
MODEL_CLASSES = ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM")

MODEL_SHORTHANDS = {
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
    "qwen2.5-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
}
CONTEXT_SUFFIX = "_context"
SET_AFFIX_RE = re.compile(r"^(?:vi|en)[_-]|[_-](?:vi|en)$")


def resolve_model_id(model_arg: str) -> str:
    """Cho phép truyền tên ngắn (vd: Qwen3.5-2B) hoặc full HF repo id."""
    cleaned = model_arg.strip()
    if "/" in cleaned:
        return cleaned
    return MODEL_SHORTHANDS.get(cleaned.lower(), cleaned)


def slugify_model(model_id: str) -> str:
    """Chuyển HF repo id thành tên ngắn gọn, an toàn cho tên file."""
    base = model_id.strip().rstrip("/").split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "-", base)


def infer_prompt_variant(prompt_path: Path) -> str:
    """Trích tên biến thể prompt từ tên file (vd: vi_basic.txt -> basic)."""
    stem = prompt_path.stem.lower()
    for variant in ("strict", "basic"):
        if stem.endswith(f"_{variant}") or stem == variant:
            return variant
    return re.sub(r"[^a-z0-9-]+", "-", stem)


def build_output_stem(
    model_id: str,
    prompt_path: Path,
    lang: str,
    noise: str,
    run_name: str | None = None,
    prompt_variant: str | None = None,
) -> str:
    """Tạo tên file chuẩn {model}_{lang}_{noise} kèm biến thể prompt cho RQ4."""
    if run_name:
        return f"{run_name}_{lang}_{noise}"
    model_slug = slugify_model(model_id)
    variant = prompt_variant or infer_prompt_variant(prompt_path)
    return f"{model_slug}-{variant}_{lang}_{noise}"


def fill_prompt(template: str, source: str) -> str:
    """Thay {source} bằng str.replace (tránh lỗi .format khi dòng OCR chứa dấu ngoặc nhọn)."""
    if "{source}" not in template:
        raise ValueError("File prompt thiếu placeholder '{source}'.")
    return template.replace("{source}", source)


def prompt_first_line(template: str) -> str | None:
    """Dòng hướng dẫn đầu tiên của prompt (bỏ qua dòng chứa {source})."""
    for line in template.splitlines():
        line = line.strip()
        if line and "{source}" not in line:
            return unicodedata.normalize("NFC", line)
    return None


def is_prompt_leak(prediction: str, source: str, template: str) -> bool:
    """Output lặp lại nhãn few-shot hoặc dòng đầu của prompt thay vì dòng đã sửa."""
    pred = unicodedata.normalize("NFC", prediction).strip()
    src = unicodedata.normalize("NFC", source).strip()
    first_line = prompt_first_line(template)
    markers = (*LEAK_MARKERS, *([first_line] if first_line else []))
    return any(
        pred.casefold().startswith(m.casefold()) and not src.casefold().startswith(m.casefold())
        for m in markers
    )


def first_line_complete(text: str) -> bool:
    """Đã sinh xong một dòng có nội dung (bỏ qua khối <think> và xuống dòng ở đầu)."""
    body = text.lstrip()
    if body.startswith("<think>"):
        end = body.find("</think>")
        if end < 0:
            return False
        body = body[end + len("</think>") :].lstrip()
    return "\n" in body


def adaptive_token_budget(tokenizer, sources: list[str], cap: int) -> int:
    """max_new_tokens theo batch: 2 x độ dài nguồn dài nhất + 16, không vượt cap."""
    longest = max(
        (len(tokenizer(s, add_special_tokens=False)["input_ids"]) for s in sources), default=0
    )
    return min(cap, 2 * longest + 16)


def has_think_marker(raw_output: str) -> bool:
    return any(marker in raw_output for marker in THINK_MARKERS)


def postprocess_output(output: str) -> tuple[str, bool]:
    """Làm sạch đầu ra và trả về dự đoán cùng cờ cho biết định dạng đã bị can thiệp."""
    fmt_err = False
    text = output

    if "<think>" in text or "</think>" in text:
        fmt_err = True
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        # Trường hợp bị cắt giữa chừng chưa kịp đóng </think>
        text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "", True

    if len(lines) > 1:
        fmt_err = True

    line = lines[0]

    match = PREFIX_RE.match(line)
    if match:
        line = line[match.end() :].strip()
        fmt_err = True

    for left_q, right_q in QUOTE_PAIRS:
        if len(line) >= 2 and line.startswith(left_q) and line.endswith(right_q):
            line = line[1:-1].strip()
            fmt_err = True
            break

    line = unicodedata.normalize("NFC", line)
    if not line:
        fmt_err = True
    return line, fmt_err


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                records.append(json.loads(raw_line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi JSON ở {path}:{line_no}: {exc}") from exc
    return records


def load_existing_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Đọc các dòng đã dự đoán trước đó để hỗ trợ resume."""
    from provenance import load_predictions

    return load_predictions(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    # Chỉ có tác dụng với tiến trình con; hash của tiến trình hiện tại đã cố định lúc khởi động.
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_dtype(dtype_arg: str):
    import torch

    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def load_model_and_tokenizer(
    model_id: str,
    dtype_arg: str,
    revision: str | None = None,
    model_class: str = "auto",
    family: str | None = None,
    single_device: bool = False,
    device: str | None = None,
):
    """Nạp mô hình và tokenizer với lớp, dtype và cách phân bổ thiết bị được chọn."""
    import torch
    import transformers
    from transformers import AutoProcessor, AutoTokenizer
    from provenance import portable_kernel_options

    dtype = runner_v2.family_dtype(family, dtype_arg) if family else resolve_dtype(dtype_arg)
    use_cuda = device != "cpu" and torch.cuda.is_available()
    device_map = "auto" if use_cuda and not single_device else None

    model = None
    loaded_class = None
    errors: dict[str, str] = {}

    for cls_name in MODEL_CLASSES if model_class == "auto" else (model_class,):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            errors[cls_name] = "không tồn tại trong phiên bản transformers hiện tại"
            continue
        try:
            kwargs: dict[str, Any] = {"dtype": dtype, **portable_kernel_options()}
            if revision is not None:
                kwargs["revision"] = revision
            if device_map is not None:
                kwargs["device_map"] = device_map
            try:
                model = cls.from_pretrained(model_id, **kwargs)
            except TypeError:
                # Tương thích transformers cũ hơn dùng torch_dtype
                kwargs.pop("dtype", None)
                kwargs["torch_dtype"] = dtype
                model = cls.from_pretrained(model_id, **kwargs)
            loaded_class = cls_name
            break
        except Exception as exc:  # noqa: BLE001
            errors[cls_name] = f"{type(exc).__name__}: {exc}"

    if model is None:
        detail = "\n".join(f"  - {k}: {v}" for k, v in errors.items())
        raise RuntimeError(
            f"Không load được checkpoint '{model_id}'. Chi tiết lỗi:\n{detail}\n"
            "Gợi ý: nâng cấp transformers lên bản mới nhất (hoặc git+main) hoặc kiểm tra phương án dự phòng ở C4."
        )

    if single_device and use_cuda:
        model = model.to("cuda")
    model.eval()
    is_multimodal = loaded_class in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText")

    tokenizer = None
    if is_multimodal:
        try:
            processor = AutoProcessor.from_pretrained(model_id, revision=revision)
            tokenizer = getattr(processor, "tokenizer", processor)
        except Exception:  # noqa: BLE001
            tokenizer = None

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

    # Bắt buộc padding bên trái cho decoder-only LLM khi chạy batch > 1
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, loaded_class, dtype, is_multimodal


def adapter_base_matches(base: str | None, model_id: str) -> bool:
    if not base:
        return False
    if base == model_id:
        return True

    def tail(name: str) -> str:
        return name.replace("\\", "/").rstrip("/").split("/")[-1].lower()

    return tail(base) == tail(model_id)


def apply_lora_adapter(model, adapter_path: Path, model_id: str):
    """Nạp LoRA bằng PEFT, kiểm tra trọng số đã vào đúng module rồi gộp vào mô hình gốc."""
    # PEFT có thể bỏ sót trọng số mà không báo lỗi khi adapter dùng lớp mô hình khác.
    import peft
    import torch
    from peft import PeftConfig, PeftModel
    from peft.tuners.lora import LoraLayer
    from peft.utils import get_peft_model_state_dict, load_peft_weights

    adapter = str(adapter_path)
    config = PeftConfig.from_pretrained(adapter)
    if not adapter_base_matches(config.base_model_name_or_path, model_id):
        raise ValueError(
            f"Adapter {adapter} được huấn luyện trên {config.base_model_name_or_path!r}, "
            f"không khớp mô hình gốc {model_id!r}."
        )
    peft_model = PeftModel.from_pretrained(model, adapter)
    lora_layers = sum(isinstance(module, LoraLayer) for module in peft_model.modules())
    saved = {k: v for k, v in load_peft_weights(adapter, device="cpu").items() if "lora_" in k}
    loaded = get_peft_model_state_dict(peft_model, save_embedding_layers=False)
    missing = sorted(set(saved) - set(loaded))
    if not lora_layers or not saved or missing:
        raise RuntimeError(
            f"LoRA không được nạp đủ ({lora_layers} lớp LoRA, {len(missing)} tensor không khớp, "
            f"vd {missing[:3]}). Dùng --model_class giống lớp lúc huấn luyện."
        )
    mismatched = [
        key for key, value in saved.items()
        if not torch.allclose(
            loaded[key].detach().float().cpu(), value.float(), rtol=1e-2, atol=1e-3
        )
    ]
    if mismatched:
        raise RuntimeError(f"Trọng số LoRA sau khi nạp khác file adapter: {mismatched[:3]}")
    merged = peft_model.merge_and_unload()
    merged.eval()
    return merged, {
        "adapter_base": config.base_model_name_or_path,
        "adapter_lora_layers": lora_layers,
        "adapter_tensors": len(saved),
        "peft_version": peft.__version__,
    }


def trained_extras(checkpoint: str | Path | None, manifest: dict[str, Any] | None) -> dict[str, Path]:
    """Nạp và kiểm tra trọng số DSC hoặc tích chập lưu cạnh adapter theo manifest huấn luyện."""
    found: dict[str, Path] = {}
    if checkpoint is not None and Path(checkpoint).is_dir():
        directory = Path(checkpoint)
        for key, name in (("dsc", tc.DSC_CONFIG), ("conv", tc.EXTRA_WEIGHTS)):
            if (directory / name).is_file():
                found[key] = directory / name
    if manifest is None:
        return found
    needed = {
        "dsc": (manifest.get("dsc") or {}).get("arm", "none") != "none",
        "conv": bool((manifest.get("runner") or {}).get("trained_extra")),
    }
    names = {"dsc": tc.DSC_CONFIG, "conv": tc.EXTRA_WEIGHTS}
    missing = [names[key] for key, need in needed.items() if need and key not in found]
    if missing:
        raise FileNotFoundError(
            f"Manifest huấn luyện cần {missing} nhưng {checkpoint} không có; checkpoint chưa đủ."
        )
    unexpected = [names[key] for key in found if not needed[key]]
    if unexpected:
        raise ValueError(f"{checkpoint} có {unexpected} mà manifest huấn luyện không ghi nhận.")
    return found


def load_trained_extras(model, extras: dict[str, Path]) -> dict[str, Any]:
    """Gắn DSC rồi nạp kernel tích chập vào mô hình nền (trước khi gộp LoRA); trả về thông tin nạp
    kèm sha256 của từng file để ghi vào meta."""
    from provenance import stream_hash

    info: dict[str, Any] = {}
    if "dsc" in extras:
        directory = extras["dsc"].parent
        described = tc.attach_saved_dsc(model, directory)
        files = [name for name in (tc.DSC_CONFIG, tc.DSC_WEIGHTS) if (directory / name).is_file()]
        info["dsc"] = {**described, "sha256": {name: stream_hash(directory / name) for name in files}}
    if "conv" in extras:
        path = extras["conv"]
        loaded = tc.load_extra_weights(model, path.parent)
        if not loaded:
            raise RuntimeError(f"{path} không có tensor nào")
        info["conv"] = {"file": path.name, "sha256": stream_hash(path), "tensors": loaded}
    return info


def load_trained_system(
    model_id: str,
    adapter: Path | None,
    extras: dict[str, Path],
    *,
    dtype_arg: str,
    revision: str | None = None,
    model_class: str = "auto",
    family: str | None = None,
):
    """Nạp mô hình nền, trọng số DSC hoặc tích chập và LoRA theo thứ tự huấn luyện."""
    kwargs: dict[str, Any] = {"family": family} if family else {}
    if "dsc" in extras:
        kwargs["single_device"] = True
    model, tokenizer, loaded_class, dtype, is_multimodal = load_model_and_tokenizer(
        model_id, dtype_arg=dtype_arg, revision=revision, model_class=model_class, **kwargs,
    )
    info: dict[str, Any] = {}
    if extras:
        info["trained_extras"] = load_trained_extras(model, extras)
    if adapter is not None:
        model, adapter_info = apply_lora_adapter(model, adapter, model_id)
        info.update(adapter_info)
    return model, tokenizer, loaded_class, dtype, is_multimodal, info


def set_name(path: Path) -> str:
    """Tên tập của file dữ liệu hoặc file phụ ngữ cảnh: vi_val, val_vi, val_context -> val."""
    stem = Path(path).stem.lower()
    stem = stem.removesuffix(CONTEXT_SUFFIX)
    return SET_AFFIX_RE.sub("", stem)


def read_context(
    path: Path | None, records: list[dict[str, Any]]
) -> dict[str, dict[str, Any]] | None:
    """File phụ ngữ cảnh {id, prev, next}, hoặc None khi bản ghi tự mang prev/next. Mọi bản ghi phải
    có ngữ cảnh (có thể rỗng): thiếu thì báo lỗi thay vì chạy như không có ngữ cảnh."""
    if path is None:
        missing = [str(rec["id"]) for rec in records if "prev" not in rec and "next" not in rec]
        context = None
        hint = "bản ghi không có prev/next; truyền --context_file"
    else:
        context = {str(row["id"]): row for row in read_jsonl(path)}
        missing = [str(rec["id"]) for rec in records if str(rec["id"]) not in context]
        hint = f"{path} thiếu ngữ cảnh"
    if missing:
        raise ValueError(f"{hint}: {len(missing)} bản ghi, vd {missing[:3]}")
    return context


def context_line(record: dict[str, Any], context: dict[str, dict[str, Any]] | None) -> str:
    """Chuỗi thay vào {source} khi có ngữ cảnh, dựng bằng train_common.format_llm như lúc huấn luyện:
    dòng, 120 byte cuối dòng trên, 120 byte đầu dòng dưới."""
    extra = record if context is None else context[str(record["id"])]
    example = tc.Example(
        id=str(record["id"]), lang=str(record.get("lang") or ""), mode=tc.OCR,
        source=unicodedata.normalize("NFC", str(record["source"])), target="",
        prev=tc.context_text(extra.get("prev")), next=tc.context_text(extra.get("next")),
    )
    return tc.format_llm(example, context=True)[1].source


def render_chat_prompt(tokenizer, user_text: str, is_multimodal: bool) -> str:
    """Áp chat template, luôn chỉ dùng text và tắt thinking tường minh nếu template hỗ trợ."""
    if is_multimodal:
        messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    else:
        messages = [{"role": "user", "content": user_text}]

    base_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }

    # Tắt enable_thinking để chỉ sinh phần trả lời.
    sig = inspect.signature(tokenizer.apply_chat_template)
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    try:
        if accepts_kwargs or "enable_thinking" in sig.parameters:
            return tokenizer.apply_chat_template(messages, enable_thinking=False, **base_kwargs)
        return tokenizer.apply_chat_template(messages, **base_kwargs)
    except TypeError:
        # Fallback nếu template chỉ nhận content dạng chuỗi hoặc không hỗ trợ enable_thinking
        plain_messages = [{"role": "user", "content": user_text}]
        return tokenizer.apply_chat_template(plain_messages, **base_kwargs)


def build_chat_prompt(tokenizer, template: str, source: str, is_multimodal: bool = False) -> str:
    """Chuỗi đầu vào đã áp chat template; trainer và runner dùng chung để khớp định dạng."""
    return render_chat_prompt(tokenizer, fill_prompt(template, source), is_multimodal)


def chat_training_example(
    tokenizer, template: str, source: str, target: str, is_multimodal: bool = False
) -> tuple[str, str]:
    """(prompt, completion) cho SFT; loss chỉ tính trên completion = target + EOS."""
    prompt = build_chat_prompt(tokenizer, template, source, is_multimodal)
    return prompt, f"{target}{tokenizer.eos_token or ''}"


def newline_stopping_criteria(tokenizer, prompt_length: int):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopAfterFirstLine(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            texts = tokenizer.batch_decode(input_ids[:, prompt_length:], skip_special_tokens=True)
            done = [first_line_complete(text) for text in texts]
            return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

    return StoppingCriteriaList([StopAfterFirstLine()])


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    is_multimodal: bool,
    max_new_tokens: int,
    diagnostics: list[dict[str, Any]] | None = None,
    num_beams: int = 1,
    stop_at_newline: bool = False,
    row_budgets: list[int] | None = None,
    score_rows: list[dict[str, Any]] | None = None,
) -> list[tuple[str, str]]:
    """Sinh greedy cho một batch, trả về danh sách (raw_with_special, clean_without_special)."""
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList

    rendered = [render_chat_prompt(tokenizer, p, is_multimodal=is_multimodal) for p in prompts]
    inputs = tokenizer(rendered, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max(row_budgets) if row_budgets else max_new_tokens,
        "do_sample": False,
        "num_beams": num_beams,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
    }
    if stop_at_newline:
        gen_kwargs["stopping_criteria"] = newline_stopping_criteria(tokenizer, input_len)
    if row_budgets:
        criteria = gen_kwargs.setdefault("stopping_criteria", StoppingCriteriaList())
        criteria.append(runner_v2.row_budget_criteria(row_budgets, input_len))
    recorder = runner_v2.score_recorder() if score_rows is not None else None
    if recorder is not None:
        gen_kwargs["logits_processor"] = LogitsProcessorList([recorder])
    # Xoá các tham số sampling mặc định trong generation_config để tránh warning khi do_sample=False
    gen_config = getattr(model, "generation_config", None)
    if gen_config is not None:
        for attr in ("temperature", "top_p", "top_k", "min_p"):
            if hasattr(gen_config, attr):
                gen_kwargs[attr] = None

    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    results: list[tuple[str, str]] = []
    for row_idx in range(outputs.shape[0]):
        new_tokens = outputs[row_idx, input_len:]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=False)
        clean = tokenizer.decode(new_tokens, skip_special_tokens=True)
        if diagnostics is not None:
            eos = getattr(model.generation_config, "eos_token_id", tokenizer.eos_token_id)
            eos_ids = set(eos if isinstance(eos, list) else [eos])
            token_ids = new_tokens.tolist()
            limit = max_new_tokens
            if row_budgets:
                # Sau khi dòng chạm ngân sách, generate chỉ điền padding (có thể trùng EOS).
                limit = row_budgets[row_idx]
                token_ids = token_ids[:limit]
            stop_index = next((i for i, token in enumerate(token_ids) if token in eos_ids), None)
            count = len(token_ids) if stop_index is None else stop_index + 1
            if stop_at_newline and first_line_complete(clean):
                reason = "newline"
            elif stop_index is not None:
                reason = "eos"
            else:
                reason = "max_new_tokens" if count >= limit else "other"
            diagnostics.append({"generated_tokens_including_eos": count, "stop_reason": reason})
        results.append((raw, clean))
    if recorder is not None:
        score_rows.extend(runner_v2.collect_scores(
            tokenizer, outputs[:, input_len:].tolist(), recorder.matrix(),
            [clean for _, clean in results], runner_v2.stop_token_ids(model, tokenizer),
            row_budgets, first_line_complete if stop_at_newline else None,
        ))
    return results


def group_records(
    records: list[dict[str, Any]],
    noise_filter: str,
    default_lang: str,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Gom nhóm bản ghi theo (lang, noise) để xuất đúng file {model}_{lang}_{noise}.jsonl."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        lang = str(rec.get("lang") or default_lang).lower()
        noise = str(rec.get("noise") or "unknown").lower()
        if noise_filter != "all" and noise != noise_filter:
            continue
        grouped[(lang, noise)].append(rec)
    return dict(grouped)


def infer_default_lang(data_path: Path, prompt_path: Path) -> str:
    for name in (data_path.stem.lower(), prompt_path.stem.lower()):
        if name.startswith("vi_") or "_vi_" in name:
            return "vi"
        if name.startswith("en_") or "_en_" in name:
            return "en"
    return "vi"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy inference LLM (Qwen3.5) hậu xử lý lỗi OCR cho báo cáo tài chính (R4)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3.5-2B",
        help="Hugging Face checkpoint ID (mặc định: Qwen/Qwen3.5-2B).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="File dữ liệu đầu vào .jsonl (vd: data/vi_test.jsonl).",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        required=True,
        help="File prompt .txt (vd: prompts/vi_basic.txt).",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Thư mục lưu file predictions .jsonl (mặc định: results/predictions; --v2: results/v2/predictions).",
    )
    parser.add_argument(
        "--log_dir",
        type=Path,
        default=None,
        help="Thư mục lưu file thống kê chạy .meta.json (mặc định: results/logs; --v2: results/v2/logs).",
    )
    parser.add_argument(
        "--noise",
        type=str,
        choices=("all", "light", "heavy"),
        default="all",
        help="Lọc mức nhiễu cần chạy (mặc định: all — tự tách file cho từng mức nhiễu).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size khi inference (mặc định: 4; giảm xuống 1 nếu thiếu VRAM).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="Số token sinh tối đa theo C1 (mặc định: 256; --v2 dùng quy tắc theo dòng).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed cố định theo C1 (mặc định: 42).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=("auto", "fp16", "bf16", "fp32"),
        default="auto",
        help="Độ chính xác trọng số (mặc định: auto -> bf16 trên Ampere+, fp16 trên T4).",
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Chạy lại từ đầu và ghi đè file predictions nếu đã tồn tại.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Chỉ chạy N dòng đầu tiên của mỗi nhóm (dùng để test nhanh).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Chạy thử toàn bộ pipeline (đọc dữ liệu, ghép prompt, hậu xử lý, ghi file) KHÔNG load model GPU.",
    )
    parser.add_argument("--revision", default=None, help="Model/tokenizer commit revision.")
    parser.add_argument(
        "--run_name",
        default=None,
        help="Thay {model}-{variant} trong tên file đầu ra (bắt buộc với checkpoint cục bộ).",
    )
    parser.add_argument(
        "--prompt_variant",
        default=None,
        help="Tên biến thể prompt ghi vào tên file và meta (mặc định: suy ra từ tên file prompt).",
    )
    parser.add_argument("--num_beams", type=int, default=1, help="Số beam (mặc định: 1, greedy).")
    parser.add_argument(
        "--model_class",
        choices=("auto", *MODEL_CLASSES),
        default="auto",
        help="Lớp transformers để load (mặc định: thử lần lượt theo thứ tự v1).",
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=None,
        help="Thư mục LoRA (PEFT) cục bộ; được kiểm tra rồi gộp vào mô hình gốc trước khi sinh.",
    )
    parser.add_argument(
        "--skip_empty_sources",
        action="store_true",
        help="Không gọi mô hình cho dòng nguồn rỗng; prediction để rỗng.",
    )
    parser.add_argument(
        "--leak_fallback",
        action="store_true",
        help="Output lặp nhãn prompt (Dòng OCR / OCR line / dòng đầu prompt) thì trả về nguồn.",
    )
    parser.add_argument(
        "--stop_at_newline",
        action="store_true",
        help="Dừng sinh khi đã có một dòng nội dung hoàn chỉnh.",
    )
    parser.add_argument(
        "--adaptive_max_new_tokens",
        action="store_true",
        help="max_new_tokens theo batch = min(--max_new_tokens, 2 x token nguồn dài nhất + 16).",
    )
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Quy ước v2: results/v2, lớp CausalLM, dtype theo họ, độ dài theo dòng, không đọc nhãn nhiễu.",
    )
    parser.add_argument(
        "--save_scores",
        action="store_true",
        help="Ghi log-xác suất từng token đã sinh vào {stem}.scores.jsonl trong --log_dir.",
    )
    parser.add_argument(
        "--official_test",
        action="store_true",
        help="Cho phép chạy trên tập test sau khi kiểm tra hash giao thức; ghi results/v2/test_access.log.",
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="Thêm OCR dòng trên và dòng dưới vào nguồn như lúc huấn luyện có ngữ cảnh (RQ4b).",
    )
    parser.add_argument(
        "--context_file",
        type=Path,
        default=None,
        help="File phụ {id, prev, next} của cùng tập (vd val_context.jsonl); mặc định đọc prev/next của bản ghi.",
    )
    runner_v2.add_mode_argument(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import provenance

    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("--batch_size phải >= 1")
    if args.num_beams < 1:
        raise ValueError("--num_beams phải >= 1")
    provenance.validate_run_name(args.run_name)
    provenance.validate_run_name(args.prompt_variant, "--prompt_variant")
    if args.adapter is not None and not args.adapter.is_dir():
        raise FileNotFoundError(f"--adapter phải là thư mục LoRA cục bộ: {args.adapter}")
    if args.context_file is not None and not args.context:
        raise ValueError("--context_file chỉ dùng cùng --context.")
    runner_v2.check_v2_options(args)
    if args.v2 and args.leak_fallback:
        raise ValueError("--v2 để evaluate_v2 áp hậu xử lý chung (kể cả lặp prompt); bỏ --leak_fallback.")
    if args.v2 and (args.max_new_tokens is not None or args.adaptive_max_new_tokens):
        raise ValueError(
            "--v2 dùng max_new_tokens = 2 x token nguồn + 16 cho từng dòng; "
            "bỏ --max_new_tokens và --adaptive_max_new_tokens."
        )
    if args.v2:
        args.stop_at_newline = True
        if args.model_class == "auto":
            args.model_class = "AutoModelForCausalLM"
    elif args.max_new_tokens is None:
        args.max_new_tokens = 256

    set_seed(args.seed)
    model_id = resolve_model_id(args.model)
    prompt_variant = args.prompt_variant or infer_prompt_variant(args.prompt)
    identity = provenance.model_identity(model_id, args.adapter)
    training_manifest = provenance.read_training_manifest(args.adapter or model_id)
    extras = trained_extras(
        args.adapter or (model_id if provenance.is_local_checkpoint(model_id) else None),
        training_manifest,
    )
    if extras and (not args.v2 or args.dtype == "fp16"):
        raise ValueError(
            f"Checkpoint có {sorted(extras)} chỉ chạy với --v2 ở bf16 hoặc fp32 như lúc huấn luyện."
        )
    trained_context =((training_manifest or {}).get("recipe") or {}).get("context")
    if trained_context is not None and bool(trained_context) != args.context:
        raise ValueError(
            f"Checkpoint huấn luyện với context={bool(trained_context)}; chạy "
            f"{'cùng' if trained_context else 'không có'} --context."
        )
    prompt_template = args.prompt.read_text(encoding="utf-8")
    if "{source}" not in prompt_template:
        raise ValueError(f"Prompt {args.prompt} thiếu placeholder '{{source}}'.")

    protected = args.v2 or provenance.is_local_checkpoint(model_id) or args.adapter is not None
    if args.v2:
        args.out_dir, args.log_dir = runner_v2.resolve_v2_dirs(args.out_dir, args.log_dir)
    else:
        args.out_dir = args.out_dir or Path("results/predictions")
        args.log_dir = args.log_dir or Path("results/logs")
        if protected:
            assert_v2_path(args.out_dir)
            assert_v2_path(args.log_dir)

    records = read_jsonl(args.data)
    default_lang = infer_default_lang(args.data, args.prompt)
    tag = runner_v2.dataset_tag(args.data)
    if args.v2:
        grouped = runner_v2.group_by_lang(records, default_lang, tag)
    else:
        grouped = group_records(records, noise_filter=args.noise, default_lang=default_lang)
    if not grouped:
        raise ValueError(f"Không có dòng nào phù hợp trong {args.data} (noise={args.noise}).")
    if args.context_file is not None and set_name(args.context_file) != set_name(args.data):
        raise ValueError(f"File ngữ cảnh {args.context_file} không thuộc tập của {args.data}.")

    protocol = None
    if protected and (not args.dry_run or args.official_test):
        protocol = runner_v2.gate_test_access(
            [args.data], args.official_test, "run_llm",
            {"model_id": model_id, "run_name": args.run_name, "argv": list(sys.argv[1:] if argv is None else argv), **identity},
        )
    context = None
    context_config: dict[str, Any] = {}
    if args.context:
        context = read_context(args.context_file, records)
        context_config = {
            "context": True, "context_bytes": tc.CONTEXT_BYTES,
            "context_file": args.context_file.name if args.context_file else None,
            "context_file_sha256": (
                provenance.file_hash(args.context_file) if args.context_file else None
            ),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    model = tokenizer = loaded_class = dtype = None
    is_multimodal = False
    gpu_name = "dry_run"
    torch_version = transformers_version = "n/a"
    adapter_info: dict[str, Any] = {}

    if not args.dry_run:
        import torch
        import transformers

        torch_version = torch.__version__
        transformers_version = transformers.__version__
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(f"[R4] Loading {model_id} (dtype={args.dtype}, device={gpu_name})...")
        t_load = time.time()
        model, tokenizer, loaded_class, dtype, is_multimodal, adapter_info = load_trained_system(
            model_id, args.adapter, extras, dtype_arg=args.dtype, revision=args.revision,
            model_class=args.model_class, family="qwen" if args.v2 else None,
        )
        if "trained_extras" in adapter_info:
            print(f"[R4] Đã nạp thêm {sorted(adapter_info['trained_extras'])} trước LoRA")
        if args.adapter is not None:
            print(f"[R4] Đã gộp LoRA {args.adapter} ({adapter_info['adapter_lora_layers']} lớp)")
        print(
            f"[R4] Loaded via {loaded_class} ({type(model).__name__}), "
            f"dtype={dtype} in {time.time() - t_load:.1f}s"
        )

    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:
        tqdm = None

    v2_config: dict[str, Any] = {}
    if args.v2:
        v2_config = {
            "v2": True, "dataset_tag": tag, "family": "qwen",
            "length_rule": "2*source_tokens+16", "official_test": args.official_test,
            "protocol_sha256": protocol["protocol_sha256"] if protocol else None,
        }
    if args.save_scores:
        v2_config["save_scores"] = True
    v2_config.update(context_config)
    written: list[Path] = []
    newline = "\n" if args.v2 else None

    for (lang, noise), group in sorted(grouped.items()):
        if args.limit is not None:
            group = group[: args.limit]

        if args.v2:
            system = runner_v2.system_tag(
                args.run_name or f"{slugify_model(model_id)}-{prompt_variant}", tag
            )
            stem = f"{system}_{lang}"
            out_path = args.out_dir / runner_v2.BY_LANG / f"{stem}.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            stem = build_output_stem(
                model_id, args.prompt, lang=lang, noise=noise,
                run_name=args.run_name, prompt_variant=args.prompt_variant,
            )
            out_path = args.out_dir / f"{stem}.jsonl"
        meta_path = args.log_dir / f"{stem}.meta.json"
        scores_path = args.log_dir / f"{stem}.scores.jsonl"

        existing = {} if args.no_resume else load_existing_predictions(out_path)
        previous_meta = provenance.read_meta(meta_path) if existing else {}
        run_info = provenance.run_provenance(args.data, Path(__file__), {
            "model_id": model_id, "revision": args.revision,
            "resolved_model_revision": provenance.model_revision(model),
            "effective_dtype": str(dtype), "gpu": gpu_name,
            "torch_version": torch_version, "transformers_version": transformers_version,
            "prompt_sha256_lf": provenance.file_hash(args.prompt),
            "dtype": args.dtype, "batch_size": args.batch_size, "seed": args.seed,
            "max_new_tokens": args.max_new_tokens, "num_beams": args.num_beams,
            "dry_run": args.dry_run, "lang": lang, "noise": None if args.v2 else noise,
            "limit": args.limit, "run_name": args.run_name, "prompt_variant": prompt_variant,
            "model_class": args.model_class, "skip_empty_sources": args.skip_empty_sources,
            "leak_fallback": args.leak_fallback, "stop_at_newline": args.stop_at_newline,
            "adaptive_max_new_tokens": args.adaptive_max_new_tokens,
            **identity, **adapter_info, **v2_config,
        })
        provenance.validate_resume(existing, group, previous_meta, run_info)
        meta_path.write_text(
            json.dumps({**previous_meta, **run_info}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline=newline,
        )
        pending = [rec for rec in group if str(rec["id"]) not in existing]

        print(
            f"[R4] {stem}: tổng={len(group)}, đã có={len(existing)}, cần chạy={len(pending)}"
        )

        if args.no_resume and out_path.exists():
            out_path.unlink()

        t_start = time.time()
        raw_path = args.log_dir / f"{stem}.raw.jsonl"
        raw_existing = {str(row["id"]): row for row in read_jsonl(raw_path)} if existing and raw_path.exists() else {}
        if existing and not set(existing) <= raw_existing.keys():
            raise ValueError("Resume thiếu raw diagnostics cho output đã có; dùng thư mục đầu ra mới.")
        if any(raw_existing[rid].get("run_fingerprint") != run_info["run_fingerprint"] for rid in existing):
            raise ValueError("Raw diagnostics không khớp fingerprint của run.")
        if args.save_scores and existing:
            scored = {str(row["id"]) for row in read_jsonl(scores_path)} if scores_path.exists() else set()
            if not set(existing) <= scored:
                raise ValueError("Resume thiếu điểm token cho output đã có; dùng thư mục đầu ra mới.")
        format_error_count = sum(bool(raw_existing[rid]["format_error"]) for rid in existing)
        think_count = sum(bool(raw_existing[rid]["think_marker"]) for rid in existing)
        leak_count = sum(bool(raw_existing[rid].get("prompt_leak")) for rid in existing)
        limit_hits = sum(
            raw_existing[rid].get("stop_reason") == "max_new_tokens" for rid in existing
        )
        empty_count = sum(not row["prediction"] for row in existing.values())
        processed_now = 0
        if args.no_resume and raw_path.exists():
            raw_path.unlink()
        if args.save_scores and (args.no_resume or not existing) and scores_path.exists():
            scores_path.unlink()

        batches = [
            pending[i : i + args.batch_size]
            for i in range(0, len(pending), args.batch_size)
        ]
        iterator = tqdm(batches, desc=stem, unit="batch") if tqdm is not None else batches
        scores_file = (
            scores_path.open("a", encoding="utf-8", newline=newline) if args.save_scores else None
        )

        with (
            out_path.open("a", encoding="utf-8", newline=newline) as fout,
            raw_path.open("a", encoding="utf-8", newline=newline) as raw_file,
        ):
            for batch in iterator:
                token_diagnostics: list[dict[str, Any]] = []
                sources = [str(rec["source"]) for rec in batch]
                skipped = {
                    i for i, s in enumerate(sources) if args.skip_empty_sources and not s.strip()
                }
                active = [i for i in range(len(sources)) if i not in skipped]
                mappings: dict[int, dict[str, str]] = {}
                if args.context:
                    lines = [context_line(rec, context) for rec in batch]
                elif args.mode == "gec":
                    prepared = [runner_v2.gec_source(source) for source in sources]
                    lines = [line for line, _ in prepared]
                    mappings = {i: mapping for i, (_, mapping) in enumerate(prepared)}
                else:
                    lines = sources
                prompts = [fill_prompt(prompt_template, lines[i]) for i in active]
                budget = args.max_new_tokens
                budgets: list[int] = []
                if args.adaptive_max_new_tokens and tokenizer is not None:
                    budget = adaptive_token_budget(
                        tokenizer, [sources[i] for i in active], args.max_new_tokens
                    )
                if args.v2 and tokenizer is not None:
                    budgets = runner_v2.row_budgets("qwen", tokenizer, [sources[i] for i in active])
                extra: dict[str, Any] = {"row_budgets": budgets} if budgets else {}
                generated_scores: list[dict[str, Any]] = []
                if args.save_scores:
                    extra["score_rows"] = generated_scores

                if not prompts:
                    generated = []
                elif args.dry_run:
                    generated = [(sources[i], sources[i]) for i in active]
                else:
                    generated = generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=prompts,
                        is_multimodal=is_multimodal,
                        max_new_tokens=budget,
                        diagnostics=token_diagnostics,
                        num_beams=args.num_beams,
                        stop_at_newline=args.stop_at_newline,
                        **extra,
                    )
                outputs = [("", "")] * len(sources)
                row_diagnostics: dict[int, dict[str, Any]] = {}
                row_scores: dict[int, dict[str, Any]] = {}
                row_budget: dict[int, int] = {}
                for position, (i, output) in enumerate(zip(active, generated)):
                    outputs[i] = output
                    row_diagnostics[i] = (
                        token_diagnostics[position]
                        if token_diagnostics
                        else {"stop_reason": "dry_run"}
                    )
                    if generated_scores:
                        row_scores[i] = generated_scores[position]
                    if budgets:
                        row_budget[i] = budgets[position]

                for item_index, (rec, (raw_out, clean_out)) in enumerate(zip(batch, outputs)):
                    if has_think_marker(raw_out):
                        think_count += 1
                    leak = False
                    if item_index in skipped:
                        pred, fmt_err = "", False
                    else:
                        pred, fmt_err = postprocess_output(clean_out)
                        pred = runner_v2.restore_placeholders(pred, mappings.get(item_index, {}))
                        leak = args.leak_fallback and is_prompt_leak(
                            pred, str(rec["source"]), prompt_template
                        )
                    if leak:
                        pred = unicodedata.normalize("NFC", str(rec["source"]))
                        fmt_err = True
                        leak_count += 1
                    row_diag = row_diagnostics.get(item_index, {"stop_reason": "empty_source"})
                    if row_diag["stop_reason"] == "max_new_tokens":
                        limit_hits += 1
                    if fmt_err:
                        format_error_count += 1
                    if not pred:
                        empty_count += 1

                    out_rec = {
                        "id": rec["id"],
                        "source": rec["source"],
                        "prediction": pred,
                    }
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    raw_file.write(json.dumps({
                        "id": rec["id"], "raw_output": raw_out, "decoded_output": clean_out,
                        "format_error": fmt_err, "think_marker": has_think_marker(raw_out),
                        "prompt_leak": leak, "max_new_tokens": row_budget.get(item_index, budget),
                        "run_fingerprint": run_info["run_fingerprint"],
                        **row_diag,
                    }, ensure_ascii=False) + "\n")
                    if scores_file is not None:
                        score = row_scores.get(item_index) or runner_v2.empty_score_row(
                            row_diag["stop_reason"]
                        )
                        scores_file.write(
                            json.dumps({"id": rec["id"], **score}, ensure_ascii=False) + "\n"
                        )
                    processed_now += 1
                fout.flush()
                raw_file.flush()
                if scores_file is not None:
                    scores_file.flush()
        if scores_file is not None:
            scores_file.close()

        elapsed = time.time() - t_start + float(previous_meta.get("elapsed_sec", 0.0))

        # Đảm bảo thứ tự dòng trong file output khớp 100% với tập input
        final_map = load_existing_predictions(out_path)
        ordered_rows = [final_map[str(rec["id"])] for rec in group if str(rec["id"]) in final_map]
        if len(ordered_rows) != len(group):
            raise RuntimeError(
                f"Số dòng output ({len(ordered_rows)}) != input ({len(group)}) cho {out_path}"
            )
        with out_path.open("w", encoding="utf-8", newline=newline) as fout:
            for row in ordered_rows:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        written.append(out_path)
        cell_files = []
        if args.v2:
            cell_files = runner_v2.write_cell_views(ordered_rows, group, args.out_dir, system, lang)
            written.extend(cell_files)
        if args.save_scores:
            runner_v2.reorder_jsonl(scores_path, [str(rec["id"]) for rec in group])
            written.append(scores_path)

        meta = {
            **run_info,
            "model_revision": provenance.model_revision(model),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": model_id,
            "revision": args.revision,
            "run_name": args.run_name,
            "adapter": str(args.adapter) if args.adapter is not None else None,
            **adapter_info,
            "training_manifest": training_manifest,
            "loaded_class": loaded_class,
            "dtype": str(dtype),
            "gpu": gpu_name,
            **provenance.model_kernel_backend(model),
            "torch_version": torch_version,
            "transformers_version": transformers_version,
            "data_path": str(args.data),
            "prompt_path": str(args.prompt),
            "prompt_variant": prompt_variant,
            "lang": lang,
            "noise": None if args.v2 else noise,
            "split": tag if args.v2 else str(group[0].get("split", "")),
            "seed": args.seed,
            "decoding": "greedy" if args.num_beams == 1 else "beam",
            "num_beams": args.num_beams,
            "max_new_tokens": args.max_new_tokens,
            "adaptive_max_new_tokens": args.adaptive_max_new_tokens,
            "stop_at_newline": args.stop_at_newline,
            "enable_thinking": False,
            "batch_size": args.batch_size,
            "dry_run": args.dry_run,
            "total_lines": len(group),
            "processed_this_run": processed_now,
            "resumed_lines": len(group) - processed_now,
            "format_error_count": format_error_count,
            "format_error_rate": round(format_error_count / len(group), 4) if group else 0.0,
            "think_marker_count": think_count,
            "empty_prediction_count": empty_count,
            "empty_source_count": sum(1 for rec in group if not str(rec["source"]).strip()),
            "skip_empty_sources": args.skip_empty_sources,
            "leak_fallback": args.leak_fallback,
            "prompt_leak_count": leak_count,
            "max_new_tokens_hit_count": limit_hits,
            "elapsed_sec": round(elapsed, 2),
            "sec_per_line": round(elapsed / len(group), 4) if group else 0.0,
            "output_path": str(out_path),
        }
        if args.v2:
            meta.update({
                "output_path": runner_v2.display_path(out_path),
                "postprocess": runner_v2.POSTPROCESS,
                "protocol": protocol,
                "cell_files": [runner_v2.display_path(path) for path in cell_files],
            })
        if args.save_scores:
            meta["scores_path"] = (
                runner_v2.display_path(scores_path) if args.v2 else str(scores_path)
            )
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline=newline
        )

        print(
            f"[R4] Xong {out_path} ({len(ordered_rows)} dòng) | "
            f"format_error={format_error_count}/{processed_now}, "
            f"think={think_count}/{processed_now}, "
            f"tốc độ={meta['sec_per_line']:.2f}s/dòng"
        )

    runner_v2.log_test_outputs(protocol, "run_llm", written)


if __name__ == "__main__":
    main()
