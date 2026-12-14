#!/usr/bin/env python3
"""Chạy inference CoEdIT tiếng Anh và xuất baseline giữ nguyên OCR cho tiếng Việt hoặc tiếng Anh."""

from __future__ import annotations

import argparse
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
from v2paths import assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COEDIT_MODEL = "grammarly/coedit-large"
DEFAULT_COEDIT_PREFIX = "Fix grammatical errors in this sentence: "
DEFAULT_BASELINE_DATASETS = (Path("data/vi_test.jsonl"), Path("data/en_test.jsonl"))
T5_FAMILY_MODEL_TYPES = frozenset({"t5", "mt5", "umt5", "longt5"})


def display_posix_path(path: Path) -> str:
    """Chuẩn hoá đường dẫn tương đối dạng POSIX ('/') để đồng bộ trên Windows & Linux."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def tokenizer_diagnostics(
    tokenizer,
    sources: list[str],
    prefix: str,
    max_source_length: int,
) -> dict[str, Any]:
    """Đếm số dòng vượt max_source_length và số dòng chứa ký tự ngoài từ điển (<unk>) của T5."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    truncated = 0
    unk_lines = 0
    unk_chars_seen: set[str] = set()

    for src in sources:
        formatted = format_seq2seq_input(src, prefix)
        ids = tokenizer(formatted, truncation=False)["input_ids"]
        if len(ids) > max_source_length:
            truncated += 1
        if unk_id is not None and unk_id in ids:
            unk_lines += 1
            if len(unk_chars_seen) < 20:
                for ch in set(src):
                    if not ch.isspace() and unk_id in tokenizer(ch, add_special_tokens=False)["input_ids"]:
                        unk_chars_seen.add(ch)

    return {
        "truncated_input_count": truncated,
        "unk_line_count": unk_lines,
        "unk_chars": sorted(unk_chars_seen),
    }

MODEL_SHORTHANDS = {
    "coedit": "grammarly/coedit-large",
    "coedit-large": "grammarly/coedit-large",
    "flan-t5-large": "google/flan-t5-large",
    "baseline": "baseline",
    "none": "baseline",
    "identity": "baseline",
}


def resolve_model_id(model_arg: str) -> str:
    """Cho phép truyền tên ngắn (vd: coedit-large, baseline) hoặc full HF repo id."""
    cleaned = model_arg.strip()
    if "/" in cleaned:
        return cleaned
    return MODEL_SHORTHANDS.get(cleaned.lower(), cleaned)


def is_baseline_mode(baseline_flag: bool, model_id: str) -> bool:
    return baseline_flag or model_id.strip().lower() == "baseline"


def slugify_model(model_id: str) -> str:
    """Chuyển HF repo id thành tên ngắn gọn, an toàn cho tên file (vd: coedit-large)."""
    base = model_id.strip().rstrip("/").split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "-", base)


def build_output_stem(
    model_id: str, lang: str, noise: str, baseline: bool = False, run_name: str | None = None
) -> str:
    """Tạo tên file chuẩn {model}_{lang}_{noise} theo C3, C4 và A5."""
    slug = run_name or ("baseline" if baseline else slugify_model(model_id))
    return f"{slug}_{lang}_{noise}"


def format_seq2seq_input(source: str, prefix: str) -> str:
    clean_source = source.strip()
    if not prefix:
        return clean_source
    return f"{prefix}{clean_source}"


def format_context_input(source: str, prefix: str, prev: str | None, next_: str | None) -> str:
    """Đầu vào có ngữ cảnh, đúng chuỗi train_common.format_seq2seq dựng lúc huấn luyện:
    NFC(tiền tố + dòng + "\n" + 120 byte cuối dòng trên + "\n" + 120 byte đầu dòng dưới)."""
    from train_common import line_with_context

    return unicodedata.normalize("NFC", prefix + line_with_context(source.strip(), prev, next_))


def postprocess_seq2seq_output(raw_output: str, prefix: str = "") -> tuple[str, bool]:
    """Gộp khoảng trắng, gỡ prefix bị lặp và chuẩn hóa NFC, trả về dự đoán cùng cờ lặp prefix."""
    prefix_echoed = False
    text = re.sub(r"\s+", " ", raw_output).strip()

    stripped_prefix = prefix.strip()
    if stripped_prefix and text.lower().startswith(stripped_prefix.lower()):
        text = text[len(stripped_prefix) :].strip()
        prefix_echoed = True

    text = unicodedata.normalize("NFC", text)
    return text, prefix_echoed


def normalize_baseline_prediction(source: str) -> str:
    """Baseline 'không sửa' theo C4: giữ nguyên source (đảm bảo chuẩn Unicode NFC)."""
    return unicodedata.normalize("NFC", str(source))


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


def is_t5_family(model_type: str | None) -> bool:
    return model_type in T5_FAMILY_MODEL_TYPES


def resolve_seq2seq_dtype(dtype_arg: str, model_type: str | None = None):
    """Chọn dtype an toàn cho họ T5, dùng bf16 khi được hỗ trợ hoặc fp32 thay cho fp16."""
    import torch

    if dtype_arg == "fp32":
        return torch.float32
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16" and is_t5_family(model_type):
        raise ValueError(
            f"Không chạy họ T5 ({model_type}) ở float16; dùng --dtype auto, bf16 hoặc fp32."
        )
    if dtype_arg == "fp16":
        print(
            "[R3][Cảnh báo] Họ mô hình T5/CoEdIT dễ bị tràn số NaN ở float16 trên GPU T4. "
            "Nếu thấy output rỗng, hãy đổi sang --dtype auto hoặc --dtype fp32.",
            file=sys.stderr,
        )
        return torch.float16

    # auto: dùng bfloat16 trên GPU Ampere+ (compute capability >= 8), còn lại dùng float32
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16
    return torch.float32


def read_model_config(model_id: str, revision: str | None = None):
    from transformers import AutoConfig

    try:
        return AutoConfig.from_pretrained(model_id, revision=revision)
    except (OSError, ValueError):
        return None


def read_model_type(model_id: str, revision: str | None = None) -> str | None:
    return getattr(read_model_config(model_id, revision), "model_type", None)


def load_seq2seq_model_and_tokenizer(
    model_id: str, dtype_arg: str, revision: str | None = None, family: str | None = None,
    device: str | None = None,
):
    """Load AutoModelForSeq2SeqLM + AutoTokenizer cho CoEdIT (T5ForConditionalGeneration)."""
    import importlib.util
    import torch
    import transformers
    from transformers import AutoTokenizer
    from provenance import portable_kernel_options

    if family:
        dtype = runner_v2.family_dtype(family, dtype_arg)
    else:
        dtype = resolve_seq2seq_dtype(dtype_arg, read_model_type(model_id, revision))
    has_cuda = device != "cpu" and torch.cuda.is_available()
    has_accelerate = importlib.util.find_spec("accelerate") is not None

    model = None
    loaded_class = None
    errors: dict[str, str] = {}

    for cls_name in ("AutoModelForSeq2SeqLM", "T5ForConditionalGeneration"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            errors[cls_name] = "không tồn tại trong phiên bản transformers hiện tại"
            continue

        # Chỉ dùng device_map='auto' khi đã cài accelerate; nếu không thì load chuẩn rồi .to('cuda')
        load_attempts: list[dict[str, Any]] = []
        if has_cuda and has_accelerate:
            load_attempts.append({"device_map": "auto"})
        load_attempts.append({})
        for attempt in load_attempts:
            attempt.update(portable_kernel_options())
        if revision is not None:
            for attempt in load_attempts:
                attempt["revision"] = revision

        for base_kwargs in load_attempts:
            try:
                kwargs = dict(base_kwargs)
                kwargs["dtype"] = dtype
                try:
                    model = cls.from_pretrained(model_id, **kwargs)
                except TypeError:
                    kwargs.pop("dtype", None)
                    kwargs["torch_dtype"] = dtype
                    model = cls.from_pretrained(model_id, **kwargs)

                if has_cuda and "device_map" not in base_kwargs:
                    model = model.to("cuda")
                loaded_class = cls_name
                break
            except Exception as exc:  # noqa: BLE001
                errors[f"{cls_name}({','.join(base_kwargs.keys()) or 'cpu/manual'})"] = (
                    f"{type(exc).__name__}: {exc}"
                )
        if model is not None:
            break

    if model is None:
        detail = "\n".join(f"  - {k}: {v}" for k, v in errors.items())
        raise RuntimeError(
            f"Không load được checkpoint Seq2Seq '{model_id}'. Chi tiết lỗi:\n{detail}"
        )

    from train_common import attach_saved_dsc

    attach_saved_dsc(model, model_id)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    # Encoder-decoder T5 dùng right padding chuẩn kết hợp attention_mask
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, loaded_class, dtype


def reached_token_limit(token_ids: list[int], eos_ids: set[int], max_new_tokens: int) -> bool:
    """Output bị cắt ở max_new_tokens: đủ độ dài mà chưa sinh EOS."""
    return len(token_ids) >= max_new_tokens and not eos_ids.intersection(token_ids)


def seq2seq_limit_flags(
    model, tokenizer, outputs, max_new_tokens: int, budgets: list[int] | None = None
) -> list[bool]:
    """Cờ chạm max_new_tokens cho từng dòng; vị trí 0 là decoder_start_token."""
    gen_config = getattr(model, "generation_config", None)
    eos = getattr(gen_config, "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    rows = outputs.tolist()
    if budgets:
        return [
            reached_token_limit(row[1 : 1 + limit], eos_ids, limit)
            for row, limit in zip(rows, budgets)
        ]
    return [reached_token_limit(row[1:], eos_ids, max_new_tokens) for row in rows]


def generate_seq2seq_batch(
    model,
    tokenizer,
    sources: list[str],
    prefix: str,
    max_new_tokens: int,
    max_source_length: int = 512,
    num_beams: int = 1,
    limit_flags: list[bool] | None = None,
    row_budgets: list[int] | None = None,
    score_rows: list[dict[str, Any]] | None = None,
    generate_kwargs: dict[str, Any] | None = None,
    mbart_mapping: bool = False,
    contexts: list[tuple[str | None, str | None]] | None = None,
) -> list[str]:
    """Sinh tham lam theo lô, hỗ trợ ngân sách từng dòng, điểm token và ánh xạ mBART đã huấn luyện."""
    import torch

    if contexts is not None:
        formatted_inputs = [format_context_input(s, prefix, prev, next_)
                            for s, (prev, next_) in zip(sources, contexts)]
    else:
        formatted_inputs = [format_seq2seq_input(s, prefix) for s in sources]
    if mbart_mapping:
        from train_common import mbart_protect

        formatted_inputs = [mbart_protect(text) for text in formatted_inputs]
    encoded = tokenizer(
        formatted_inputs,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_source_length,
    )
    target_device = getattr(model, "device", None)
    if target_device is not None:
        encoded = {k: v.to(target_device) for k, v in encoded.items()}

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": num_beams,
    }
    gen_config = getattr(model, "generation_config", None)
    if gen_config is not None:
        for attr in ("temperature", "top_p", "top_k", "min_p"):
            if hasattr(gen_config, attr):
                gen_kwargs[attr] = None
    extras, recorder = runner_v2.generation_extras(row_budgets, 1, score_rows)
    gen_kwargs.update(extras)
    gen_kwargs.update(generate_kwargs or {})

    with torch.inference_mode():
        outputs = model.generate(**encoded, **gen_kwargs)

    if limit_flags is not None:
        limit_flags.extend(
            seq2seq_limit_flags(model, tokenizer, outputs, max_new_tokens, row_budgets)
        )
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    if recorder is not None:
        score_rows.extend(runner_v2.collect_scores(
            tokenizer, outputs[:, 1:].tolist(), recorder.matrix(), decoded,
            runner_v2.stop_token_ids(model, tokenizer), row_budgets,
        ))
    if mbart_mapping:
        from train_common import mbart_restore

        decoded = [mbart_restore(text) for text in decoded]
    return decoded


def infer_default_lang(data_path: Path) -> str:
    stem = data_path.stem.lower()
    if stem.startswith("vi_") or "_vi_" in stem or stem == "vi":
        return "vi"
    if stem.startswith("en_") or "_en_" in stem or stem == "en":
        return "en"
    return "en"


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


def resolve_data_paths(data_args: list[Path] | None, baseline: bool) -> list[Path]:
    """Xác định danh sách file .jsonl đầu vào."""
    if data_args:
        missing = [str(p) for p in data_args if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Không tìm thấy file dữ liệu đầu vào: {', '.join(missing)}")
        return data_args

    if baseline:
        existing = [p for p in DEFAULT_BASELINE_DATASETS if p.exists()]
        if not existing:
            expected = ", ".join(str(p) for p in DEFAULT_BASELINE_DATASETS)
            raise FileNotFoundError(
                f"Chế độ --baseline không truyền --data và chưa tìm thấy file mặc định ({expected})."
            )
        return existing

    raise ValueError("Cần truyền --data <path_to_jsonl> khi chạy mô hình Seq2Seq.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy inference Seq2Seq tiếng Anh (CoEdIT) & tạo baseline không sửa (R3)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_COEDIT_MODEL,
        help=f"Hugging Face checkpoint ID hoặc 'baseline' (mặc định: {DEFAULT_COEDIT_MODEL}).",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Chạy chế độ baseline 'không sửa' (prediction = source) cho các file ở --data, không cần GPU.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=None,
        help="Một hoặc nhiều file dữ liệu .jsonl đầu vào (vd: data/en_test.jsonl).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=DEFAULT_COEDIT_PREFIX,
        help=f"Tiền tố đầu vào cho CoEdIT (mặc định: {DEFAULT_COEDIT_PREFIX!r}).",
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
        default=8,
        help="Batch size khi inference Seq2Seq (mặc định: 8).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=None,
        help="Số token sinh tối đa theo C1 (mặc định: 256; --v2 dùng quy tắc theo dòng của họ).",
    )
    parser.add_argument(
        "--max_source_length",
        type=int,
        default=None,
        help="Độ dài tối đa của chuỗi đầu vào encoder (mặc định: 512; --v2 với ByT5: 320).",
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
        choices=("auto", "bf16", "fp32", "fp16"),
        default="auto",
        help="Độ chính xác trọng số (mặc định: auto -> bf16 trên Ampere+, fp32 trên T4/CPU để tránh NaN).",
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
        help="Chạy thử toàn bộ pipeline (đọc dữ liệu, ghép prefix, hậu xử lý, ghi file) KHÔNG load model GPU.",
    )
    parser.add_argument("--revision", default=None, help="Model/tokenizer commit revision.")
    parser.add_argument(
        "--run_name",
        default=None,
        help="Thay slug mô hình trong tên file đầu ra (bắt buộc với checkpoint cục bộ).",
    )
    parser.add_argument("--num_beams", type=int, default=1, help="Số beam (mặc định: 1, greedy).")
    parser.add_argument(
        "--skip_empty_sources",
        action="store_true",
        help="Không đưa dòng nguồn rỗng vào mô hình; prediction để rỗng.",
    )
    add_v2_arguments(parser)
    return parser.parse_args(argv)


def add_v2_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--v2",
        action="store_true",
        help="Quy ước v2: results/v2, độ dài và dtype theo họ, không đọc nhãn nhiễu khi sinh.",
    )
    parser.add_argument(
        "--family",
        choices=("auto", *runner_v2.FAMILIES),
        default="auto",
        help="Họ mô hình cho quy tắc độ dài và dtype ở --v2 (mặc định: đọc từ config).",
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
        help="File phụ {id, prev, next} của cùng tập; mặc định đọc prev/next của bản ghi.",
    )
    runner_v2.add_mode_argument(parser)


def main(argv: list[str] | None = None) -> list[Path]:
    import provenance

    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("--batch_size phải >= 1")
    if args.num_beams < 1:
        raise ValueError("--num_beams phải >= 1")
    provenance.validate_run_name(args.run_name)
    runner_v2.check_v2_options(args)

    set_seed(args.seed)
    model_id = resolve_model_id(args.model)
    baseline = is_baseline_mode(args.baseline, model_id)
    if args.v2 and baseline:
        raise ValueError("--v2 không có chế độ baseline: evaluate_v2 chấm trực tiếp chuỗi OCR.")
    if args.v2 and args.max_new_tokens is not None:
        raise ValueError("--v2 dùng quy tắc độ dài theo họ mô hình; bỏ --max_new_tokens.")
    if not args.v2:
        args.max_new_tokens = 256 if args.max_new_tokens is None else args.max_new_tokens
        args.max_source_length = args.max_source_length or 512
    data_paths = resolve_data_paths(args.data, baseline=baseline)
    identity = {} if baseline else provenance.model_identity(model_id)
    training_manifest = None if baseline else provenance.read_training_manifest(model_id)
    mbart_mapping = runner_v2.uses_mbart_mapping(training_manifest)
    if args.context_file is not None and not args.context:
        raise ValueError("--context_file chỉ dùng cùng --context.")
    if args.context and len(data_paths) != 1 and args.context_file is not None:
        raise ValueError("--context_file chỉ đi với một file --data.")
    trained_context = ((training_manifest or {}).get("recipe") or {}).get("context")
    if trained_context is not None and bool(trained_context) != args.context:
        raise ValueError(
            f"Checkpoint huấn luyện với context={bool(trained_context)}; chạy "
            f"{'cùng' if trained_context else 'không có'} --context."
        )
    if args.context_file is not None and (
        runner_v2.context_set_name(args.context_file) != runner_v2.context_set_name(data_paths[0])
    ):
        raise ValueError(f"File ngữ cảnh {args.context_file} không thuộc tập của {data_paths[0]}.")

    protected = args.v2 or (not baseline and provenance.is_local_checkpoint(model_id))
    if args.v2:
        args.out_dir, args.log_dir = runner_v2.resolve_v2_dirs(args.out_dir, args.log_dir)
    else:
        args.out_dir = args.out_dir or Path("results/predictions")
        args.log_dir = args.log_dir or Path("results/logs")
        if protected:
            assert_v2_path(args.out_dir)
            assert_v2_path(args.log_dir)

    protocol = None
    if protected and (not args.dry_run or args.official_test):
        protocol = runner_v2.gate_test_access(
            data_paths, args.official_test, "run_seq2seq_en",
            {"model_id": model_id, "run_name": args.run_name,
             "argv": list(sys.argv[1:] if argv is None else argv), **identity},
        )
    family = None
    if args.v2:
        family = args.family
        if family == "auto":
            config = read_model_config(model_id, args.revision)
            if config is None and not args.dry_run:
                raise ValueError(f"Không đọc được config của {model_id}; truyền --family.")
            family = runner_v2.detect_family(config) if config is not None else None
        if args.context and args.max_source_length is None:
            args.max_source_length = runner_v2.context_max_source(family or "")
        args.max_source_length = runner_v2.family_max_source(
            family or "", args.max_source_length, 512
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    model = tokenizer = loaded_class = dtype = None
    gpu_name = "baseline_cpu" if baseline else ("dry_run" if args.dry_run else "CPU")
    torch_version = transformers_version = "n/a"

    if not baseline and not args.dry_run:
        import torch
        import transformers

        torch_version = torch.__version__
        transformers_version = transformers.__version__
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print(f"[R3] Loading {model_id} (dtype={args.dtype}, device={gpu_name})...")
        t_load = time.time()
        model, tokenizer, loaded_class, dtype = load_seq2seq_model_and_tokenizer(
            model_id, dtype_arg=args.dtype, revision=args.revision,
            **({"family": family} if args.v2 else {}),
        )
        print(
            f"[R3] Loaded via {loaded_class} ({type(model).__name__}), "
            f"dtype={dtype} in {time.time() - t_load:.1f}s"
        )

    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:
        tqdm = None

    written_files: list[Path] = []
    newline = "\n" if args.v2 else None
    v2_config: dict[str, Any] = {}
    if args.v2:
        v2_config = {
            "v2": True, "family": family, "official_test": args.official_test,
            "protocol_sha256": protocol["protocol_sha256"] if protocol else None,
        }
    if args.save_scores:
        v2_config["save_scores"] = True
    if mbart_mapping:
        v2_config["mbart_mapping"] = True

    for data_path in data_paths:
        records = read_jsonl(data_path)
        context = None
        context_config: dict[str, Any] = {}
        if args.context:
            context = runner_v2.read_context(args.context_file, records)
            context_config = runner_v2.context_config(args.context_file)
        default_lang = infer_default_lang(data_path)
        tag = runner_v2.dataset_tag(data_path)
        if args.v2:
            grouped = runner_v2.group_by_lang(records, default_lang, tag)
        else:
            grouped = group_records(records, noise_filter=args.noise, default_lang=default_lang)
        if not grouped:
            raise ValueError(f"Không có dòng nào phù hợp trong {data_path} (noise={args.noise}).")

        for (lang, noise), group in sorted(grouped.items()):
            if args.limit is not None:
                group = group[: args.limit]

            prefix = runner_v2.resolve_prefix(args.prefix, lang)
            if args.v2:
                system = runner_v2.system_tag(args.run_name or slugify_model(model_id), tag)
                stem = f"{system}_{lang}"
                out_path = args.out_dir / runner_v2.BY_LANG / f"{stem}.jsonl"
                out_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                stem = build_output_stem(
                    model_id, lang=lang, noise=noise, baseline=baseline, run_name=args.run_name
                )
                out_path = args.out_dir / f"{stem}.jsonl"
            meta_path = args.log_dir / f"{stem}.meta.json"
            scores_path = args.log_dir / f"{stem}.scores.jsonl"

            if baseline:
                t_start = time.time()
                ordered_rows = []
                empty_count = 0
                for rec in group:
                    pred = normalize_baseline_prediction(str(rec["source"]))
                    if not pred:
                        empty_count += 1
                    ordered_rows.append(
                        {
                            "id": rec["id"],
                            "source": rec["source"],
                            "prediction": pred,
                        }
                    )
                with out_path.open("w", encoding="utf-8") as fout:
                    for row in ordered_rows:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                elapsed = time.time() - t_start
                meta = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "model_id": "baseline",
                    "loaded_class": "IdentityBaseline",
                    "dtype": "n/a",
                    "gpu": gpu_name,
                    "torch_version": torch_version,
                    "transformers_version": transformers_version,
                    "data_path": display_posix_path(data_path),
                    "prefix": "",
                    "lang": lang,
                    "noise": noise,
                    "split": str(group[0].get("split", "")),
                    "seed": args.seed,
                    "decoding": "identity_copy",
                    "max_new_tokens": 0,
                    "batch_size": len(group),
                    "baseline": True,
                    "dry_run": args.dry_run,
                    "total_lines": len(group),
                    "processed_this_run": len(group),
                    "resumed_lines": 0,
                    "prefix_echo_count": 0,
                    "empty_prediction_count": empty_count,
                    "unchanged_count": len(group),
                    "elapsed_sec": round(elapsed, 4),
                    "sec_per_line": round(elapsed / len(group), 6) if group else 0.0,
                    "output_path": display_posix_path(out_path),
                }
                meta_path.write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                print(f"[R3][Baseline] Xong {out_path} ({len(ordered_rows)} dòng)")
                written_files.append(out_path)
                continue

            prev_meta: dict[str, Any] = {}
            if not args.no_resume and meta_path.is_file():
                try:
                    prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    prev_meta = {}

            existing = {} if args.no_resume else load_existing_predictions(out_path)
            run_info = provenance.run_provenance(data_path, Path(__file__), {
                "model_id": model_id, "revision": args.revision, "dtype": args.dtype,
                "resolved_model_revision": provenance.model_revision(model),
                "effective_dtype": str(dtype), "gpu": gpu_name,
                "torch_version": torch_version, "transformers_version": transformers_version,
                "batch_size": args.batch_size, "seed": args.seed, "num_beams": args.num_beams,
                "max_new_tokens": args.max_new_tokens, "max_source_length": args.max_source_length,
                "prefix": args.prefix, "dry_run": args.dry_run,
                "lang": lang, "noise": None if args.v2 else noise, "limit": args.limit,
                "run_name": args.run_name, "skip_empty_sources": args.skip_empty_sources,
                **identity, **v2_config, **context_config,
                **({"dataset_tag": tag} if args.v2 else {}),
            })
            provenance.validate_resume(existing, group, prev_meta, run_info)
            meta_path.write_text(
                json.dumps({**prev_meta, **run_info}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8", newline=newline,
            )
            pending = [rec for rec in group if str(rec["id"]) not in existing]
            if args.save_scores and existing:
                scored = (
                    {str(row["id"]) for row in read_jsonl(scores_path)}
                    if scores_path.exists() else set()
                )
                if not set(existing) <= scored:
                    raise ValueError("Resume thiếu điểm token cho output đã có; dùng thư mục mới.")
            if args.save_scores and (args.no_resume or not existing) and scores_path.exists():
                scores_path.unlink()
            generate_kwargs: dict[str, Any] = {}
            if family == "mbart" and tokenizer is not None:
                generate_kwargs = runner_v2.mbart_generation_kwargs(tokenizer, lang)

            print(
                f"[R3] {stem}: tổng={len(group)}, đã có={len(existing)}, cần chạy={len(pending)}"
            )

            if args.no_resume and out_path.exists():
                out_path.unlink()

            t_start = time.time()
            prefix_echo_this_run = 0
            empty_generated = 0
            generated_now = 0
            limit_hits_this_run = 0
            processed_now = 0

            batches = [
                pending[i : i + args.batch_size]
                for i in range(0, len(pending), args.batch_size)
            ]
            iterator = tqdm(batches, desc=stem, unit="batch") if tqdm is not None else batches

            scores_file = (
                scores_path.open("a", encoding="utf-8", newline=newline)
                if args.save_scores else None
            )
            with out_path.open("a", encoding="utf-8", newline=newline) as fout:
                for batch in iterator:
                    sources = [str(rec["source"]) for rec in batch]
                    skipped = {
                        i for i, s in enumerate(sources)
                        if args.skip_empty_sources and not s.strip()
                    }
                    active = [i for i in range(len(sources)) if i not in skipped]
                    active_sources = [sources[i] for i in active]
                    mappings: dict[int, dict[str, str]] = {}
                    if args.mode == "gec":
                        prepared = {i: runner_v2.gec_source(sources[i]) for i in active}
                        mappings = {i: mapping for i, (_, mapping) in prepared.items()}
                        active_sources = [prepared[i][0] for i in active]
                    raw_outputs = [""] * len(sources)
                    extra: dict[str, Any] = {}
                    if args.v2 and tokenizer is not None and active_sources:
                        # Ngân sách tính trên nguồn gốc (trước placeholder số), như train_seq2seq.
                        extra["row_budgets"] = runner_v2.row_budgets(
                            family, tokenizer, [sources[i].strip() for i in active]
                        )
                        extra["generate_kwargs"] = generate_kwargs
                    generated_scores: list[dict[str, Any]] = []
                    if args.save_scores:
                        extra["score_rows"] = generated_scores
                    if mbart_mapping:
                        extra["mbart_mapping"] = True
                    if args.context:
                        extra["contexts"] = [
                            runner_v2.context_pair(batch[i], context) for i in active
                        ]

                    if not active_sources:
                        generated = []
                    elif args.dry_run:
                        # Mô phỏng toàn bộ bước ghép prefix và gỡ/hậu xử lý trên CPU
                        generated = [
                            format_seq2seq_input(s, prefix)[len(prefix) :]
                            if prefix
                            else s
                            for s in active_sources
                        ]
                    else:
                        limit_flags: list[bool] = []
                        generated = generate_seq2seq_batch(
                            model=model,
                            tokenizer=tokenizer,
                            sources=active_sources,
                            prefix=prefix,
                            max_new_tokens=args.max_new_tokens,
                            max_source_length=args.max_source_length,
                            num_beams=args.num_beams,
                            limit_flags=limit_flags,
                            **extra,
                        )
                        limit_hits_this_run += sum(limit_flags)
                    row_scores: dict[int, dict[str, Any]] = {}
                    for position, (i, raw_out) in enumerate(zip(active, generated)):
                        raw_outputs[i] = raw_out
                        if generated_scores:
                            row_scores[i] = generated_scores[position]
                    generated_now += len(generated)

                    for index, (rec, raw_out) in enumerate(zip(batch, raw_outputs)):
                        if scores_file is not None:
                            reason = "empty_source" if index in skipped else "dry_run"
                            score = row_scores.get(index) or runner_v2.empty_score_row(reason)
                            scores_file.write(
                                json.dumps({"id": rec["id"], **score}, ensure_ascii=False) + "\n"
                            )
                        pred, echoed = postprocess_seq2seq_output(raw_out, prefix=prefix)
                        pred = runner_v2.restore_placeholders(pred, mappings.get(index, {}))
                        if echoed:
                            prefix_echo_this_run += 1
                        if not pred and index not in skipped:
                            empty_generated += 1

                        out_rec = {
                            "id": rec["id"],
                            "source": rec["source"],
                            "prediction": pred,
                        }
                        fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                        processed_now += 1
                    fout.flush()
                    if scores_file is not None:
                        scores_file.flush()
            if scores_file is not None:
                scores_file.close()

            elapsed_this_run = time.time() - t_start if processed_now > 0 else 0.0

            if generated_now > 0 and empty_generated == generated_now and not args.dry_run:
                raise RuntimeError(
                    f"Toàn bộ {generated_now} dòng dự đoán ở {out_path} đều rỗng! "
                    "Nhiều khả năng mô hình T5 bị tràn số NaN do dtype không tương thích. "
                    "Hãy chạy lại với --dtype fp32 --no_resume."
                )

            # Đảm bảo thứ tự dòng trong file output khớp 100% với tập input
            final_map = load_existing_predictions(out_path)
            ordered_rows = [
                final_map[str(rec["id"])] for rec in group if str(rec["id"]) in final_map
            ]
            if len(ordered_rows) != len(group):
                raise RuntimeError(
                    f"Số dòng output ({len(ordered_rows)}) != input ({len(group)}) cho {out_path}"
                )
            with out_path.open("w", encoding="utf-8", newline=newline) as fout:
                for row in ordered_rows:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            cell_files = []
            if args.v2:
                cell_files = runner_v2.write_cell_views(
                    ordered_rows, group, args.out_dir, system, lang
                )
            if args.save_scores:
                runner_v2.reorder_jsonl(scores_path, [str(rec["id"]) for rec in group])

            # Thống kê trên toàn bộ tập output hoàn chỉnh (bảo toàn chính xác cả khi resume)
            def norm_ws(value: str) -> str:
                return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(value))).strip()
            total_empty_count = sum(1 for row in ordered_rows if not norm_ws(row["prediction"]))
            total_unchanged_count = sum(
                1 for row in ordered_rows if norm_ws(row["prediction"]) == norm_ws(row["source"])
            )
            prev_elapsed = float(prev_meta.get("elapsed_sec", 0.0)) if existing else 0.0
            total_elapsed = round(prev_elapsed + elapsed_this_run, 2)
            prev_echo = int(prev_meta.get("prefix_echo_count", 0)) if existing else 0
            total_prefix_echo = prev_echo + prefix_echo_this_run
            prev_hits = int(prev_meta.get("max_new_tokens_hit_count", 0)) if existing else 0

            tok_diag: dict[str, Any] = {}
            if tokenizer is not None:
                tok_diag = tokenizer_diagnostics(
                    tokenizer=tokenizer,
                    sources=[str(rec["source"]) for rec in group],
                    prefix=prefix,
                    max_source_length=args.max_source_length,
                )
            elif "truncated_input_count" in prev_meta:
                tok_diag = {
                    k: prev_meta[k]
                    for k in ("truncated_input_count", "unk_line_count", "unk_chars")
                    if k in prev_meta
                }

            meta = {
                **run_info,
                "model_revision": provenance.model_revision(model),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_id": model_id,
                "revision": args.revision,
                "run_name": args.run_name,
                "training_manifest": training_manifest,
                "loaded_class": loaded_class or prev_meta.get("loaded_class"),
                "dtype": str(dtype) if dtype is not None else str(prev_meta.get("dtype", "n/a")),
                "gpu": gpu_name,
                **provenance.model_kernel_backend(model),
                "torch_version": torch_version,
                "transformers_version": transformers_version,
                "data_path": display_posix_path(data_path),
                "prefix": args.prefix,
                "lang": lang,
                "noise": None if args.v2 else noise,
                "split": tag if args.v2 else str(group[0].get("split", "")),
                "seed": args.seed,
                "decoding": "greedy" if args.num_beams == 1 else "beam",
                "num_beams": args.num_beams,
                "max_new_tokens": args.max_new_tokens,
                "max_source_length": args.max_source_length,
                "batch_size": args.batch_size,
                "baseline": False,
                "dry_run": args.dry_run,
                "total_lines": len(group),
                "processed_this_run": processed_now,
                "resumed_lines": len(group) - processed_now,
                "prefix_echo_count": total_prefix_echo,
                "empty_prediction_count": total_empty_count,
                "empty_source_count": sum(1 for rec in group if not str(rec["source"]).strip()),
                "skip_empty_sources": args.skip_empty_sources,
                "max_new_tokens_hit_count": prev_hits + limit_hits_this_run,
                "unchanged_count": total_unchanged_count,
                **tok_diag,
                "elapsed_sec": total_elapsed,
                "sec_per_line": round(total_elapsed / len(ordered_rows), 4)
                if ordered_rows
                else 0.0,
                "output_path": display_posix_path(out_path),
            }
            if args.v2:
                meta.update({
                    "family": family,
                    "prefix_resolved": prefix,
                    "postprocess": runner_v2.POSTPROCESS,
                    "protocol": protocol,
                    "cell_files": [display_posix_path(path) for path in cell_files],
                })
            if args.save_scores:
                meta["scores_path"] = display_posix_path(scores_path)
            meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                newline=newline,
            )

            print(
                f"[R3] Xong {out_path} ({len(ordered_rows)} dòng) | "
                f"empty={total_empty_count}/{len(ordered_rows)}, "
                f"prefix_echo={total_prefix_echo}/{len(ordered_rows)}, "
                f"tốc độ={meta['sec_per_line']:.2f}s/dòng"
            )
            written_files.append(out_path)
            written_files.extend(cell_files)
            if args.save_scores:
                written_files.append(scores_path)

    runner_v2.log_test_outputs(protocol, "run_seq2seq_en", written_files)
    return written_files


if __name__ == "__main__":
    main()
