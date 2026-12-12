#!/usr/bin/env python3
"""Inference Seq2Seq tiếng Việt (BARTpho) hậu xử lý lỗi OCR (R2)."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_VI_MODEL = "bmd1905/vietnamese-correction-v2"

MODEL_SHORTHANDS = {
    "vietnamese-correction-v2": "bmd1905/vietnamese-correction-v2",
    "bmd1905": "bmd1905/vietnamese-correction-v2",
    "vn-spell-correction-small": "nrl-ai/vn-spell-correction-small",
    "nrl-small": "nrl-ai/vn-spell-correction-small",
}


# Giới hạn input (token) theo model card:
# - bmd1905: ví dụ trên model card dùng max_length=512 (max_position_embeddings=1024).
# - nrl-ai small: train với input/target 256 token; model card ghi input bị cắt ở 256.
MODEL_MAX_INPUT = {
    "bmd1905/vietnamese-correction-v2": 512,
    "nrl-ai/vn-spell-correction-small": 256,
}
FALLBACK_MAX_INPUT = 256


def default_max_input_length(model_id: str) -> int:
    return MODEL_MAX_INPUT.get(model_id, FALLBACK_MAX_INPUT)


def tokenizer_diagnostics(tokenizer, sources: list[str], max_input_length: int) -> dict[str, Any]:
    """Đếm dòng bị cắt cụt và dòng có token <unk>.

    BARTpho-syllable dùng từ điển rút gọn (~40k), ký tự ngoài từ điển thành <unk> và bị
    xoá khi decode với skip_special_tokens=True -> có thể làm mất ký tự/số. Ghi vào meta
    để giải thích các trường hợp bảo toàn số liệu thấp.
    """
    unk_id = getattr(tokenizer, "unk_token_id", None)
    truncated, unk_lines, unk_examples = 0, 0, []
    for src in sources:
        ids = tokenizer(unicodedata.normalize("NFC", src.strip()), truncation=False)["input_ids"]
        if len(ids) > max_input_length:
            truncated += 1
        if unk_id is not None and unk_id in ids:
            unk_lines += 1
            if len(unk_examples) < 5:
                # Ký tự nào tự nó encode ra <unk>.
                bad = sorted({
                    ch for ch in set(src) if not ch.isspace()
                    and unk_id in tokenizer(ch, add_special_tokens=False)["input_ids"]
                })
                unk_examples.append({"source": src, "unk_chars": bad})
    return {
        "truncated_input_count": truncated,
        "unk_line_count": unk_lines,
        "unk_examples": unk_examples,
    }


def resolve_model_id(model_arg: str) -> str:
    cleaned = model_arg.strip()
    if "/" in cleaned:
        return cleaned
    return MODEL_SHORTHANDS.get(cleaned.lower(), cleaned)


def slugify_model(model_id: str) -> str:
    base = model_id.strip().rstrip("/").split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "-", base)


def build_output_stem(model_id: str, lang: str, noise: str) -> str:
    return f"{slugify_model(model_id)}_{lang}_{noise}"


def postprocess_output(raw_output: str) -> str:
    text = re.sub(r"\s+", " ", raw_output).strip()
    return unicodedata.normalize("NFC", text)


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
    from provenance import load_predictions

    return load_predictions(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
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


def load_model_and_tokenizer(model_id: str, dtype_arg: str, revision: str | None = None):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from provenance import portable_kernel_options

    dtype = resolve_dtype(dtype_arg)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)

    kwargs: dict[str, Any] = {"dtype": dtype, **portable_kernel_options()}
    if revision is not None:
        kwargs["revision"] = revision
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, **kwargs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    return model, tokenizer, dtype, device


def generate_batch(
    model,
    tokenizer,
    sources: list[str],
    device,
    max_input_length: int,
    max_new_tokens: int,
) -> list[str]:
    import torch

    cleaned = [unicodedata.normalize("NFC", s.strip()) for s in sources]
    inputs = tokenizer(
        cleaned,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_length,
    ).to(device)

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
    }
    gen_config = getattr(model, "generation_config", None)
    if gen_config is not None:
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_config, attr):
                gen_kwargs[attr] = None

    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return [postprocess_output(text) for text in decoded]


def group_records(
    records: list[dict[str, Any]],
    noise_filter: str,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        lang = str(rec.get("lang") or "vi").lower()
        noise = str(rec.get("noise") or "unknown").lower()
        if noise_filter != "all" and noise != noise_filter:
            continue
        grouped[(lang, noise)].append(rec)
    return dict(grouped)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy inference Seq2Seq tiếng Việt (BARTpho) hậu xử lý lỗi OCR (R2)."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_VI_MODEL)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--log_dir", type=Path, default=Path("results/logs"))
    parser.add_argument("--noise", type=str, choices=("all", "light", "heavy"), default="all")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--max_input_length",
        type=int,
        default=None,
        help="Mặc định theo model card: bmd1905=512, nrl-ai small=256.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--revision", default=None, help="Model/tokenizer commit revision.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import provenance

    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("--batch_size phải >= 1")

    set_seed(args.seed)
    model_id = resolve_model_id(args.model)
    if args.max_input_length is None:
        args.max_input_length = default_max_input_length(model_id)
    records = read_jsonl(args.data)
    grouped = group_records(records, noise_filter=args.noise)
    if not grouped:
        raise ValueError(f"Không có dòng nào phù hợp trong {args.data} (noise={args.noise}).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    model = tokenizer = dtype = device = None
    gpu_name = "dry_run"
    torch_version = transformers_version = "n/a"

    if not args.dry_run:
        import torch
        import transformers

        torch_version = torch.__version__
        transformers_version = transformers.__version__
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        t_load = time.time()
        model, tokenizer, dtype, device = load_model_and_tokenizer(
            model_id, dtype_arg=args.dtype, revision=args.revision
        )
        print(f"[R2] Loaded {model_id} ({dtype}, {gpu_name}) in {time.time() - t_load:.1f}s")

    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:
        tqdm = None

    for (lang, noise), group in sorted(grouped.items()):
        if args.limit is not None:
            group = group[: args.limit]

        stem = build_output_stem(model_id, lang=lang, noise=noise)
        out_path = args.out_dir / f"{stem}.jsonl"
        meta_path = args.log_dir / f"{stem}.meta.json"

        existing = {} if args.no_resume else load_existing_predictions(out_path)
        previous_meta = provenance.read_meta(meta_path) if existing else {}
        run_info = provenance.run_provenance(args.data, Path(__file__), {
            "model_id": model_id, "revision": args.revision, "dtype": args.dtype,
            "resolved_model_revision": provenance.model_revision(model),
            "effective_dtype": str(dtype), "gpu": gpu_name,
            "torch_version": torch_version, "transformers_version": transformers_version,
            "batch_size": args.batch_size, "seed": args.seed, "num_beams": 1,
            "max_new_tokens": args.max_new_tokens, "max_input_length": args.max_input_length,
            "dry_run": args.dry_run, "lang": lang, "noise": noise, "limit": args.limit,
        })
        provenance.validate_resume(existing, group, previous_meta, run_info)
        meta_path.write_text(json.dumps({**previous_meta, **run_info}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending = [rec for rec in group if str(rec["id"]) not in existing]

        if args.no_resume and out_path.exists():
            out_path.unlink()

        t_start = time.time()
        empty_count = 0
        processed_now = 0

        batches = [
            pending[i : i + args.batch_size]
            for i in range(0, len(pending), args.batch_size)
        ]
        iterator = tqdm(batches, desc=stem, unit="batch") if tqdm is not None else batches

        with out_path.open("a", encoding="utf-8") as fout:
            for batch in iterator:
                sources = [str(rec["source"]) for rec in batch]
                if args.dry_run:
                    preds = [postprocess_output(s) for s in sources]
                else:
                    preds = generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        sources=sources,
                        device=device,
                        max_input_length=args.max_input_length,
                        max_new_tokens=args.max_new_tokens,
                    )

                for rec, pred in zip(batch, preds):
                    if not pred:
                        empty_count += 1
                    out_rec = {
                        "id": rec["id"],
                        "source": rec["source"],
                        "prediction": pred,
                    }
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    processed_now += 1
                fout.flush()

        elapsed = time.time() - t_start + float(previous_meta.get("elapsed_sec", 0.0))

        diag: dict[str, Any] = {}
        if tokenizer is not None:
            diag = tokenizer_diagnostics(
                tokenizer, [str(rec["source"]) for rec in group], args.max_input_length
            )
            if diag["truncated_input_count"]:
                print(f"[R2][cảnh báo] {diag['truncated_input_count']} dòng dài hơn "
                      f"{args.max_input_length} token, đã bị cắt.")
            if diag["unk_line_count"]:
                print(f"[R2][cảnh báo] {diag['unk_line_count']} dòng có token <unk> "
                      f"(ký tự ngoài từ điển BARTpho, sẽ mất khi decode).")

        final_map = load_existing_predictions(out_path)
        ordered_rows = [final_map[str(rec["id"])] for rec in group if str(rec["id"]) in final_map]
        if len(ordered_rows) != len(group):
            raise RuntimeError(
                f"Số dòng output ({len(ordered_rows)}) != input ({len(group)}) cho {out_path}"
            )
        with out_path.open("w", encoding="utf-8") as fout:
            for row in ordered_rows:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

        meta = {
            **run_info,
            "model_revision": provenance.model_revision(model),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": model_id,
            "dtype": str(dtype),
            "gpu": gpu_name,
            "torch_version": torch_version,
            "transformers_version": transformers_version,
            "data_path": str(args.data),
            "lang": lang,
            "noise": noise,
            "split": str(group[0].get("split", "")),
            "seed": args.seed,
            "decoding": "greedy",
            "num_beams": 1,
            "max_new_tokens": args.max_new_tokens,
            "max_input_length": args.max_input_length,
            "batch_size": args.batch_size,
            "dry_run": args.dry_run,
            "total_lines": len(group),
            "processed_this_run": processed_now,
            "resumed_lines": len(group) - processed_now,
            "empty_prediction_count": sum(not row["prediction"] for row in ordered_rows),
            "unchanged_count": sum(
                1 for row in ordered_rows
                if postprocess_output(str(row["source"])) == row["prediction"]
            ),
            **diag,
            "elapsed_sec": round(elapsed, 2),
            "sec_per_line": round(elapsed / len(group), 4) if group else 0.0,
            "output_path": str(out_path),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[R2] Xong {out_path} ({len(ordered_rows)} dòng, empty={empty_count})")


if __name__ == "__main__":
    main()
