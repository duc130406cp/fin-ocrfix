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
    existing: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return existing
    for rec in read_jsonl(path):
        rec_id = str(rec.get("id", ""))
        if rec_id:
            existing[rec_id] = rec
    return existing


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


def load_model_and_tokenizer(model_id: str, dtype_arg: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dtype = resolve_dtype(dtype_arg)
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    kwargs: dict[str, Any] = {"dtype": dtype}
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
    parser.add_argument("--max_input_length", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("--batch_size phải >= 1")

    set_seed(args.seed)
    model_id = resolve_model_id(args.model)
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
        model, tokenizer, dtype, device = load_model_and_tokenizer(model_id, dtype_arg=args.dtype)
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

        elapsed = time.time() - t_start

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
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
            "dry_run": args.dry_run,
            "total_lines": len(group),
            "processed_this_run": processed_now,
            "resumed_lines": len(group) - processed_now,
            "empty_prediction_count": empty_count,
            "elapsed_sec": round(elapsed, 2),
            "sec_per_line": round(elapsed / processed_now, 4) if processed_now else 0.0,
            "output_path": str(out_path),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[R2] Xong {out_path} ({len(ordered_rows)} dòng, empty={empty_count})")


if __name__ == "__main__":
    main()
