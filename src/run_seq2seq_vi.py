#!/usr/bin/env python3
"""Chạy inference BARTpho để hậu xử lý lỗi OCR tiếng Việt."""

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

DEFAULT_VI_MODEL = "bmd1905/vietnamese-correction-v2"

MODEL_SHORTHANDS = {
    "vietnamese-correction-v2": "bmd1905/vietnamese-correction-v2",
    "bmd1905": "bmd1905/vietnamese-correction-v2",
    "vn-spell-correction-small": "nrl-ai/vn-spell-correction-small",
    "nrl-small": "nrl-ai/vn-spell-correction-small",
}


# Giới hạn token theo model card: bmd1905 dùng 512, nrl-ai small dùng 256.
MODEL_MAX_INPUT = {
    "bmd1905/vietnamese-correction-v2": 512,
    "nrl-ai/vn-spell-correction-small": 256,
}
FALLBACK_MAX_INPUT = 256


def default_max_input_length(model_id: str) -> int:
    return MODEL_MAX_INPUT.get(model_id, FALLBACK_MAX_INPUT)


def tokenizer_diagnostics(
    tokenizer, sources: list[str], max_input_length: int, prefix: str = ""
) -> dict[str, Any]:
    """Đếm dòng bị cắt cụt và dòng có token <unk> để ghi vào metadata."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    truncated, unk_lines, unk_examples = 0, 0, []
    for src in sources:
        ids = tokenizer(format_input(src, prefix), truncation=False)["input_ids"]
        if len(ids) > max_input_length:
            truncated += 1
        if unk_id is not None and unk_id in ids:
            unk_lines += 1
            if len(unk_examples) < 5:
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


def build_output_stem(model_id: str, lang: str, noise: str, run_name: str | None = None) -> str:
    return f"{run_name or slugify_model(model_id)}_{lang}_{noise}"


def format_input(source: str, prefix: str = "") -> str:
    return unicodedata.normalize("NFC", prefix + source.strip())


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


def resolve_dtype(dtype_arg: str, model_type: str | None = None):
    """BART giữ quy tắc v1 (fp16 trên GPU không có bf16); họ T5 dùng quy tắc của run_seq2seq_en."""
    import torch
    from run_seq2seq_en import is_t5_family, resolve_seq2seq_dtype

    if is_t5_family(model_type):
        return resolve_seq2seq_dtype(dtype_arg, model_type)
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
    model_id: str, dtype_arg: str, revision: str | None = None, family: str | None = None,
    device: str | None = None,
):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from provenance import portable_kernel_options
    from run_seq2seq_en import read_model_type

    if family:
        dtype = runner_v2.family_dtype(family, dtype_arg)
    else:
        dtype = resolve_dtype(dtype_arg, read_model_type(model_id, revision))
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

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    from train_common import attach_saved_dsc

    attach_saved_dsc(model, model_id)
    model.eval()
    return model, tokenizer, dtype, device


def generate_batch(
    model,
    tokenizer,
    sources: list[str],
    device,
    max_input_length: int,
    max_new_tokens: int,
    prefix: str = "",
    num_beams: int = 1,
    limit_flags: list[bool] | None = None,
    row_budgets: list[int] | None = None,
    score_rows: list[dict[str, Any]] | None = None,
    generate_kwargs: dict[str, Any] | None = None,
    mbart_mapping: bool = False,
) -> list[str]:
    """mbart_mapping: ánh xạ '…' và khoảng trắng kép của train_common quanh tách từ và giải mã, như lúc
    huấn luyện mBART-50; điểm token tính trên chuỗi mô hình sinh."""
    import torch

    cleaned = [format_input(s, prefix) for s in sources]
    if mbart_mapping:
        from train_common import mbart_protect

        cleaned = [mbart_protect(text) for text in cleaned]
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
        "num_beams": num_beams,
    }
    gen_config = getattr(model, "generation_config", None)
    if gen_config is not None:
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(gen_config, attr):
                gen_kwargs[attr] = None
    if row_budgets or score_rows is not None:
        extras, recorder = runner_v2.generation_extras(row_budgets, 1, score_rows)
        gen_kwargs.update(extras)
    else:
        recorder = None
    gen_kwargs.update(generate_kwargs or {})

    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    if limit_flags is not None:
        from run_seq2seq_en import seq2seq_limit_flags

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
    parser.add_argument(
        "--out_dir", type=Path, default=None,
        help="Mặc định: results/predictions; --v2: results/v2/predictions.",
    )
    parser.add_argument(
        "--log_dir", type=Path, default=None, help="Mặc định: results/logs; --v2: results/v2/logs."
    )
    parser.add_argument("--noise", type=str, choices=("all", "light", "heavy"), default="all")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--max_input_length",
        type=int,
        default=None,
        help="Mặc định theo model card: bmd1905=512, nrl-ai small=256.",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=None,
        help="Mặc định: 256; --v2 dùng quy tắc theo dòng của họ mô hình.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, choices=("auto", "fp16", "bf16", "fp32"), default="auto")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--revision", default=None, help="Model/tokenizer commit revision.")
    parser.add_argument(
        "--run_name",
        default=None,
        help="Thay slug mô hình trong tên file đầu ra (bắt buộc với checkpoint cục bộ).",
    )
    parser.add_argument(
        "--prefix", default="", help="Tiền tố ghép trước dòng nguồn (mặc định: không có)."
    )
    parser.add_argument("--num_beams", type=int, default=1, help="Số beam (mặc định: 1, greedy).")
    parser.add_argument(
        "--skip_empty_sources",
        action="store_true",
        help="Không đưa dòng nguồn rỗng vào mô hình; prediction để rỗng.",
    )
    from run_seq2seq_en import add_v2_arguments

    add_v2_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import provenance
    from run_seq2seq_en import read_model_config

    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("--batch_size phải >= 1")
    if args.num_beams < 1:
        raise ValueError("--num_beams phải >= 1")
    provenance.validate_run_name(args.run_name)
    runner_v2.check_v2_options(args)
    if args.v2 and args.max_new_tokens is not None:
        raise ValueError("--v2 dùng quy tắc độ dài theo họ mô hình; bỏ --max_new_tokens.")
    if not args.v2 and args.max_new_tokens is None:
        args.max_new_tokens = 256

    set_seed(args.seed)
    model_id = resolve_model_id(args.model)
    identity = provenance.model_identity(model_id)
    training_manifest = provenance.read_training_manifest(model_id)
    mbart_mapping = runner_v2.uses_mbart_mapping(training_manifest)
    family = None
    if args.v2:
        family = args.family
        if family == "auto":
            config = read_model_config(model_id, args.revision)
            if config is None and not args.dry_run:
                raise ValueError(f"Không đọc được config của {model_id}; truyền --family.")
            family = runner_v2.detect_family(config) if config is not None else None
        args.max_input_length = runner_v2.family_max_source(
            family or "", args.max_input_length, default_max_input_length(model_id)
        )
    if args.max_input_length is None:
        args.max_input_length = default_max_input_length(model_id)
    records = read_jsonl(args.data)
    tag = runner_v2.dataset_tag(args.data)
    if args.v2:
        grouped = runner_v2.group_by_lang(records, "vi", tag)
    else:
        grouped = group_records(records, noise_filter=args.noise)
    if not grouped:
        raise ValueError(f"Không có dòng nào phù hợp trong {args.data} (noise={args.noise}).")

    protected = args.v2 or provenance.is_local_checkpoint(model_id)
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
            [args.data], args.official_test, "run_seq2seq_vi",
            {"model_id": model_id, "run_name": args.run_name,
             "argv": list(sys.argv[1:] if argv is None else argv), **identity},
        )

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
            model_id, dtype_arg=args.dtype, revision=args.revision,
            **({"family": family} if args.v2 else {}),
        )
        print(f"[R2] Loaded {model_id} ({dtype}, {gpu_name}) in {time.time() - t_load:.1f}s")

    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:
        tqdm = None

    newline = "\n" if args.v2 else None
    v2_config: dict[str, Any] = {}
    if args.v2:
        v2_config = {
            "v2": True, "family": family, "dataset_tag": tag,
            "official_test": args.official_test,
            "protocol_sha256": protocol["protocol_sha256"] if protocol else None,
        }
    if args.save_scores:
        v2_config["save_scores"] = True
    if mbart_mapping:
        v2_config["mbart_mapping"] = True
    written: list[Path] = []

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
            stem = build_output_stem(model_id, lang=lang, noise=noise, run_name=args.run_name)
            out_path = args.out_dir / f"{stem}.jsonl"
        meta_path = args.log_dir / f"{stem}.meta.json"
        scores_path = args.log_dir / f"{stem}.scores.jsonl"

        existing = {} if args.no_resume else load_existing_predictions(out_path)
        previous_meta = provenance.read_meta(meta_path) if existing else {}
        run_info = provenance.run_provenance(args.data, Path(__file__), {
            "model_id": model_id, "revision": args.revision, "dtype": args.dtype,
            "resolved_model_revision": provenance.model_revision(model),
            "effective_dtype": str(dtype), "gpu": gpu_name,
            "torch_version": torch_version, "transformers_version": transformers_version,
            "batch_size": args.batch_size, "seed": args.seed, "num_beams": args.num_beams,
            "max_new_tokens": args.max_new_tokens, "max_input_length": args.max_input_length,
            "dry_run": args.dry_run, "lang": lang, "noise": None if args.v2 else noise,
            "limit": args.limit, "prefix": args.prefix, "run_name": args.run_name,
            "skip_empty_sources": args.skip_empty_sources, **identity, **v2_config,
        })
        provenance.validate_resume(existing, group, previous_meta, run_info)
        meta_path.write_text(
            json.dumps({**previous_meta, **run_info}, ensure_ascii=False, indent=2) + "\n",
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

        if args.no_resume and out_path.exists():
            out_path.unlink()

        t_start = time.time()
        empty_count = 0
        processed_now = 0
        limit_hits = int(previous_meta.get("max_new_tokens_hit_count", 0))

        batches = [
            pending[i : i + args.batch_size]
            for i in range(0, len(pending), args.batch_size)
        ]
        iterator = tqdm(batches, desc=stem, unit="batch") if tqdm is not None else batches
        scores_file = (
            scores_path.open("a", encoding="utf-8", newline=newline) if args.save_scores else None
        )

        with out_path.open("a", encoding="utf-8", newline=newline) as fout:
            for batch in iterator:
                sources = [str(rec["source"]) for rec in batch]
                active = [
                    i for i, s in enumerate(sources)
                    if not args.skip_empty_sources or s.strip()
                ]
                active_sources = [sources[i] for i in active]
                preds = [""] * len(sources)
                extra: dict[str, Any] = {}
                if args.v2 and tokenizer is not None and active_sources:
                    extra["row_budgets"] = runner_v2.row_budgets(
                        family, tokenizer, [s.strip() for s in active_sources]
                    )
                    extra["generate_kwargs"] = generate_kwargs
                generated_scores: list[dict[str, Any]] = []
                if args.save_scores:
                    extra["score_rows"] = generated_scores
                if mbart_mapping:
                    extra["mbart_mapping"] = True
                if not active_sources:
                    generated = []
                elif args.dry_run:
                    generated = [postprocess_output(s) for s in active_sources]
                else:
                    limit_flags: list[bool] = []
                    generated = generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        sources=active_sources,
                        device=device,
                        max_input_length=args.max_input_length,
                        max_new_tokens=args.max_new_tokens,
                        prefix=prefix,
                        num_beams=args.num_beams,
                        limit_flags=limit_flags,
                        **extra,
                    )
                    limit_hits += sum(limit_flags)
                row_scores: dict[int, dict[str, Any]] = {}
                for position, (i, pred) in enumerate(zip(active, generated)):
                    preds[i] = pred
                    if generated_scores:
                        row_scores[i] = generated_scores[position]

                for index, (rec, pred) in enumerate(zip(batch, preds)):
                    if not pred:
                        empty_count += 1
                    out_rec = {
                        "id": rec["id"],
                        "source": rec["source"],
                        "prediction": pred,
                    }
                    fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                    if scores_file is not None:
                        reason = "dry_run" if index in active else "empty_source"
                        score = row_scores.get(index) or runner_v2.empty_score_row(reason)
                        scores_file.write(
                            json.dumps({"id": rec["id"], **score}, ensure_ascii=False) + "\n"
                        )
                    processed_now += 1
                fout.flush()
                if scores_file is not None:
                    scores_file.flush()
        if scores_file is not None:
            scores_file.close()

        elapsed = time.time() - t_start + float(previous_meta.get("elapsed_sec", 0.0))

        diag: dict[str, Any] = {}
        if tokenizer is not None:
            diag = tokenizer_diagnostics(
                tokenizer, [str(rec["source"]) for rec in group], args.max_input_length, prefix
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
            "training_manifest": training_manifest,
            "prefix": args.prefix,
            "dtype": str(dtype),
            "gpu": gpu_name,
            **provenance.model_kernel_backend(model),
            "torch_version": torch_version,
            "transformers_version": transformers_version,
            "data_path": str(args.data),
            "lang": lang,
            "noise": None if args.v2 else noise,
            "split": tag if args.v2 else str(group[0].get("split", "")),
            "seed": args.seed,
            "decoding": "greedy" if args.num_beams == 1 else "beam",
            "num_beams": args.num_beams,
            "max_new_tokens": args.max_new_tokens,
            "max_input_length": args.max_input_length,
            "batch_size": args.batch_size,
            "dry_run": args.dry_run,
            "total_lines": len(group),
            "processed_this_run": processed_now,
            "resumed_lines": len(group) - processed_now,
            "empty_prediction_count": sum(not row["prediction"] for row in ordered_rows),
            "empty_source_count": sum(1 for rec in group if not str(rec["source"]).strip()),
            "skip_empty_sources": args.skip_empty_sources,
            "max_new_tokens_hit_count": limit_hits,
            "unchanged_count": sum(
                1 for row in ordered_rows
                if postprocess_output(str(row["source"])) == row["prediction"]
            ),
            **diag,
            "elapsed_sec": round(elapsed, 2),
            "sec_per_line": round(elapsed / len(group), 4) if group else 0.0,
            "output_path": str(out_path),
        }
        if args.v2:
            meta.update({
                "output_path": runner_v2.display_path(out_path),
                "family": family,
                "prefix_resolved": prefix,
                "postprocess": runner_v2.POSTPROCESS,
                "protocol": protocol,
                "cell_files": [runner_v2.display_path(path) for path in cell_files],
            })
        if args.save_scores:
            meta["scores_path"] = (
                runner_v2.display_path(scores_path) if args.v2 else str(scores_path)
            )
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            newline=newline,
        )
        print(f"[R2] Xong {out_path} ({len(ordered_rows)} dòng, empty={empty_count})")

    runner_v2.log_test_outputs(protocol, "run_seq2seq_vi", written)


if __name__ == "__main__":
    main()
