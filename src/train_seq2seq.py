#!/usr/bin/env python3
"""Fine-tune mô hình seq2seq cho hậu xử lý OCR, hỗ trợ các nhánh ablation DSC."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import runner_v2
import train_common as tc

SEQ2SEQ_FAMILIES = ("byt5", "t5", "mbart", "bart")
LARGER_BYT5_RE = re.compile(r"byt5[-_](?:base|large)", re.IGNORECASE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune seq2seq cho hậu xử lý OCR (v2).")
    parser.add_argument("--model", required=True, help="Id trên Hub hoặc thư mục checkpoint.")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--family", choices=("auto", *SEQ2SEQ_FAMILIES), default="auto")
    parser.add_argument(
        "--train", nargs="+", required=True,
        help="File JSONL huấn luyện; hậu tố @gec/@dia/@ocr đặt chế độ cho dòng không có trường mode.",
    )
    parser.add_argument("--val", type=Path, nargs="+", required=True,
                        help="Toàn bộ bản ghi val (chọn checkpoint); với --mode dia nguồn là đích bỏ dấu.")
    parser.add_argument("--val_context", type=Path, default=None,
                        help="File phụ ngữ cảnh của val ({id, prev, next}) cho --context.")
    parser.add_argument("--val_train", nargs="+", default=None,
                        help="Bản ghi val-train: loss theo dõi ở mỗi lần đánh giá, không dùng để chọn.")
    parser.add_argument("--limit_val_train", type=int, default=2000)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--scratch_dir", type=Path, default=None,
                        help="Thư mục tạm cho checkpoint tốt nhất và trạng thái (mặc định: <output_dir>.work).")
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ trạng thái đã lưu nếu có.")
    parser.add_argument("--keep_scratch", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--optimizer", choices=("auto", "adamw", "adafactor"), default="auto",
                        help="auto: Adafactor cho nhánh A trên ByT5-small, AdamW cho phần còn lại.")
    parser.add_argument("--weight_decay", type=float, default=None,
                        help="Mặc định 0,01 với AdamW, 0 với Adafactor.")
    parser.add_argument("--budget_examples", type=int, default=None,
                        help="Mặc định 160000 (nhánh A trên ByT5-small: 120000) khi không dùng --epochs.")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--max_examples", type=int, default=None, help="Trần số ví dụ khi dùng --epochs.")
    parser.add_argument("--batch_size", type=int, default=16, help="Micro-batch.")
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--eval_every", type=int, default=tc.EVAL_EVERY)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--state_every", type=int, default=0,
                        help="Lưu trạng thái đầy đủ mỗi N bước để tiếp tục được (RTX 2060: 500).")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--arm", choices=("none", "A0", "A1", "A1-pm", "A2", "A1-mlp"), default="none")
    parser.add_argument("--mode", choices=tc.MODES, default=tc.OCR,
                        help="Chế độ của dòng không có trường mode.")
    parser.add_argument("--context", action="store_true", help="Thêm dòng trên/dưới (ablation RQ4b).")
    parser.add_argument("--no_prefix", action="store_true", help="Không ghép thẻ chế độ.")
    parser.add_argument("--langs", nargs="+", choices=tc.LANGS, default=list(tc.LANGS))
    parser.add_argument("--splits", nargs="+", default=None,
                        help="Chỉ lấy các dòng huấn luyện có trường split thuộc danh sách này.")
    parser.add_argument("--max_source", type=int, default=None)
    parser.add_argument("--max_target", type=int, default=None)
    parser.add_argument("--limit_train", type=int, default=None)
    parser.add_argument("--train_fraction", type=float, default=None,
                        help="Chỉ giữ phần này của dữ liệu huấn luyện, chọn cố định theo id (nhánh A 10%%).")
    parser.add_argument("--mode_share", default=None, metavar="MODE=SHARE",
                        help="Tỷ lệ cố định của một chế độ trong ngân sách, vd gec=0.3 cho GR-S2S; "
                        "cần --budget_examples.")
    parser.add_argument("--limit_val", type=int, default=None)
    parser.add_argument("--early_stopping_patience", type=int, default=0,
                        help="Dừng khi CER val không giảm sau N lần đánh giá (0: tắt).")
    parser.add_argument("--system", default=None, help="Nhãn hệ thống ghi vào manifest (vd S2S-B).")
    parser.add_argument("--device", default=None)
    parser.add_argument("--stop_after_steps", type=int, default=None,
                        help="Dừng sau N bước mà không xuất checkpoint (kiểm tra tiếp tục).")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.grad_accum < 1:
        parser.error("--batch_size và --grad_accum phải ≥ 1")
    if args.context and args.no_prefix:
        parser.error("--context cần thẻ chế độ")
    if args.train_fraction is not None and not 0 < args.train_fraction <= 1:
        parser.error("--train_fraction phải thuộc (0; 1]")
    if args.mode_share is not None:
        mode, _, value = args.mode_share.partition("=")
        try:
            share = float(value)
        except ValueError:
            share = 0.0
        if mode not in tc.MODES or not 0 < share < 1:
            parser.error("--mode_share có dạng MODE=SHARE với MODE thuộc "
                         f"{tc.MODES} và SHARE thuộc (0; 1)")
        if args.budget_examples is None:
            parser.error("--mode_share cần --budget_examples")
        args.mode_share = {mode: share}
    return args


def resolve_family(model_id: str, revision: str | None, requested: str) -> tuple[str, Any]:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, revision=revision)
    family = runner_v2.detect_family(config) if requested == "auto" else requested
    if family not in SEQ2SEQ_FAMILIES:
        raise ValueError(f"{model_id}: họ {family} không phải seq2seq")
    return family, config


def uses_arm_recipe(model_id: str, arm: str) -> bool:
    """Chọn công thức Adafactor cho nhánh A trên ByT5-small và công thức S2S-B cho ByT5-base + DSC."""
    return arm != "none" and not LARGER_BYT5_RE.search(model_id)


def lr_grid_key(family: str, model_id: str, arm: str) -> str:
    name = model_id.lower()
    if family == "byt5":
        if uses_arm_recipe(model_id, arm):
            return "byt5-small-dsc"
        for size in ("small", "large", "base"):
            if size in name:
                return f"byt5-{size}"
        return "byt5-base"
    return {"mbart": "mbart", "bart": "vn-spell"}.get(family, family)


def length_limits(family: str, context: bool, max_source: int | None,
                  max_target: int | None) -> tuple[int, int]:
    source, target = tc.LENGTH_LIMITS[family]
    if context:
        source = tc.CONTEXT_SOURCE_LIMIT.get(family, 2 * source)
    return max_source or source, max_target or target


def _mbart_lang(tokenizer: Any, lang: str) -> None:
    code = runner_v2.MBART_CODES[lang]
    tokenizer.src_lang = code
    tokenizer.tgt_lang = code


def encode_examples(
    examples: list[tc.Example], tokenizer: Any, family: str, *, context: bool, prefix: bool,
    max_source: int, max_target: int,
) -> tuple[list[tc.Example], list[list[int]], list[list[int]], dict[str, int]]:
    """Tách từ một lần; bỏ ví dụ vượt giới hạn (tính cả token đặc biệt) và đếm theo lý do."""
    kept, sources, targets = [], [], []
    dropped: Counter[str] = Counter()
    formatted = [tc.format_seq2seq(ex, context=context, prefix=prefix) for ex in examples]
    if family == "mbart":
        encoded = []
        for ex, item in zip(examples, formatted):
            _mbart_lang(tokenizer, ex.lang)
            enc = tokenizer(tc.mbart_protect(item.source), text_target=tc.mbart_protect(item.target))
            encoded.append((enc["input_ids"], enc["labels"]))
    else:
        encoded = []
        chunk = 2048
        for start in range(0, len(formatted), chunk):
            part = formatted[start : start + chunk]
            src = tokenizer([item.source for item in part])["input_ids"]
            tgt = tokenizer(text_target=[item.target for item in part])["input_ids"]
            encoded.extend(zip(src, tgt))
    for ex, (src_ids, tgt_ids) in zip(examples, encoded):
        if not ex.target.strip():
            dropped["empty_target"] += 1
        elif len(src_ids) > max_source:
            dropped["source_too_long"] += 1
        elif len(tgt_ids) > max_target:
            dropped["target_too_long"] += 1
        else:
            kept.append(ex)
            sources.append(list(src_ids))
            targets.append(list(tgt_ids))
    return kept, sources, targets, dict(dropped)


def make_collate(sources: list[list[int]], targets: list[list[int]], pad_id: int):
    import torch

    def collate(indices: list[int]) -> dict[str, Any]:
        width = max(len(sources[i]) for i in indices)
        label_width = max(len(targets[i]) for i in indices)
        input_ids = torch.full((len(indices), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(indices), width), dtype=torch.long)
        labels = torch.full((len(indices), label_width), -100, dtype=torch.long)
        for row, index in enumerate(indices):
            src, tgt = sources[index], targets[index]
            input_ids[row, : len(src)] = torch.tensor(src)
            mask[row, : len(src)] = 1
            labels[row, : len(tgt)] = torch.tensor(tgt)
        return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    return collate


def count_targets(batch: dict[str, Any]) -> int:
    return int((batch["labels"] != -100).sum())


def make_loss(device: Any):
    import torch.nn.functional as F

    def loss_fn(model: Any, batch: dict[str, Any]) -> Any:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        # Không truyền labels để tránh tính thêm loss trên toàn bộ logits mà vòng lặp không dùng.
        decoder_input_ids = model.prepare_decoder_input_ids_from_labels(labels=labels)
        logits = model(**batch, decoder_input_ids=decoder_input_ids).logits
        return F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
            ignore_index=-100, reduction="sum",
        )

    return loss_fn


def predict(
    model: Any, tokenizer: Any, family: str, examples: list[tc.Example], *, context: bool,
    prefix: bool, max_source: int, batch_size: int, device: Any,
) -> list[str]:
    """Giải mã tham lam như runner v2: ngân sách max_new_tokens theo dòng nguồn, mBART ép mã ngôn ngữ
    ở token đầu; đầu ra chỉ làm sạch định dạng (NFC, khoảng trắng)."""
    import torch
    from run_seq2seq_vi import postprocess_output

    formatted = [tc.format_seq2seq(ex, context=context, prefix=prefix) for ex in examples]
    lengths = [len(item.source.encode("utf-8")) for item in formatted]
    order = sorted(range(len(examples)), key=lambda i: (examples[i].lang, -lengths[i]))
    predictions = [""] * len(examples)
    position = 0
    while position < len(order):
        lang = examples[order[position]].lang
        batch = []
        while (position < len(order) and len(batch) < batch_size
               and examples[order[position]].lang == lang):
            batch.append(order[position])
            position += 1
        texts = [formatted[i].source for i in batch]
        generate_kwargs: dict[str, Any] = {}
        if family == "mbart":
            texts = [tc.mbart_protect(text) for text in texts]
            generate_kwargs = runner_v2.mbart_generation_kwargs(tokenizer, lang)
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                           max_length=max_source).to(device)
        budgets = runner_v2.row_budgets(family, tokenizer, [examples[i].source.strip() for i in batch])
        extras, _ = runner_v2.generation_extras(budgets, 1, None)
        with torch.inference_mode():
            outputs = model.generate(**inputs, **extras, **generate_kwargs, do_sample=False,
                                     num_beams=1)
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for index, text in zip(batch, decoded):
            if family == "mbart":
                text = tc.mbart_restore(text)
            text = postprocess_output(text)
            if formatted[index].placeholders:
                text = tc.restore_placeholders(text, formatted[index].placeholders)
            predictions[index] = text
    return predictions


def save_weights(model: Any, tokenizer: Any, directory: Path, dtype: Any) -> None:
    """Chỉ trọng số: phần gốc theo tên của mô hình chưa gắn DSC (nạp được bằng from_pretrained),
    phần DSC ở dsc.safetensors kèm dsc_config.json."""
    import dsc

    base, own = tc.split_dsc_state(model)
    model.save_pretrained(directory, state_dict=tc.cast_state(base, dtype))
    tokenizer.save_pretrained(directory)
    if dsc.attachment(model) is not None:
        tc.save_dsc(model, directory, own)


def dsc_diagnostics(model: Any, run: Any) -> tuple[Any, dict[str, Any]]:
    import dsc

    with dsc.recording_statistics(model) as stats:
        value = run()
    return value, {"statistics": stats, "weight_growth": dsc.weight_growth(model)}


def load_model(model_id: str, revision: str | None, device: Any):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from provenance import portable_kernel_options

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32, **portable_kernel_options()
    )
    return model.to(device), tokenizer


def main(argv: list[str] | None = None) -> Path | None:
    tc.prepare_determinism()
    args = parse_args(argv)
    output_dir = tc.check_output_dir(args.output_dir)
    scratch = tc.check_output_dir(
        args.scratch_dir or output_dir.with_name(output_dir.name + ".work")
    )
    import torch

    import dsc

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    precision = tc.resolve_device_precision(args.precision, device)
    family, config = resolve_family(args.model, args.revision, args.family)
    if args.arm != "none" and family != "byt5":
        raise ValueError("Nhánh A của DSC chỉ dành cho ByT5")
    arm_recipe = uses_arm_recipe(args.model, args.arm)
    optimizer_name = args.optimizer
    if optimizer_name == "auto":
        optimizer_name = "adafactor" if arm_recipe else "adamw"
    weight_decay = args.weight_decay
    if weight_decay is None:
        weight_decay = tc.ADAMW_WEIGHT_DECAY if optimizer_name == "adamw" else 0.0
    budget = args.budget_examples
    if budget is None and args.epochs is None:
        budget = tc.DSC_BUDGET if arm_recipe else tc.DEFAULT_BUDGET
    max_source, max_target = length_limits(family, args.context, args.max_source, args.max_target)

    tc.set_seed(args.seed)
    model, tokenizer = load_model(args.model, args.revision, device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.arm != "none":
        dsc.attach_byt5(model, args.arm, seed=args.seed)
    prefix = not args.no_prefix

    context_map = tc.load_context(args.val_context)
    skipped: Counter[str] = Counter()
    train_raw = tc.load_examples(args.train, default_mode=args.mode, langs=args.langs,
                                 splits=args.splits, limit=args.limit_train, skipped=skipped)
    examples_before_fraction = len(train_raw)
    if args.train_fraction is not None:
        train_raw = tc.fraction_subset(train_raw, args.train_fraction)
    if args.mode_share:
        train_raw = tc.mode_quota(train_raw, args.mode_share, budget)
    val_mode = tc.val_mode_for(args.mode)
    val = tc.load_examples(args.val, default_mode=val_mode,
                           langs=tc.mode_langs(val_mode, args.langs), context=context_map,
                           limit=args.limit_val, role="val")
    if not val:
        raise ValueError(f"{args.val}: không có bản ghi val")
    train, sources, targets, dropped = encode_examples(
        train_raw, tokenizer, family, context=args.context, prefix=prefix,
        max_source=max_source, max_target=max_target,
    )
    curve = None
    if args.val_train:
        curve_raw = tc.load_examples(args.val_train, default_mode=args.mode, langs=args.langs,
                                     limit=args.limit_val_train, role="curve")
        curve = encode_examples(curve_raw, tokenizer, family, context=args.context, prefix=prefix,
                                max_source=max_source, max_target=max_target)
    effective = args.batch_size * args.grad_accum
    steps, planned_examples = tc.total_steps(
        len(train), effective, budget_examples=budget, epochs=args.epochs,
        max_examples=args.max_examples,
    )
    stream = tc.BatchStream([len(s) + len(t) for s, t in zip(sources, targets)],
                            args.batch_size, args.seed)
    no_decay = [p for name, p in model.named_parameters() if name.endswith(".conv.S")]
    optimizer = tc.make_optimizer(model.named_parameters(), optimizer_name, args.lr, weight_decay,
                                  no_decay)
    scheduler = tc.make_scheduler(optimizer, steps)
    save_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = make_collate(sources, targets, pad_id)
    loss_fn = make_loss(device)
    padding = tc.check_padding(model, collate, loss_fn, stream.lengths, precision, device)
    curve_eval = None
    if curve is not None and curve[0]:
        curve_collate = make_collate(curve[1], curve[2], pad_id)
        curve_batches = tc.loss_batches([len(s) + len(t) for s, t in zip(curve[1], curve[2])],
                                        args.batch_size)

        def curve_eval(current: Any) -> dict[str, Any]:
            return tc.mean_loss(current, curve_collate, loss_fn, count_targets, curve_batches)

    def evaluate(current: Any) -> dict[str, Any]:
        def run() -> list[str]:
            return predict(current, tokenizer, family, val, context=args.context, prefix=prefix,
                           max_source=max_source, batch_size=args.eval_batch_size, device=device)

        current.config.use_cache = True
        try:
            if args.arm not in ("none", "A0"):
                predictions, diagnostics = dsc_diagnostics(current, run)
            else:
                predictions, diagnostics = run(), None
        finally:
            current.config.use_cache = False
        summary = tc.cer_summary(val, predictions)
        if diagnostics is not None:
            summary["dsc"] = diagnostics
        if curve_eval is not None:
            summary.update(curve_eval(current))
        return summary

    train_sha = tc.examples_fingerprint(train)
    key = tc.run_key(
        model=args.model, revision=args.revision, seed=args.seed, lr=args.lr, steps=steps,
        batch=args.batch_size, grad_accum=args.grad_accum, precision=precision, train=train_sha,
        arm=args.arm, optimizer=optimizer_name, weight_decay=weight_decay, context=args.context,
        prefix=prefix,
        **({"train_fraction": args.train_fraction} if args.train_fraction is not None else {}),
        **({"mode_share": args.mode_share} if args.mode_share else {}),
    )
    work = tc.WorkDirs(scratch)
    result = tc.train_loop(
        model=model, optimizer=optimizer, scheduler=scheduler, stream=stream,
        collate=collate, loss_fn=loss_fn,
        count_targets=count_targets, evaluate=evaluate,
        save_weights=lambda current, directory: save_weights(current, tokenizer, directory, save_dtype),
        config=tc.LoopConfig(
            steps=steps, grad_accum=args.grad_accum, eval_every=args.eval_every,
            state_every=args.state_every, log_every=args.log_every,
            early_stopping_patience=args.early_stopping_patience, stop_after=args.stop_after_steps,
            run_key=key,
        ),
        work=work, precision=precision, device=device, resume=args.resume,
    )
    if not result.completed:
        print(json.dumps({"event": "stopped", "step": result.step}))
        return None

    grid_key = lr_grid_key(family, args.model, args.arm)
    grid = tc.plan_lr_grid(grid_key)
    manifest = tc.build_manifest(
        kind="seq2seq",
        args=tc.jsonable_args(args),
        base_model={
            "model_id": args.model, "revision": args.revision,
            "resolved_revision": getattr(config, "_commit_hash", None),
            "model_type": getattr(config, "model_type", None), "family": family,
            "model_class": type(model).__name__,
        },
        train={
            "files": tc.data_files(args.train), "examples": len(train),
            "examples_before_filter": len(train_raw), "dropped": dropped,
            "fraction": args.train_fraction, "examples_before_fraction": examples_before_fraction,
            "mode_share": args.mode_share,
            "skipped": dict(skipped),
            "examples_sha256": train_sha, "composition": tc.composition(train),
            "langs": args.langs, "splits": args.splits, "default_mode": args.mode,
        },
        val={
            "files": tc.data_files(args.val), "records": len(val), "mode": val_mode,
            "examples_sha256": tc.examples_fingerprint(val),
            "context_file": tc.data_files([args.val_context]) if args.val_context else None,
            "val_train": tc.curve_info(args.val_train, curve[0] if curve else None),
        },
        recipe={
            "optimizer": optimizer_name, "lr": args.lr, "lr_grid_key": grid_key, "lr_grid": grid,
            "lr_in_plan_grid": any(abs(args.lr - value) < 1e-12 for value in grid),
            "weight_decay": weight_decay,
            "adafactor": ({"scale_parameter": False, "relative_step": False, "warmup_init": False}
                          if optimizer_name == "adafactor" else None),
            "schedule": {"warmup_fraction": tc.WARMUP_FRACTION,
                         "final_lr_fraction": tc.FINAL_LR_FRACTION, "decay": "linear"},
            "max_grad_norm": tc.MAX_GRAD_NORM, "budget_examples": budget, "epochs": args.epochs,
            "max_examples": args.max_examples, "planned_examples": planned_examples,
            "steps": steps, "micro_batch": args.batch_size, "grad_accum": args.grad_accum,
            "effective_batch": effective, "precision": precision,
            "master_weights": "fp32", "optimizer_state_dtype": tc.optimizer_state_dtypes(optimizer),
            "checkpoint_dtype": str(save_dtype).replace("torch.", ""),
            "gradient_checkpointing": args.gradient_checkpointing, "seed": args.seed,
            "arm": args.arm, "eval_every": args.eval_every, "state_every": args.state_every,
            "early_stopping_patience": args.early_stopping_patience, "group_by_length": True,
            "packing": False, "label_smoothing": 0.0, "context": args.context,
            "context_bytes": tc.CONTEXT_BYTES if args.context else None,
            "max_source_tokens": max_source, "max_target_tokens": max_target,
            "loss": "token-level cross-entropy summed over the optimizer step / label tokens",
        },
        result=result,
        model=model,
        extra={
            "system": args.system,
            "padding_check": padding,
            "dsc": dsc.describe(model),
            "runner": {
                "family": family,
                "prefix": tc.runner_prefix(args.mode) if prefix else "",
                "placeholders": "gec mode only",
                "context": args.context,
            },
        },
    )
    tc.finalize_output(work.best, output_dir, manifest)
    if not args.keep_scratch:
        shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps({"event": "done", "output_dir": output_dir.as_posix(),
                      "best_step": result.best_step, "best_val_cer": result.best_metric}))
    return output_dir


if __name__ == "__main__":
    main()
