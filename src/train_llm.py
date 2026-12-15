#!/usr/bin/env python3
"""Fine-tune Qwen3.5 cho hậu xử lý OCR bằng toàn phần hoặc LoRA, hỗ trợ các nhánh DSC."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import runner_v2
import train_common as tc

B_ARMS = {
    "B0": {"rank": 16, "train_conv": False, "dsc": False},
    "B1": {"rank": 16, "train_conv": True, "dsc": False},
    "B2": {"rank": 16, "train_conv": False, "dsc": True},
    "B3": {"rank": 28, "train_conv": True, "dsc": False},
}
LORA_RANK = 16
LORA_DROPOUT = 0.05


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3.5 cho hậu xử lý OCR (v2).")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--model_class", default="AutoModelForCausalLM")
    parser.add_argument("--train", nargs="+", required=True,
                        help="File JSONL; hậu tố @gec/@dia/@ocr đặt chế độ cho dòng không có trường mode.")
    parser.add_argument("--val", type=Path, nargs="+", required=True,
                        help="Toàn bộ bản ghi val (chọn checkpoint); với --mode dia nguồn là đích bỏ dấu.")
    parser.add_argument("--val_context", type=Path, default=None)
    parser.add_argument("--val_train", nargs="+", default=None,
                        help="Bản ghi val-train: loss theo dõi ở mỗi lần đánh giá, không dùng để chọn.")
    parser.add_argument("--limit_val_train", type=int, default=2000)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--scratch_dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep_scratch", action="store_true")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--method", choices=("full", "lora"), default=None,
                        help="Mặc định full; nhánh B luôn là LoRA.")
    parser.add_argument("--arm", choices=("none", *B_ARMS), default="none",
                        help="Nhánh B của DSC (kéo theo --method lora).")
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None, help="Mặc định 2r.")
    parser.add_argument("--lora_dropout", type=float, default=LORA_DROPOUT)
    parser.add_argument("--train_conv", action="store_true",
                        help="LoRA: huấn luyện cả kernel tích chập của Gated DeltaNet.")
    parser.add_argument("--weight_decay", type=float, default=None,
                        help="Mặc định 0,01 khi toàn phần, 0 với LoRA.")
    parser.add_argument("--budget_examples", type=int, default=None, help="Mặc định 160000.")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--eval_every", type=int, default=tc.EVAL_EVERY)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--state_every", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--mode", choices=tc.MODES, default=tc.OCR)
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--langs", nargs="+", choices=tc.LANGS, default=list(tc.LANGS))
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--max_tokens", type=int, default=tc.QWEN_MAX_TOKENS)
    parser.add_argument("--limit_train", type=int, default=None)
    parser.add_argument("--limit_val", type=int, default=None)
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--system", default=None, help="Nhãn hệ thống ghi vào manifest (vd LLM-0.8).")
    parser.add_argument("--device", default=None)
    parser.add_argument("--stop_after_steps", type=int, default=None)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.grad_accum < 1:
        parser.error("--batch_size và --grad_accum phải ≥ 1")
    if args.arm != "none":
        preset = B_ARMS[args.arm]
        if args.method == "full":
            parser.error("Nhánh B là LoRA; bỏ --method full")
        args.method = "lora"
        args.lora_r = args.lora_r or preset["rank"]
        args.train_conv = args.train_conv or preset["train_conv"]
    args.method = args.method or "full"
    if args.method == "lora":
        args.lora_r = args.lora_r or LORA_RANK
        args.lora_alpha = args.lora_alpha or 2 * args.lora_r
    elif args.lora_r or args.lora_alpha or args.train_conv:
        parser.error("--lora_r, --lora_alpha, --train_conv chỉ dùng với LoRA")
    return args


def load_model(args: argparse.Namespace, device: Any, precision: str):
    import torch
    import transformers
    from transformers import AutoTokenizer

    from provenance import portable_kernel_options

    cls = getattr(transformers, args.model_class)
    dtype = torch.bfloat16 if args.method == "lora" and precision == "bf16" else torch.float32
    model = cls.from_pretrained(args.model, revision=args.revision, dtype=dtype,
                                **portable_kernel_options())
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model.to(device), tokenizer


def linear_targets(model: Any) -> list[str]:
    """Tên lá của mọi nn.Linear trong các lớp decoder (GDN, attention, MLP); không có lm_head."""
    from torch import nn

    names = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and ".layers." in f".{name}":
            names.add(name.rsplit(".", 1)[-1])
    if not names:
        raise ValueError("Không tìm thấy lớp tuyến tính nào trong các lớp decoder")
    return sorted(names)


def base_of(model: Any) -> Any:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def apply_lora(model: Any, args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    import torch
    from peft import LoraConfig, get_peft_model

    import dsc

    targets = linear_targets(model)
    config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=targets, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    base = base_of(model)
    extra = list(dsc.dsc_parameters(base))
    if args.train_conv:
        if dsc.attachment(base) is not None:
            raise ValueError("--train_conv không dùng cùng B2 (S của DSC đã được huấn luyện)")
        for module in base.modules():
            if dsc._is_gated_deltanet(module):
                module.conv1d.float()
        extra.extend(dsc.gdn_conv_parameters(base))
    for param in extra:
        param.requires_grad_(True)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.float()
    return model, {
        "r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout,
        "target_modules": targets, "train_conv": args.train_conv,
    }


def encode_examples(
    examples: list[tc.Example], tokenizer: Any, *, context: bool, max_tokens: int,
) -> tuple[list[tc.Example], list[list[int]], list[int], dict[str, int], dict[str, str]]:
    """Tách token ví dụ và trả về độ dài prompt, số ví dụ bị bỏ cùng template theo chế độ và ngôn ngữ."""
    from run_llm import chat_training_example

    kept, sequences, prompt_lengths = [], [], []
    dropped: dict[str, int] = {}
    templates: dict[str, str] = {}
    for ex in examples:
        template, formatted = tc.format_llm(ex, context=context)
        templates[f"{ex.mode}_{ex.lang}"] = template
        if not ex.target.strip():
            dropped["empty_target"] = dropped.get("empty_target", 0) + 1
            continue
        prompt, completion = chat_training_example(
            tokenizer, template, formatted.source, formatted.target
        )
        prompt_ids = tokenizer(prompt)["input_ids"]
        answer_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
        if len(prompt_ids) + len(answer_ids) > max_tokens:
            dropped["too_long"] = dropped.get("too_long", 0) + 1
            continue
        kept.append(ex)
        sequences.append(list(prompt_ids) + list(answer_ids))
        prompt_lengths.append(len(prompt_ids))
    return kept, sequences, prompt_lengths, dropped, dict(sorted(templates.items()))


def make_collate(sequences: list[list[int]], prompt_lengths: list[int], pad_id: int):
    import torch

    def collate(indices: list[int]) -> dict[str, Any]:
        width = max(len(sequences[i]) for i in indices)
        input_ids = torch.full((len(indices), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(indices), width), dtype=torch.long)
        labels = torch.full((len(indices), width), -100, dtype=torch.long)
        for row, index in enumerate(indices):
            ids = torch.tensor(sequences[index])
            input_ids[row, : len(ids)] = ids
            mask[row, : len(ids)] = 1
            start = prompt_lengths[index]
            labels[row, start : len(ids)] = ids[start:]
        return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    return collate


def count_targets(batch: dict[str, Any]) -> int:
    return int((batch["labels"][:, 1:] != -100).sum())


def answer_loss(model: Any, batch: dict[str, Any]) -> Any:
    """Tổng cross-entropy trên token trả lời; LM head chỉ nhân với trạng thái ẩn ở vị trí có nhãn."""
    import torch.nn.functional as F

    base = base_of(model)
    backbone = getattr(base, "model", None) or base.get_decoder()
    hidden = backbone(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).last_hidden_state
    targets = batch["labels"][:, 1:]
    keep = targets != -100
    logits = base.get_output_embeddings()(hidden[:, :-1][keep])
    return F.cross_entropy(logits.float(), targets[keep], reduction="sum")


def make_loss(device: Any):
    def loss_fn(model: Any, batch: dict[str, Any]) -> Any:
        return answer_loss(model, {k: v.to(device) for k, v in batch.items()})

    return loss_fn


def predict(
    model: Any, tokenizer: Any, examples: list[tc.Example], *, context: bool, batch_size: int,
) -> list[str]:
    """Giải mã như run_llm --v2: tham lam, dừng ở xuống dòng, max_new_tokens = 2 × token nguồn + 16."""
    from run_llm import fill_prompt, generate_batch, postprocess_output

    items = [tc.format_llm(ex, context=context) for ex in examples]
    users = [fill_prompt(template, formatted.source) for template, formatted in items]
    lengths = [len(text) for text in users]
    order = tc.eval_order(lengths)
    predictions = [""] * len(examples)
    tokenizer.padding_side = "left"
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        budgets = runner_v2.row_budgets(
            "qwen", tokenizer, [examples[i].source.strip() for i in batch]
        )
        results = generate_batch(
            model, tokenizer, [users[i] for i in batch], False, max(budgets),
            stop_at_newline=True, row_budgets=budgets,
        )
        for index, (_, clean) in zip(batch, results):
            text, _ = postprocess_output(clean)
            placeholders = items[index][1].placeholders
            predictions[index] = tc.restore_placeholders(text, placeholders) if placeholders else text
    return predictions


def write_prompts(directory: Path, templates: dict[str, str]) -> dict[str, str]:
    """Mỗi chế độ và ngôn ngữ một file prompt_{mode}_{lang}.txt, đúng chuỗi dùng khi huấn luyện."""
    files = {}
    for key, template in templates.items():
        name = f"prompt_{key}.txt"
        (Path(directory) / name).write_text(template, encoding="utf-8", newline="\n")
        files[key] = name
    return files


def save_weights(
    model: Any, tokenizer: Any, directory: Path, dtype: Any, templates: dict[str, str],
    lora: bool,
) -> None:
    import dsc
    from safetensors.torch import save_file

    base = base_of(model)
    if lora:
        model.save_pretrained(directory)
        conv = {
            name: param.detach().float().contiguous().cpu()
            for name, param in base.named_parameters()
            if param.requires_grad and "lora_" not in name
            and not any(param is own for own in dsc.dsc_parameters(base))
        }
        if conv:
            save_file(conv, str(Path(directory) / tc.EXTRA_WEIGHTS))
    else:
        state, _ = tc.split_dsc_state(base)
        base.save_pretrained(directory, state_dict=tc.cast_state(state, dtype))
    if dsc.attachment(base) is not None:
        tc.save_dsc(base, directory)
    tokenizer.save_pretrained(directory)
    write_prompts(directory, templates)


def lr_grid_key(args: argparse.Namespace) -> str:
    return "qwen-lora" if args.method == "lora" else "qwen-full"


def main(argv: list[str] | None = None) -> Path | None:
    tc.prepare_determinism()
    args = parse_args(argv)
    output_dir = tc.check_output_dir(args.output_dir)
    scratch = tc.check_output_dir(
        args.scratch_dir or output_dir.with_name(output_dir.name + ".work")
    )
    import torch

    import dsc
    import provenance

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    precision = tc.resolve_device_precision(args.precision, device)
    if args.arm != "none" and device.type == "cuda" and precision != "bf16":
        raise ValueError("Nhánh B chỉ chạy bf16; không chạy Qwen có DSC trên T4 (mục 9.1)")
    lora = args.method == "lora"
    weight_decay = args.weight_decay
    if weight_decay is None:
        weight_decay = 0.0 if lora else tc.ADAMW_WEIGHT_DECAY
    budget = args.budget_examples
    if budget is None and args.epochs is None:
        budget = tc.DEFAULT_BUDGET

    tc.set_seed(args.seed)
    model, tokenizer = load_model(args, device, precision)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.arm != "none" and B_ARMS[args.arm]["dsc"]:
        dsc.attach_qwen_gdn(model, rank=dsc.DEFAULT_RANK, seed=args.seed)
    lora_info = None
    if lora:
        model, lora_info = apply_lora(model, args)

    context_map = tc.load_context(args.val_context)
    skipped: Counter[str] = Counter()
    train_raw = tc.load_examples(args.train, default_mode=args.mode, langs=args.langs,
                                 splits=args.splits, limit=args.limit_train, skipped=skipped)
    val_mode = tc.val_mode_for(args.mode)
    val = tc.load_examples(args.val, default_mode=val_mode,
                           langs=tc.mode_langs(val_mode, args.langs), context=context_map,
                           limit=args.limit_val, role="val")
    if not val:
        raise ValueError(f"{args.val}: không có bản ghi val")
    train, sequences, prompt_lengths, dropped, templates = encode_examples(
        train_raw, tokenizer, context=args.context, max_tokens=args.max_tokens
    )
    curve = None
    if args.val_train:
        curve_raw = tc.load_examples(args.val_train, default_mode=args.mode, langs=args.langs,
                                     limit=args.limit_val_train, role="curve")
        curve = encode_examples(curve_raw, tokenizer, context=args.context,
                                max_tokens=args.max_tokens)
    for ex in val:
        template, _ = tc.format_llm(ex, context=args.context)
        templates.setdefault(f"{ex.mode}_{ex.lang}", template)
    effective = args.batch_size * args.grad_accum
    steps, planned_examples = tc.total_steps(
        len(train), effective, budget_examples=budget, epochs=args.epochs,
        max_examples=args.max_examples,
    )
    stream = tc.BatchStream([len(s) for s in sequences], args.batch_size, args.seed)
    base = base_of(model)
    no_decay = [*dsc.dsc_parameters(base), *dsc.gdn_conv_parameters(base)]
    optimizer = tc.make_optimizer(model.named_parameters(), "adamw", args.lr, weight_decay,
                                  no_decay)
    scheduler = tc.make_scheduler(optimizer, steps)
    save_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    pad_id = tokenizer.pad_token_id
    collate = make_collate(sequences, prompt_lengths, pad_id)
    loss_fn = make_loss(device)
    padding = tc.check_padding(model, collate, loss_fn, stream.lengths, precision, device)
    curve_eval = None
    if curve is not None and curve[0]:
        curve_collate = make_collate(curve[1], curve[2], pad_id)
        curve_batches = tc.loss_batches([len(s) for s in curve[1]], args.batch_size)

        def curve_eval(current: Any) -> dict[str, Any]:
            return tc.mean_loss(current, curve_collate, loss_fn, count_targets, curve_batches)

    def evaluate(current: Any) -> dict[str, Any]:
        config = base_of(current).config
        config.use_cache = True
        try:
            predictions = predict(current, tokenizer, val, context=args.context,
                                  batch_size=args.eval_batch_size)
        finally:
            config.use_cache = False
        summary = tc.cer_summary(val, predictions)
        if curve_eval is not None:
            summary.update(curve_eval(current))
        return summary

    train_sha = tc.examples_fingerprint(train)
    key = tc.run_key(
        model=args.model, revision=args.revision, seed=args.seed, lr=args.lr, steps=steps,
        batch=args.batch_size, grad_accum=args.grad_accum, precision=precision, train=train_sha,
        arm=args.arm, method=args.method, lora=lora_info, weight_decay=weight_decay,
        context=args.context,
    )
    work = tc.WorkDirs(scratch)
    result = tc.train_loop(
        model=model, optimizer=optimizer, scheduler=scheduler, stream=stream,
        collate=collate, loss_fn=loss_fn,
        count_targets=count_targets, evaluate=evaluate,
        save_weights=lambda current, directory: save_weights(
            current, tokenizer, directory, save_dtype, templates, lora),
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

    grid_key = lr_grid_key(args)
    grid = tc.plan_lr_grid(grid_key)
    chat_template = getattr(tokenizer, "chat_template", None) or ""
    manifest = tc.build_manifest(
        kind="llm",
        args=tc.jsonable_args(args),
        base_model={
            "model_id": args.model, "revision": args.revision,
            "resolved_revision": provenance.model_revision(base),
            "model_type": getattr(base.config, "model_type", None), "family": "qwen",
            "model_class": type(base).__name__, "loaded_with": args.model_class,
        },
        train={
            "files": tc.data_files(args.train), "examples": len(train),
            "examples_before_filter": len(train_raw), "dropped": dropped,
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
            "method": args.method, "arm": args.arm, "lora": lora_info, "optimizer": "adamw",
            "lr": args.lr, "lr_grid_key": grid_key, "lr_grid": grid,
            "lr_in_plan_grid": any(abs(args.lr - value) < 1e-12 for value in grid),
            "weight_decay": weight_decay,
            "schedule": {"warmup_fraction": tc.WARMUP_FRACTION,
                         "final_lr_fraction": tc.FINAL_LR_FRACTION, "decay": "linear"},
            "max_grad_norm": tc.MAX_GRAD_NORM, "budget_examples": budget, "epochs": args.epochs,
            "max_examples": args.max_examples, "planned_examples": planned_examples,
            "steps": steps, "micro_batch": args.batch_size, "grad_accum": args.grad_accum,
            "effective_batch": effective, "precision": precision,
            "base_weights": "bf16" if lora and precision == "bf16" else "fp32",
            "trainable_weights": "fp32",
            "checkpoint_dtype": "fp32 adapter" if lora else str(save_dtype).replace("torch.", ""),
            "gradient_checkpointing": args.gradient_checkpointing, "seed": args.seed,
            "eval_every": args.eval_every, "state_every": args.state_every,
            "early_stopping_patience": args.early_stopping_patience, "group_by_length": True,
            "packing": False, "padding": "right", "max_tokens": args.max_tokens,
            "context": args.context, "context_bytes": tc.CONTEXT_BYTES if args.context else None,
            "enable_thinking": False,
            "loss": "answer tokens only; LM head on labelled positions; summed / label tokens",
        },
        result=result,
        model=base,
        extra={
            "system": args.system,
            "padding_check": padding,
            "dsc": dsc.describe(base),
            "prompts": {key: f"prompt_{key}.txt" for key in templates},
            "templates": templates,
            "chat_template_sha256": hashlib.sha256(chat_template.encode("utf-8")).hexdigest(),
            "runner": {
                "family": "qwen",
                "model": args.model if lora else None,
                "adapter": lora,
                "prompt_files": {key: f"prompt_{key}.txt" for key in templates},
                "placeholders": "gec mode only",
                "trained_extra": tc.EXTRA_WEIGHTS if lora and args.train_conv else None,
            },
            "model_kernel": provenance.model_kernel_backend(base),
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
