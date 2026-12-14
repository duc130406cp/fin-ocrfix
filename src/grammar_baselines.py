"""Baseline ngữ pháp zero-shot: dev trước, FinGram test và L1 chỉ với --official_test.

Dự đoán dev ở dev/predictions; dự đoán test chỉ nằm trong sealed/*.tar.gz sau khi
chạy xong. Mở gói ở G7 rồi chấm bằng evaluate_v2 và gec_eval.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import provenance
import run_llm
import run_seq2seq_en as en
import run_seq2seq_vi as vi
import runner_v2
from artifacts import deterministic_tar, read_sums
from v2paths import DATA_V2, RESULTS_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
REVISION_FILE = ROOT / "src/model_revisions.json"
PROMPTS = ROOT / "prompts"
DEFAULT_OUT = RESULTS_V2 / "grammar_baselines"


@dataclass(frozen=True)
class Baseline:
    name: str
    model: str
    langs: tuple[str, ...]
    run: str
    family: str


BASELINES = {
    "coedit-large": Baseline("coedit-large", "grammarly/coedit-large", ("en",),
                             "zs-coedit-large", "t5"),
    "bmd1905": Baseline("bmd1905", "bmd1905/vietnamese-correction-v2", ("vi",),
                         "zs-bmd1905", "bart"),
    "qwen3.5-2b": Baseline("qwen3.5-2b", "Qwen/Qwen3.5-2B", ("vi", "en"),
                            "zs-qwen3.5-2b-grammar", "qwen"),
}


def read_sources(path: Path, lang: str) -> list[dict[str, str]]:
    """Loại mọi nhãn ngay khi đọc; hàm sinh chỉ nhận source."""
    rows, ids = [], set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            rid, source = row.get("id"), row.get("source")
            if (not isinstance(rid, str) or not rid or rid in ids
                    or not isinstance(source, str) or row.get("lang", lang) != lang):
                raise ValueError(f"{path}:{number}: id, lang hoặc source không hợp lệ.")
            ids.add(rid)
            rows.append({"id": rid, "lang": lang, "source": source})
    if not rows:
        raise ValueError(f"{path}: tập rỗng.")
    return rows


def revisions_for(args: argparse.Namespace, specs: Sequence[Baseline]) -> dict[str, str]:
    pinned = json.loads(REVISION_FILE.read_text(encoding="utf-8"))
    revisions = {}
    for spec in specs:
        option = spec.name.replace(".", "_").replace("-", "_") + "_revision"
        override = getattr(args, option)
        revision = override or pinned.get(spec.model)
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError(f"{spec.model}: cần --{option} là commit SHA 40 ký tự.")
        revisions[spec.name] = revision.lower()
    return revisions


def effective_dtype(spec: Baseline, args: argparse.Namespace) -> str:
    # T5 cấm fp16 trong runner; fp32 vẫn vừa thẻ 6 GB với batch 1.
    return "fp32" if args.device == "cpu" or spec.family == "t5" else args.dtype


def load_baseline(spec: Baseline, args: argparse.Namespace, revision: str):
    dtype = effective_dtype(spec, args)
    kwargs = {"dtype_arg": dtype, "revision": revision, "family": spec.family,
              "device": args.device}
    if spec.family == "t5":
        model, tokenizer, _, _ = en.load_seq2seq_model_and_tokenizer(spec.model, **kwargs)
    elif spec.family == "bart":
        model, tokenizer, _, _ = vi.load_model_and_tokenizer(spec.model, **kwargs)
    else:
        model, tokenizer, _, _, _ = run_llm.load_model_and_tokenizer(
            spec.model, model_class="Qwen3_5ForCausalLM", single_device=True, **kwargs)
    return model, tokenizer


def release_model() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_sources(spec: Baseline, model, tokenizer, sources: list[str],
                     template: str | None, scores: list[dict[str, Any]]) -> list[str]:
    budgets = runner_v2.row_budgets(spec.family, tokenizer, sources)
    if spec.family == "t5":
        raw = en.generate_seq2seq_batch(
            model, tokenizer, sources, prefix=en.DEFAULT_COEDIT_PREFIX,
            max_new_tokens=max(budgets), max_source_length=512,
            num_beams=1, row_budgets=budgets, score_rows=scores)
        return [en.postprocess_seq2seq_output(text, en.DEFAULT_COEDIT_PREFIX)[0] for text in raw]
    if spec.family == "bart":
        return vi.generate_batch(model, tokenizer, sources, device=model.device,
                                 max_input_length=512, max_new_tokens=max(budgets),
                                 num_beams=1, row_budgets=budgets, score_rows=scores)
    prompts = [run_llm.fill_prompt(template, source) for source in sources]
    raw = run_llm.generate_batch(model, tokenizer, prompts, is_multimodal=False,
                                 max_new_tokens=max(budgets), num_beams=1,
                                 stop_at_newline=True, row_budgets=budgets, score_rows=scores)
    return [run_llm.postprocess_output(clean)[0] for _, clean in raw]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def infer_split(spec: Baseline, split: str, args: argparse.Namespace, revision: str,
                model, tokenizer, destination: Path) -> list[Path]:
    sealed = split != "fingram-dev"
    if sealed and not args.official_test:
        raise PermissionError(f"{split}: cần --official_test trước khi đọc dữ liệu.")
    paths = [args.data_dir / f"{split.replace('-', '_')}_{lang}.jsonl" for lang in spec.langs]
    templates = {lang: (PROMPTS / f"{lang}_grammar.txt").read_text(encoding="utf-8")
                 for lang in spec.langs} if spec.family == "qwen" else {}
    config = {
        "baseline": spec.name, "model_id": spec.model, "revision": revision,
        "dtype_requested": args.dtype, "effective_dtype": effective_dtype(spec, args),
        "device": args.device, "batch_size": args.batch_size, "seed": args.seed,
        "family": spec.family, "mode": "gec", "split": split,
        "decoding": "greedy", "num_beams": 1, "stop_at_newline": spec.family == "qwen",
        "max_source_length": None if spec.family == "qwen" else 512,
        "max_new_tokens": "2 * source_tokens + 16",
        "prefix": en.DEFAULT_COEDIT_PREFIX if spec.family == "t5" else "",
        "save_scores": True,
        "prompt_sha256": {lang: provenance.file_hash(PROMPTS / f"{lang}_grammar.txt")
                          for lang in templates},
        "runner_output": runner_v2.POSTPROCESS,
    }
    protocol = runner_v2.gate_test_access(paths, True, "grammar_baselines", config) if sealed else None
    outputs = []
    for path, lang in zip(paths, spec.langs):
        records = read_sources(path, lang)
        started = time.monotonic()
        rows, score_rows = [], []
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            active = [row for row in batch if row["source"].strip()]
            scores: list[dict[str, Any]] = []
            generated = generate_sources(
                spec, model, tokenizer, [row["source"] for row in active],
                templates.get(lang), scores) if active else []
            if len(generated) != len(active) or len(scores) != len(active):
                raise RuntimeError("Số dự đoán hoặc điểm token khác số nguồn trong batch.")
            predictions = dict(zip((row["id"] for row in active), generated))
            scores_by_id = dict(zip((row["id"] for row in active), scores))
            rows.extend({"id": row["id"], "source": row["source"],
                         "prediction": predictions.get(row["id"], "")} for row in batch)
            score_rows.extend({"id": row["id"], **scores_by_id.get(
                row["id"], runner_v2.empty_score_row("empty_source"))} for row in batch)
        system = runner_v2.system_tag(spec.run, split)
        pred_dir = destination / "predictions"
        by_lang = pred_dir / runner_v2.BY_LANG / f"{system}_{lang}.jsonl"
        by_lang.parent.mkdir(parents=True, exist_ok=True)
        by_lang.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                           encoding="utf-8", newline="\n")
        # gram là nhãn cố định của tập, không lấy từ bản ghi gold.
        cells = runner_v2.write_cell_views(rows, [{"id": r["id"], "noise": "gram"} for r in rows],
                                           pred_dir, system, lang)
        meta = destination / "logs" / f"{system}_{lang}.meta.json"
        score_path = meta.with_name(f"{system}_{lang}.scores.jsonl")
        score_path.parent.mkdir(parents=True, exist_ok=True)
        score_path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in score_rows),
            encoding="utf-8", newline="\n")
        run_info = provenance.run_provenance(path, Path(__file__), {
            **config, "lang": lang,
            "inference_code_sha256": {module.__name__: provenance.file_hash(Path(module.__file__))
                                       for module in (en, vi, run_llm, runner_v2)},
        })
        write_json(meta, {**config, **run_info, "lang": lang, "n_lines": len(rows),
                          "seconds": round(time.monotonic() - started, 3),
                          "resolved_model_revision": provenance.model_revision(model),
                          "official_test": sealed, "protocol": protocol,
                          "pred_sha256": provenance.stream_hash(by_lang)})
        outputs.extend([by_lang, *cells, meta, score_path])
        print(f"Đã sinh {system}/{lang}: {len(rows)} dòng.", flush=True)
    runner_v2.log_test_outputs(protocol, "grammar_baselines", outputs)
    return outputs


def seal(spec: Baseline, args: argparse.Namespace, work: Path) -> Path:
    """Gói test và dev, ghi SHA-256 rồi xóa bản test rời."""
    work_root = (args.out_dir / "sealed_work").resolve()
    if (work.is_symlink() or work.resolve().parent != work_root
            or work.name != spec.run):
        raise ValueError("Thư mục niêm phong không hợp lệ.")
    target = args.out_dir / "sealed" / f"{spec.run}.tar.gz"
    if target.exists():
        raise FileExistsError(f"Không ghi đè gói niêm phong: {target}")
    files = {f"test/{path.relative_to(work).as_posix()}": path
             for path in sorted(work.rglob("*")) if path.is_file()}
    for sub in ("predictions", "logs"):
        for path in sorted((args.out_dir / "dev" / sub).rglob(f"{spec.run}-fingram-dev_*")):
            if path.is_file():
                files[f"dev/{sub}/{path.relative_to(args.out_dir / 'dev' / sub).as_posix()}"] = path
    digest = deterministic_tar(files, target)
    sums_path = target.parent / "SHA256SUMS"
    sums = {**read_sums(sums_path), target.name: digest}
    sums_path.write_text("".join(f"{sums[name]}  {name}\n" for name in sorted(sums)),
                         encoding="utf-8", newline="\n")
    provenance.log_test_access({"tool": "grammar_baselines", "event": "sealed",
                                "system": spec.run, "archive": runner_v2.display_path(target),
                                "sha256": digest, "members": len(files)})
    shutil.rmtree(work)
    print(f"Đã niêm phong {target.name}; SHA-256: {digest}", flush=True)
    return target


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", nargs="+", choices=tuple(BASELINES), default=list(BASELINES))
    parser.add_argument("--data_dir", type=Path, default=DATA_V2)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16",
                        help="CoEdIT và CPU luôn dùng fp32 vì T5 không an toàn ở fp16.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--official_test", action="store_true",
                        help="Sau dev, sinh và niêm phong FinGram test cùng L1.")
    for name in BASELINES:
        option = name.replace(".", "_").replace("-", "_") + "_revision"
        parser.add_argument(f"--{option}", help="Commit SHA của mô hình và tokenizer.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch_size phải >= 1.")
    return args


def main(argv: Sequence[str] | None = None) -> list[Path]:
    args = parse_args(argv)
    assert_v2_path(args.out_dir)
    specs = [BASELINES[name] for name in dict.fromkeys(args.baseline)]
    revisions = revisions_for(args, specs)
    if args.official_test:
        for spec in specs:
            for path in (args.out_dir / "sealed" / f"{spec.run}.tar.gz",
                         args.out_dir / "sealed_work" / spec.run):
                if path.exists():
                    raise FileExistsError(f"Đã có lượt niêm phong hoặc lượt dở dang: {path}")
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Không có CUDA; dùng --device cpu.")
    en.set_seed(args.seed)
    written = []
    # Hoàn tất dev của mọi baseline trước bất kỳ lần truy cập test nào.
    for stage in ("dev", "sealed") if args.official_test else ("dev",):
        for spec in specs:
            model, tokenizer = load_baseline(spec, args, revisions[spec.name])
            try:
                if stage == "dev":
                    written.extend(infer_split(spec, "fingram-dev", args, revisions[spec.name],
                                               model, tokenizer, args.out_dir / "dev"))
                else:
                    work = args.out_dir / "sealed_work" / spec.run
                    work.mkdir(parents=True)
                    for split in ("fingram-test", "l1"):
                        infer_split(spec, split, args, revisions[spec.name], model, tokenizer, work)
                    written.append(seal(spec, args, work))
            finally:
                del model, tokenizer
                release_model()
    return written


if __name__ == "__main__":
    main()
