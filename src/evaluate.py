#!/usr/bin/env python3
"""R5 · Chấm file predictions theo Plan4project C5, xuất results/metrics/*.json và results/summary.csv.

Đầu vào (C3): results/predictions/{model}_{lang}_{noise}.jsonl, mỗi dòng có id, source, prediction.
Gold: data/{lang}_test.jsonl (hoặc --gold), chỉ lấy các dòng đúng mức nhiễu của file predictions.
Meta (tuỳ chọn): results/logs/{stem}.meta.json của R3/R4 -> checkpoint (model_id), prompt_variant.

Đầu ra:
  - results/metrics/{stem}.json: mọi metric ở thang TỶ LỆ [0, 1] (NaN ghi null), kèm khối counts.
    Không ghi thời gian chạy: chạy lại trên cùng đầu vào cho ra file giống hệt từng byte.
  - results/summary.csv: dựng lại từ TẤT CẢ results/metrics/*.json, đơn vị PHẦN TRĂM (cột _pct),
    làm tròn 4 chữ số, NaN để ô trống. Tên cột khớp COLUMN_ALIASES (+ hậu tố _pct) của analyze.py.

Mọi công thức metric nằm ở src/metrics.py; file này chỉ đọc dữ liệu, kiểm tra, gọi hàm và ghi kết quả.

Lệnh chạy (C6):
    python src/evaluate.py --pred results/predictions/<file>.jsonl --gold data/vi_test.jsonl
    python src/evaluate.py --pred_dir results/predictions/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

STEM_RE = re.compile(r"^(.+)_(vi|en)_(light|heavy)$")
PROMPT_VARIANTS = ("basic", "strict")

# Khối "metrics" của file json (thang tỷ lệ). Thứ tự này cũng là thứ tự cột _pct trong summary.
RATE_KEYS: tuple[str, ...] = (
    "cer",
    "wer",
    "cer_source",
    "wer_source",
    "cer_improvement",
    "worse_rate",
    "clean_corrupted_rate",
    "number_preservation",
    "term_preservation",
    "diacritic_error_rate",
    *(f"fix_{label}" for label in metrics.ERROR_LABELS),
)

# Khối "counts" của file json.
COUNT_KEYS: tuple[str, ...] = (
    "n_clean_lines",
    "n_number_lines",
    "broken_valid_numbers",
    "n_term_occurrences",
    "n_diacritic_pairs",
    *(f"n_{label}" for label in metrics.ERROR_LABELS),
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "model",
    "checkpoint",
    "prompt_variant",
    "lang",
    "noise",
    "n_lines",
    "cer_pct",
    "wer_pct",
    "cer_source_pct",
    "wer_source_pct",
    "cer_improvement_pct",
    "worse_rate_pct",
    "clean_corrupted_rate_pct",
    "n_clean_lines",
    "number_preservation_pct",
    "n_number_lines",
    "broken_valid_numbers",
    "term_preservation_pct",
    "n_term_occurrences",
    "diacritic_error_rate_pct",
    "n_diacritic_pairs",
    *(f"fix_{label}_pct" for label in metrics.ERROR_LABELS),
    *(f"n_{label}" for label in metrics.ERROR_LABELS),
)

TEXT_COLUMNS = ("model", "checkpoint", "prompt_variant", "lang", "noise")


class EvaluationError(ValueError):
    """Đầu vào không hợp lệ để chấm; luôn dừng, không chấm tiếp."""


@dataclass(frozen=True)
class PredFileName:
    stem: str
    model: str
    lang: str
    noise: str


# ==============================================================================
# Đọc đầu vào
# ==============================================================================


def parse_pred_filename(path: str | Path) -> PredFileName:
    """Tách {model}_{lang}_{noise}.jsonl; tên sai mẫu -> EvaluationError."""
    path = Path(path)
    match = STEM_RE.match(path.stem) if path.suffix == ".jsonl" else None
    if not match:
        raise EvaluationError(
            f"Tên file predictions sai mẫu: '{path.name}'. Cần dạng {{model}}_{{lang}}_{{noise}}.jsonl "
            "với lang thuộc vi|en và noise thuộc light|heavy (vd baseline_vi_light.jsonl)."
        )
    model, lang, noise = match.groups()
    return PredFileName(stem=path.stem, model=model, lang=lang, noise=noise)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Đọc jsonl (UTF-8), bỏ dòng trống; dòng hỏng hoặc không phải object -> EvaluationError."""
    if not path.is_file():
        raise EvaluationError(f"Không tìm thấy file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationError(f"{path}:{lineno}: JSON hỏng ({exc.msg}).") from exc
            if not isinstance(row, dict):
                raise EvaluationError(f"{path}:{lineno}: mỗi dòng phải là một JSON object.")
            rows.append(row)
    return rows


def load_gold(gold_path: Path, lang: str, noise: str) -> list[dict[str, Any]]:
    """Các dòng gold đúng mức nhiễu, giữ thứ tự file. Lệch ngôn ngữ hoặc không còn dòng -> lỗi."""
    rows = [r for r in read_jsonl(gold_path) if r.get("noise") == noise]
    if not rows:
        raise EvaluationError(f"Gold {gold_path} không có dòng nào với noise='{noise}'.")
    wrong_lang = [r.get("id") for r in rows if r.get("lang") != lang]
    if wrong_lang:
        raise EvaluationError(
            f"Gold {gold_path} có {len(wrong_lang)} dòng không thuộc lang='{lang}' của file "
            f"predictions (vd id {wrong_lang[0]!r}). Kiểm tra lại --gold."
        )
    for row in rows:
        for field in ("id", "source", "target"):
            if not isinstance(row.get(field), str):
                raise EvaluationError(
                    f"Gold {gold_path}: dòng id {row.get('id')!r} thiếu hoặc sai kiểu trường '{field}'."
                )
    return rows


def infer_prompt_variant(model: str) -> str:
    """'qwen3.5-2b-basic' -> 'basic'; không có hậu tố -basic/-strict -> ''."""
    for variant in PROMPT_VARIANTS:
        if model.endswith(f"-{variant}"):
            return variant
    return ""


def load_run_meta(log_dir: Path, name: PredFileName) -> tuple[str, str]:
    """(checkpoint, prompt_variant) từ {log_dir}/{stem}.meta.json nếu có, ngược lại suy từ tên model."""
    meta_path = log_dir / f"{name.stem}.meta.json"
    checkpoint, prompt_variant = "", ""
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"File meta hỏng: {meta_path} ({exc.msg}).") from exc
        if not isinstance(meta, dict):
            raise EvaluationError(f"File meta phải là một JSON object: {meta_path}")
        checkpoint = str(meta.get("model_id") or "")
        prompt_variant = str(meta.get("prompt_variant") or "")
    return checkpoint, prompt_variant or infer_prompt_variant(name.model)


def display_path(path: Path) -> str:
    """Đường dẫn ghi vào json: tương đối so với gốc repo nếu nằm trong repo, dạng '/'."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ==============================================================================
# Kiểm tra & chấm
# ==============================================================================


def validate_and_align(
    gold_rows: Sequence[Mapping[str, Any]],
    pred_rows: Sequence[Mapping[str, Any]],
    pred_path: Path,
) -> list[str]:
    """Kiểm tra predictions trước khi chấm; trả về list prediction theo thứ tự gold.

    - mỗi dòng có id, prediction là chuỗi (chuỗi rỗng hợp lệ), source là chuỗi;
    - id khớp gold (metrics.align_predictions: thiếu / trùng / id lạ -> lỗi);
    - source trùng source gold sau normalize_text (phát hiện predictions chạy trên dữ liệu cũ).
    """
    for idx, row in enumerate(pred_rows, start=1):
        if "id" not in row:
            raise EvaluationError(f"{pred_path}: dòng dữ liệu thứ {idx} thiếu trường 'id'.")
        for field in ("prediction", "source"):
            if field not in row:
                raise EvaluationError(f"{pred_path}: id {row['id']!r} thiếu trường '{field}'.")
            if not isinstance(row[field], str):
                raise EvaluationError(
                    f"{pred_path}: id {row['id']!r} có '{field}' không phải chuỗi "
                    f"({type(row[field]).__name__})."
                )

    try:
        preds = metrics.align_predictions(gold_rows, pred_rows)
    except ValueError as exc:
        raise EvaluationError(f"{pred_path}: {exc}") from exc

    pred_source = {row["id"]: row["source"] for row in pred_rows}
    for gold in gold_rows:
        if metrics.normalize_text(pred_source[gold["id"]]) != metrics.normalize_text(gold["source"]):
            raise EvaluationError(
                f"{pred_path}: source của id {gold['id']!r} lệch với gold "
                "(predictions có thể chạy trên bản dữ liệu cũ; hãy chạy lại mô hình)."
            )
    return preds


def compute_metrics(
    gold_rows: Sequence[Mapping[str, Any]],
    preds: Sequence[str],
    terms: Sequence[metrics.Term],
    lang: str,
) -> tuple[dict[str, float], dict[str, int | None]]:
    """Gọi các hàm của metrics.py; trả về (rates ở thang [0, 1], counts)."""
    sources = [r["source"] for r in gold_rows]
    targets = [r["target"] for r in gold_rows]

    cer = metrics.corpus_cer(preds, targets)
    cer_source = metrics.corpus_cer(sources, targets)
    numbers = metrics.number_preservation(
        preds, sources, targets, [bool(r.get("has_number")) for r in gold_rows]
    )
    term_res = metrics.term_preservation(preds, targets, terms)
    diacritic = metrics.diacritic_error_rate(preds, targets) if lang == "vi" else None
    fix_rates = metrics.error_type_fix_rates(preds, targets, [r.get("error_types") for r in gold_rows])

    rates: dict[str, float] = {
        "cer": cer,
        "wer": metrics.corpus_wer(preds, targets),
        "cer_source": cer_source,
        "wer_source": metrics.corpus_wer(sources, targets),
        "cer_improvement": metrics.cer_improvement(cer_source, cer),
        "worse_rate": metrics.worse_rate(preds, sources, targets),
        "clean_corrupted_rate": metrics.clean_corrupted_rate(preds, sources, targets),
        "number_preservation": numbers["rate"],
        "term_preservation": term_res["rate"],
        "diacritic_error_rate": diacritic["rate"] if diacritic else math.nan,
    }
    counts: dict[str, int | None] = {
        # Cùng định nghĩa "dòng sạch" với metrics.clean_corrupted_rate.
        "n_clean_lines": sum(
            metrics.normalize_text(s) == metrics.normalize_text(t) for s, t in zip(sources, targets)
        ),
        "n_number_lines": numbers["n_lines"],
        "broken_valid_numbers": numbers["broken_valid_numbers"],
        "n_term_occurrences": term_res["n_occurrences"],
        "n_diacritic_pairs": diacritic["n_pairs"] if diacritic else None,
    }
    for label in metrics.ERROR_LABELS:
        rates[f"fix_{label}"] = fix_rates[label]["rate"]
        counts[f"n_{label}"] = fix_rates[label]["n"]
    return rates, counts


def _nan_to_none(value: float) -> float | None:
    return None if math.isnan(value) else float(value)


def evaluate_file(
    pred_path: str | Path,
    *,
    terms_by_lang: Mapping[str, Sequence[metrics.Term]],
    data_dir: str | Path = "data",
    gold_path: str | Path | None = None,
    log_dir: str | Path = "results/logs",
) -> dict[str, Any]:
    """Chấm một file predictions; trả về bản ghi sẽ ghi ra results/metrics/{stem}.json."""
    pred_path = Path(pred_path)
    name = parse_pred_filename(pred_path)
    gold = Path(gold_path) if gold_path is not None else Path(data_dir) / f"{name.lang}_test.jsonl"
    terms = terms_by_lang.get(name.lang)
    if not terms:
        raise EvaluationError(f"Không có thuật ngữ nào cho lang='{name.lang}' trong terms.csv.")

    gold_rows = load_gold(gold, name.lang, name.noise)
    preds = validate_and_align(gold_rows, read_jsonl(pred_path), pred_path)
    rates, counts = compute_metrics(gold_rows, preds, terms, name.lang)
    checkpoint, prompt_variant = load_run_meta(Path(log_dir), name)

    return {
        "model": name.model,
        "checkpoint": checkpoint,
        "prompt_variant": prompt_variant,
        "lang": name.lang,
        "noise": name.noise,
        "n_lines": len(gold_rows),
        "pred_file": display_path(pred_path),
        "gold_file": display_path(gold),
        "gold_sha256": sha256_file(gold),
        "metrics": {key: _nan_to_none(rates[key]) for key in RATE_KEYS},
        "counts": {key: counts[key] for key in COUNT_KEYS},
    }


# ==============================================================================
# Ghi kết quả
# ==============================================================================


def write_metrics_json(record: Mapping[str, Any], metrics_dir: str | Path) -> Path:
    stem = f"{record['model']}_{record['lang']}_{record['noise']}"
    out = Path(metrics_dir) / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    return out


def format_pct(ratio: float | None) -> str:
    """Tỷ lệ -> phần trăm làm tròn 4 chữ số; None/NaN -> ô trống."""
    if ratio is None or math.isnan(ratio):
        return ""
    value = round(ratio * 100.0, 4)
    if value == 0:
        value = 0.0  # tránh "-0.0000"
    return f"{value:.4f}"


def format_count(value: int | None) -> str:
    return "" if value is None else str(int(value))


def summary_row(record: Mapping[str, Any], source: Path) -> dict[str, str]:
    try:
        row = {col: str(record[col] if record[col] is not None else "") for col in TEXT_COLUMNS}
        row["n_lines"] = format_count(record["n_lines"])
        for key in RATE_KEYS:
            row[f"{key}_pct"] = format_pct(record["metrics"][key])
        for key in COUNT_KEYS:
            row[key] = format_count(record["counts"][key])
    except (KeyError, TypeError) as exc:
        raise EvaluationError(f"File metrics {source} thiếu khoá hoặc sai cấu trúc: {exc!r}") from exc
    return row


def build_summary(metrics_dir: str | Path, summary_path: str | Path) -> list[dict[str, str]]:
    """Dựng lại summary.csv từ mọi {metrics_dir}/*.json, sắp theo (model, lang, noise)."""
    rows = []
    for path in sorted(Path(metrics_dir).glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"File metrics hỏng: {path} ({exc.msg}).") from exc
        rows.append(summary_row(record, path))
    rows.sort(key=lambda r: (r["model"], r["lang"], r["noise"]))

    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def print_table(records: Sequence[Mapping[str, Any]]) -> None:
    cols = [
        ("cer", "CER%"),
        ("cer_source", "CERsrc%"),
        ("wer", "WER%"),
        ("cer_improvement", "Improv%"),
        ("worse_rate", "Worse%"),
        ("clean_corrupted_rate", "CleanBad%"),
        ("number_preservation", "Num%"),
        ("term_preservation", "Term%"),
        ("diacritic_error_rate", "Diac%"),
    ]
    width = max([len("stem")] + [len(f"{r['model']}_{r['lang']}_{r['noise']}") for r in records])
    print(f"{'stem':<{width}} {'n':>5} " + " ".join(f"{h:>9}" for _, h in cols))
    for r in records:
        stem = f"{r['model']}_{r['lang']}_{r['noise']}"
        cells = " ".join(f"{format_pct(r['metrics'][k]) or '-':>9}" for k, _ in cols)
        print(f"{stem:<{width}} {r['n_lines']:>5} {cells}")


# ==============================================================================
# CLI
# ==============================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="R5 · Chấm predictions (C5), ghi results/metrics/*.json và results/summary.csv."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred", type=Path, help="Một file results/predictions/{model}_{lang}_{noise}.jsonl.")
    src.add_argument("--pred_dir", type=Path, help="Chấm mọi file *.jsonl tên chuẩn trong thư mục.")
    parser.add_argument(
        "--gold", type=Path, default=None,
        help="File gold (chỉ dùng với --pred). Mặc định: {data_dir}/{lang}_test.jsonl.",
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--terms", type=Path, default=Path("data/terms.csv"))
    parser.add_argument("--log_dir", type=Path, default=Path("results/logs"))
    parser.add_argument("--metrics_dir", type=Path, default=Path("results/metrics"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.csv"))
    return parser


def collect_pred_files(pred_dir: Path) -> list[Path]:
    if not pred_dir.is_dir():
        raise EvaluationError(f"Không tìm thấy thư mục predictions: {pred_dir}")
    files = []
    for path in sorted(pred_dir.glob("*.jsonl")):
        if STEM_RE.match(path.stem):
            files.append(path)
        else:
            print(f"[R5] Bỏ qua (tên không theo mẫu {{model}}_{{lang}}_{{noise}}): {path}", file=sys.stderr)
    if not files:
        raise EvaluationError(f"Không có file predictions tên chuẩn nào trong {pred_dir}")
    return files


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gold is not None and args.pred is None:
        parser.error("--gold chỉ dùng cùng --pred (với --pred_dir, gold suy ra từ lang của từng file).")

    try:
        terms_by_lang = metrics.load_terms(args.terms)
        pred_files = [args.pred] if args.pred is not None else collect_pred_files(args.pred_dir)
        # Chấm hết rồi mới ghi: một file lỗi thì dừng và không ghi gì cả.
        records = [
            evaluate_file(
                path,
                terms_by_lang=terms_by_lang,
                data_dir=args.data_dir,
                gold_path=args.gold,
                log_dir=args.log_dir,
            )
            for path in pred_files
        ]
    except (OSError, ValueError) as exc:
        print(f"[R5] LỖI: {exc}", file=sys.stderr)
        return 1

    for record in records:
        out = write_metrics_json(record, args.metrics_dir)
        print(f"[R5] Đã ghi {out}")
    try:
        rows = build_summary(args.metrics_dir, args.summary)
    except EvaluationError as exc:
        print(f"[R5] LỖI khi dựng summary: {exc}", file=sys.stderr)
        return 1
    print(f"[R5] Đã dựng lại {args.summary} ({len(rows)} dòng)\n")
    print_table(records)
    return 0


if __name__ == "__main__":
    # Tránh UnicodeEncodeError khi stdout bị chuyển hướng với codepage không phải UTF-8 (Windows).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    sys.exit(main())
