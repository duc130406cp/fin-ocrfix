"""Phân tích ablation từng thành phần của guard-v2 trên tập validation (kế hoạch v2, mục 6.3).

Chỉ đọc tập val (`data/v2/val_{vi,en}.jsonl`), cấu hình guard/postprocess đã chọn trên val
(`results/v2/guards/{system}.json`, `results/v2/postprocess/{system}.json`) và dự đoán val đã lưu
(`results/v2/evaluation/val/{system}-s{seed}-val_{lang}_{noise}.jsonl`). Tuyệt đối không chạm
tới bất kỳ file test nào đã khóa.

    python -X utf8 src/guard_ablation_val.py
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_v2 as ev2  # noqa: E402
import metrics  # noqa: E402
import metrics_v2  # noqa: E402
from guardrails import GuardConfig, apply_guard  # noqa: E402
from postprocess import PostprocessConfig, clean_output  # noqa: E402
from v2paths import RESULTS_V2, assert_v2_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEMS: tuple[str, ...] = ("s2s-b", "llm-0.8")
DEFAULT_SEEDS: tuple[str, ...] = ("s1", "s2", "s3")
DEFAULT_LANGS: tuple[str, ...] = ("vi", "en")
DEFAULT_NOISES: tuple[str, ...] = ("light", "heavy")

# Thứ tự biến thể dùng chung cho bảng, CSV và biểu đồ.
ABLATION_ORDER: tuple[tuple[str, str], ...] = (
    ("raw", "Không guard (raw)"),
    ("full_guard", "Guard-v2 đầy đủ"),
    ("no_line_gate", "Tắt line_gate"),
    ("no_edit_gate", "Tắt edit_gate"),
    ("no_number_rule", "Tắt number_rule"),
    ("no_final_punct", "Tắt final_punct"),
    ("no_first_case", "Tắt first_case"),
    ("no_quote_style", "Tắt quote_style"),
)

ABLATION_LABELS: dict[str, str] = dict(ABLATION_ORDER)

RATE_METRICS: tuple[str, ...] = (
    "cer",
    "cer_src",
    "delta_cer",
    "worse_rate",
    "clean_corrupted_rate",
    "exact_line_rate",
    "num_acc",
    "num_broken_rate",
    "num_repaired_rate",
    "term_recall",
    "term_broken_rate",
    "der_fixed",
    "diac_harm_rate",
)

COUNT_METRICS: tuple[str, ...] = (
    "num_value_change_introduced",
    "n_guard_fired",
    "n_changed_from_raw",
    "n_changed_from_src",
)

SYSTEM_DISPLAY: dict[str, str] = {
    "s2s-b": "S2S-B (ByT5-base)",
    "llm-0.8": "LLM-0.8 (Qwen3.5-0.8B)",
}


def build_guard_ablations(full_cfg: GuardConfig) -> list[tuple[str, GuardConfig | None]]:
    """Tạo 8 cấu hình biến thể: raw (None), full_guard và 6 biến thể tắt từng thành phần."""
    return [
        ("raw", None),
        ("full_guard", full_cfg),
        ("no_line_gate", dataclasses.replace(full_cfg, line_gate=False)),
        ("no_edit_gate", dataclasses.replace(full_cfg, edit_gate=False)),
        ("no_number_rule", dataclasses.replace(full_cfg, number_rule=False)),
        ("no_final_punct", dataclasses.replace(full_cfg, revert_final_punct=False)),
        ("no_first_case", dataclasses.replace(full_cfg, revert_first_case=False)),
        ("no_quote_style", dataclasses.replace(full_cfg, revert_quote_style=False)),
    ]


def _pct(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return float(value) * 100.0


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def evaluate_val_run(
    *,
    system: str,
    seed: str,
    lang: str,
    noise: str,
    gold: Sequence[ev2.GoldRow],
    pred_path: Path,
    post_cfg: PostprocessConfig,
    guard_cfg: GuardConfig,
    terms: Sequence[metrics.Term] | None,
) -> list[dict[str, Any]]:
    """Chạy hậu xử lý + 8 biến thể guard-v2 cho một file dự đoán val."""
    preds = ev2.align_predictions(gold, pred_path)
    sources = [row.source for row in gold]
    targets = [row.target for row in gold]
    normalize = metrics.normalize_text

    cleaned = [clean_output(s, p, lang, (), post_cfg) for s, p in zip(sources, preds)]
    raw_texts = [res.text for res in cleaned]

    rows: list[dict[str, Any]] = []
    for variant_name, cfg in build_guard_ablations(guard_cfg):
        if cfg is None:
            texts = list(raw_texts)
            n_guard_fired = 0
        else:
            guarded = [apply_guard(s, r, lang, cfg) for s, r in zip(sources, raw_texts)]
            texts = [res.text for res in guarded]
            n_guard_fired = sum(bool(res.fired) for res in guarded)

        res = metrics_v2.compute_v2(texts, sources, targets, lang, terms)
        row: dict[str, Any] = {
            "system": system,
            "seed": seed,
            "lang": lang,
            "noise": noise,
            "variant": variant_name,
            "n_lines": len(gold),
            "n_guard_fired": n_guard_fired,
            "n_changed_from_raw": sum(
                normalize(t) != normalize(r) for t, r in zip(texts, raw_texts)
            ),
            "n_changed_from_src": sum(
                normalize(t) != normalize(s) for t, s in zip(texts, sources)
            ),
            "num_value_change_introduced": int(res["num_value_change_introduced"]),
        }
        for key in RATE_METRICS:
            row[f"{key}_pct"] = _pct(res.get(key))
        rows.append(row)
    return rows


def aggregate_across_seeds(seed_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trung bình cộng và độ lệch chuẩn qua các seed cho từng (system, lang, noise, variant)."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in seed_rows:
        key = (row["system"], row["lang"], row["noise"], row["variant"])
        groups.setdefault(key, []).append(row)

    order_map = {name: idx for idx, (name, _) in enumerate(ABLATION_ORDER)}
    raw_summary: list[dict[str, Any]] = []
    full_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}

    for (system, lang, noise, variant), items in groups.items():
        agg: dict[str, Any] = {
            "system": system,
            "lang": lang,
            "noise": noise,
            "variant": variant,
            "variant_label": ABLATION_LABELS.get(variant, variant),
            "n_seeds": len(items),
            "n_lines": items[0]["n_lines"],
        }
        for key in RATE_METRICS:
            col = f"{key}_pct"
            vals = [float(it[col]) for it in items if it[col] is not None]
            agg[col] = statistics.mean(vals) if vals else None
            agg[f"{key}_std_pp"] = statistics.stdev(vals) if len(vals) >= 2 else (0.0 if vals else None)
        for key in COUNT_METRICS:
            vals = [int(it[key]) for it in items]
            agg[f"{key}_mean"] = statistics.mean(vals)
            agg[f"{key}_sum"] = sum(vals)
        raw_summary.append(agg)
        if variant == "full_guard":
            full_lookup[(system, lang, noise)] = agg

    for agg in raw_summary:
        base = full_lookup.get((agg["system"], agg["lang"], agg["noise"]))
        for rate_key, out_col in (
            ("cer_pct", "delta_cer_vs_full_pp"),
            ("worse_rate_pct", "delta_worse_vs_full_pp"),
            ("clean_corrupted_rate_pct", "delta_clean_corrupted_vs_full_pp"),
            ("num_acc_pct", "delta_num_acc_vs_full_pp"),
            ("term_recall_pct", "delta_term_recall_vs_full_pp"),
        ):
            if base and agg[rate_key] is not None and base[rate_key] is not None:
                agg[out_col] = agg[rate_key] - base[rate_key]
            else:
                agg[out_col] = None
        if base:
            agg["delta_num_value_change_vs_full"] = (
                agg["num_value_change_introduced_sum"] - base["num_value_change_introduced_sum"]
            )
        else:
            agg["delta_num_value_change_vs_full"] = None

    sys_rank = {"s2s-b": 0, "llm-0.8": 1}
    raw_summary.sort(
        key=lambda r: (
            sys_rank.get(r["system"], 99),
            0 if r["lang"] == "vi" else 1,
            0 if r["noise"] == "light" else 1,
            order_map.get(r["variant"], 99),
        )
    )
    return raw_summary


def write_csv_tables(
    seed_rows: Sequence[dict[str, Any]],
    summary_rows: Sequence[dict[str, Any]],
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_path = out_dir / "guard_ablation_val_seeds.csv"
    summary_path = out_dir / "guard_ablation_val.csv"
    for p in (seed_path, summary_path):
        assert_v2_path(p)

    seed_cols = [
        "system",
        "seed",
        "lang",
        "noise",
        "variant",
        "n_lines",
        *(f"{k}_pct" for k in RATE_METRICS),
        *COUNT_METRICS,
    ]
    with seed_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=seed_cols, lineterminator="\n")
        writer.writeheader()
        for r in seed_rows:
            out = {k: r.get(k, "") for k in seed_cols}
            for k in RATE_METRICS:
                out[f"{k}_pct"] = _fmt(r.get(f"{k}_pct"))
            writer.writerow(out)

    summary_cols = [
        "system",
        "lang",
        "noise",
        "variant",
        "variant_label",
        "n_seeds",
        "n_lines",
        *(f"{k}_pct" for k in RATE_METRICS),
        *(f"{k}_std_pp" for k in RATE_METRICS),
        "num_value_change_introduced_mean",
        "num_value_change_introduced_sum",
        "n_guard_fired_mean",
        "n_guard_fired_sum",
        "n_changed_from_raw_mean",
        "n_changed_from_src_mean",
        "delta_cer_vs_full_pp",
        "delta_worse_vs_full_pp",
        "delta_clean_corrupted_vs_full_pp",
        "delta_num_acc_vs_full_pp",
        "delta_term_recall_vs_full_pp",
        "delta_num_value_change_vs_full",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_cols, lineterminator="\n")
        writer.writeheader()
        for r in summary_rows:
            out: dict[str, Any] = {}
            for col in summary_cols:
                val = r.get(col)
                if isinstance(val, float):
                    digits = 2 if col.endswith("_mean") else 4
                    out[col] = _fmt(val, digits=digits)
                elif val is None:
                    out[col] = ""
                else:
                    out[col] = val
            writer.writerow(out)
    return seed_path, summary_path


def write_markdown_report(summary_rows: Sequence[dict[str, Any]], out_dir: Path) -> Path:
    md_path = out_dir / "guard_ablation_val.md"
    assert_v2_path(md_path)
    lines = [
        "# Guard-v2 Component Ablation on Validation (`val`, 3 seeds)",
        "",
        "Thử nghiệm loại bỏ từng thành phần (leave-one-out) của `guard-v2` trên tập `val` "
        "(`data/v2/val_{vi,en}.jsonl`), dùng đúng cấu hình đã chọn trên val "
        "(`results/v2/guards/{s2s-b,llm-0.8}.json`) và dự đoán val của 3 seed (`s1–s3`). "
        "Tập test không bị truy cập.",
        "",
    ]

    for system in dict.fromkeys(r["system"] for r in summary_rows):
        lines.append(f"## {SYSTEM_DISPLAY.get(system, system)}")
        lines.append("")
        sys_rows = [r for r in summary_rows if r["system"] == system]
        for lang, noise in dict.fromkeys((r["lang"], r["noise"]) for r in sys_rows):
            cell_rows = [r for r in sys_rows if r["lang"] == lang and r["noise"] == noise]
            cer_src = cell_rows[0].get("cer_src_pct")
            lines.append(
                f"### `{lang}/{noise}` (OCR gốc CER = {_fmt(cer_src, 2)}%, "
                f"{cell_rows[0]['n_lines']} dòng × {cell_rows[0]['n_seeds']} seed)"
            )
            lines.append("")
            lines.append(
                "| Biến thể | CER (%) | ΔCER vs Full (pp) | Worse (%) | CleanCorr (%) | "
                "NumAcc (%) | NumValChg (sum 3s) | TermRec (%) | GuardFired/seed |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in cell_rows:
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            r["variant"],
                            _fmt(r["cer_pct"], 2),
                            _fmt(r["delta_cer_vs_full_pp"], 3),
                            _fmt(r["worse_rate_pct"], 2),
                            _fmt(r["clean_corrupted_rate_pct"], 2),
                            _fmt(r["num_acc_pct"], 2),
                            str(r["num_value_change_introduced_sum"]),
                            _fmt(r["term_recall_pct"], 2),
                            _fmt(r["n_guard_fired_mean"], 1),
                        ]
                    )
                    + " |"
                )
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def plot_ablation_figure(summary_rows: Sequence[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Vẽ biểu đồ tác động biên khi tắt từng thành phần guard-v2 so với full_guard."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )

    variants = [v for v, _ in ABLATION_ORDER if v != "full_guard"]
    short_labels = {
        "raw": "raw (no guard)",
        "no_line_gate": "-line_gate",
        "no_edit_gate": "-edit_gate",
        "no_number_rule": "-number_rule",
        "no_final_punct": "-final_punct",
        "no_first_case": "-first_case",
        "no_quote_style": "-quote_style",
    }
    systems = [s for s in ("s2s-b", "llm-0.8") if any(r["system"] == s for r in summary_rows)]
    cells = [("vi", "light"), ("vi", "heavy"), ("en", "light"), ("en", "heavy")]
    cell_colors = {
        ("vi", "light"): "#2563EB",
        ("vi", "heavy"): "#DC2626",
        ("en", "light"): "#0D9488",
        ("en", "heavy"): "#D97706",
    }

    metrics_panels = [
        ("delta_cer_vs_full_pp", "ΔCER khi tắt vs Full (pp, ↓ tốt hơn)"),
        ("delta_worse_vs_full_pp", "ΔWorse khi tắt vs Full (pp, ↓ tốt hơn)"),
        ("delta_num_value_change_vs_full", "ΔLỗi giá trị số (sum 3 seed, ↓ tốt hơn)"),
    ]

    fig, axes = plt.subplots(
        len(systems),
        len(metrics_panels),
        figsize=(15.5, 4.4 * max(1, len(systems))),
        squeeze=False,
    )

    y = np.arange(len(variants))
    present_cells = [
        c for c in cells if any(r["lang"] == c[0] and r["noise"] == c[1] for r in summary_rows)
    ]
    n_c = max(1, len(present_cells))
    bar_h = min(0.18, 0.78 / n_c)

    for s_idx, system in enumerate(systems):
        sys_rows = [r for r in summary_rows if r["system"] == system]
        for p_idx, (col, title) in enumerate(metrics_panels):
            ax = axes[s_idx][p_idx]
            ax.axvline(0.0, color="#334155", linewidth=1.0, zorder=2)
            for c_idx, (lg, ns) in enumerate(present_cells):
                vals = []
                for var in variants:
                    hit = [
                        r
                        for r in sys_rows
                        if r["lang"] == lg and r["noise"] == ns and r["variant"] == var
                    ]
                    val = hit[0].get(col) if hit else None
                    vals.append(float(val) if val is not None else 0.0)
                offset = (c_idx - (n_c - 1) / 2) * bar_h
                ax.barh(
                    y + offset,
                    vals,
                    height=bar_h * 0.9,
                    label=f"{lg}/{ns}",
                    color=cell_colors[(lg, ns)],
                    alpha=0.9,
                    zorder=3,
                )
            ax.set_yticks(y)
            ax.set_yticklabels([short_labels[v] for v in variants], fontsize=9)
            ax.invert_yaxis()
            ax.set_title(f"{SYSTEM_DISPLAY.get(system, system)} · {title}", fontsize=10, fontweight="bold")
            if s_idx == 0 and p_idx == len(metrics_panels) - 1:
                ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)

    fig.suptitle(
        "Guard-v2 Component Ablation on Validation (tác động biên khi tắt từng thành phần, 3 seed)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    png_path = out_dir / "guard_ablation_val.png"
    pdf_path = out_dir / "guard_ablation_val.pdf"
    for p in (png_path, pdf_path):
        assert_v2_path(p)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def run_ablation(
    *,
    systems: Sequence[str] = DEFAULT_SYSTEMS,
    seeds: Sequence[str] = DEFAULT_SEEDS,
    langs: Sequence[str] = DEFAULT_LANGS,
    noises: Sequence[str] = DEFAULT_NOISES,
    val_dir: Path = RESULTS_V2 / "evaluation" / "val",
    guard_dir: Path = RESULTS_V2 / "guards",
    postprocess_dir: Path = RESULTS_V2 / "postprocess",
    data_dir: Path = ROOT / "data" / "v2",
    terms_path: Path = ROOT / "data" / "terms.csv",
    out_dir: Path = RESULTS_V2 / "analysis",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    assert_v2_path(out_dir / "guard_ablation_val.csv")
    split = ev2.GOLD_SPLITS["val"]
    terms_by_lang = metrics.load_terms(terms_path) if terms_path and terms_path.is_file() else {}

    gold_cache: dict[tuple[str, str], list[ev2.GoldRow]] = {}
    for lang in langs:
        gold_path = data_dir / f"val_{lang}.jsonl"
        if ev2.is_test_gold(gold_path):
            raise ev2.EvaluationError(f"Từ chối chạy guard_ablation_val trên tập test: {gold_path}")
        for noise in noises:
            gold_cache[(lang, noise)] = split.reader(gold_path, lang, noise)

    seed_rows: list[dict[str, Any]] = []
    for system in systems:
        guard_path = guard_dir / f"{system}.json"
        post_path = postprocess_dir / f"{system}.json"
        for lang in langs:
            guard_cfg = ev2._load_config(guard_path, GuardConfig, lang)
            post_cfg = (
                ev2._load_config(post_path, PostprocessConfig, lang)
                if post_path.is_file()
                else PostprocessConfig()
            )
            terms = terms_by_lang.get(lang)
            for noise in noises:
                gold = gold_cache[(lang, noise)]
                for seed in seeds:
                    pred_path = val_dir / f"{system}-{seed}-val_{lang}_{noise}.jsonl"
                    if not pred_path.is_file():
                        continue
                    seed_rows.extend(
                        evaluate_val_run(
                            system=system,
                            seed=seed,
                            lang=lang,
                            noise=noise,
                            gold=gold,
                            pred_path=pred_path,
                            post_cfg=post_cfg,
                            guard_cfg=guard_cfg,
                            terms=terms,
                        )
                    )

    if not seed_rows:
        raise RuntimeError(f"Không tìm thấy file dự đoán val phù hợp trong {val_dir}")

    summary_rows = aggregate_across_seeds(seed_rows)
    write_csv_tables(seed_rows, summary_rows, out_dir)
    write_markdown_report(summary_rows, out_dir)
    plot_ablation_figure(summary_rows, out_dir)
    return seed_rows, summary_rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS))
    parser.add_argument("--seeds", nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--val_dir", type=Path, default=RESULTS_V2 / "evaluation" / "val")
    parser.add_argument("--guard_dir", type=Path, default=RESULTS_V2 / "guards")
    parser.add_argument("--postprocess_dir", type=Path, default=RESULTS_V2 / "postprocess")
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data" / "v2")
    parser.add_argument("--terms", type=Path, default=ROOT / "data" / "terms.csv")
    parser.add_argument("--out_dir", type=Path, default=RESULTS_V2 / "analysis")
    args = parser.parse_args(argv)

    seed_rows, summary_rows = run_ablation(
        systems=args.systems,
        seeds=args.seeds,
        val_dir=args.val_dir,
        guard_dir=args.guard_dir,
        postprocess_dir=args.postprocess_dir,
        data_dir=args.data_dir,
        terms_path=args.terms,
        out_dir=args.out_dir,
    )
    print(
        f"[guard_ablation_val] Đã chấm {len(seed_rows)} lượt val "
        f"({len(summary_rows)} hàng tổng hợp 3 seed) -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
