# Vẽ các biểu đồ gọn cho báo cáo từ bảng phân tích trong results/v2/analysis

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "results/v2/analysis"

GRAY = "#a3a3a3"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
TEXT = "#191919"
MUTED = "#666666"


def load(name: str) -> list[dict[str, str]]:
    with (ANALYSIS / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick(rows, **keys) -> float:
    for row in rows:
        if all(row[k] == v for k, v in keys.items()):
            return float(row["estimate"])
    raise KeyError(keys)


def style(ax, ylabel: str) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def grouped(ax, groups: list[str], series: list[tuple[str, str, list[float]]], fmt: str) -> None:
    width = 0.8 / len(series)
    for i, (label, color, values) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        bars = ax.bar(xs, values, width * 0.92, color=color, label=label, edgecolor="white", linewidth=1)
        ax.bar_label(bars, labels=[fmt.format(v).replace(".", ",") for v in values], padding=2, fontsize=8, color=TEXT)
    ax.set_xticks(range(len(groups)), groups)
    ax.margins(y=0.15)


def legend(fig, handles_from) -> None:
    handles, labels = handles_from.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.995))


def main_cer(out: Path) -> None:
    main, scan = load("main_comparison"), load("scan_results")
    systems = [("OCR gốc", GRAY, "OCR", "verbatim"), ("ByT5-base fine-tune", BLUE, "S2S-B", "guard"),
               ("Qwen3.5-0.8B fine-tune", ORANGE, "LLM-0.8", "guard")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    panels = [("Nhiễu nặng", main, "pooled", "heavy"), ("Nhiễu nhẹ", main, "pooled", "light"),
              ("Ảnh scan thật", scan, "scan", "scan")]
    for ax, (title, rows, split, noise) in zip(axes, panels):
        series = [(label, color, [100 * pick(rows, system=s, variant=v, split=split, lang=lang, noise=noise,
                                              metric="cer") for lang in ("vi", "en")])
                  for label, color, s, v in systems]
        grouped(ax, ["Tiếng Việt", "Tiếng Anh"], series, "{:.2f}")
        style(ax, "CER (%)")
        ax.set_title(title, fontsize=10, color=TEXT)
    legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "report_main_cer.png", dpi=200)
    plt.close(fig)


def diacritics(out: Path) -> None:
    rows = load("diacritics")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    series = [("OCR gốc", GRAY, [100 * pick(rows, system="S2S-B", variant="guard", split="pooled", lang="vi",
                                             noise=n, metric="der_fixed_src") for n in ("heavy", "light")])]
    for label, color, system in (("ByT5-base fine-tune", BLUE, "S2S-B"), ("Qwen3.5-0.8B fine-tune", ORANGE, "LLM-0.8")):
        series.append((label, color, [100 * pick(rows, system=system, variant="guard", split="pooled", lang="vi",
                                                 noise=n, metric="der_fixed") for n in ("heavy", "light")]))
    grouped(ax, ["Nhiễu nặng", "Nhiễu nhẹ"], series, "{:.2f}")
    style(ax, "Tỷ lệ lỗi dấu (%)")
    legend(fig, ax)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "report_diacritics.png", dpi=200)
    plt.close(fig)


def dsc(out: Path) -> None:
    rows = load("dsc_arms")
    arms = [("ByT5-small", GRAY, "A0"), ("+ tích chập tĩnh", AQUA, "A1"), ("+ DSC", BLUE, "A2")]
    cells = [("VI nặng", "vi", "heavy"), ("EN nặng", "en", "heavy")]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    series = [(label, color, [100 * pick(rows, system=s, variant="guard", split="pooled", lang=lang, noise=noise,
                                          metric="cer") for _, lang, noise in cells]) for label, color, s in arms]
    grouped(ax, [c[0] for c in cells], series, "{:.2f}")
    style(ax, "CER (%)")
    legend(fig, ax)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / "report_dsc.png", dpi=200)
    plt.close(fig)


def grammar(out: Path) -> None:
    rows = load("grammar_fingram")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    panels = [("Tiếng Anh (ERRANT F0.5)", "en", "errant:f0.5", "ZS-COEDIT-LARGE", "CoEdIT-large chưa fine-tune"),
              ("Tiếng Việt (M2 F0.5)", "vi", "m2:f0.5", "ZS-BMD1905", "BARTpho chưa fine-tune")]
    for ax, (title, lang, metric, other, other_label) in zip(axes, panels):
        systems = [("ByT5-base fine-tune", BLUE, "GR-S2S"), (other_label, AQUA, other),
                   ("Qwen3.5-2B chưa fine-tune", ORANGE, "ZS-QWEN3.5-2B-GRAMMAR")]
        values = [pick(rows, system=s, split="fingram_test", lang=lang, noise="overall", metric=metric)
                  for _, _, s in systems]
        bars = ax.bar(range(3), values, 0.6, color=[c for _, c, _ in systems], edgecolor="white", linewidth=1)
        ax.bar_label(bars, labels=[f"{v:.2f}".replace(".", ",") for v in values], padding=2, fontsize=8, color=TEXT)
        ax.set_xticks(range(3), [label.replace(" chưa fine-tune", "\nchưa\u00a0fine-tune").replace(" fine-tune", "\nfine-tune")
                                 for label, _, _ in systems])
        ax.set_ylim(0, 0.75)
        style(ax, "F0.5")
        ax.set_title(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "report_grammar.png", dpi=200)
    plt.close(fig)


def learning_curve(out: Path) -> None:
    rows = [r for r in load("rq3b_learning_curve") if r["variant"] == "raw" and r["training_syllables"]]
    points = sorted((int(r["training_syllables"]) / 1e6, 100 * float(r["estimate"]))
                    for r in rows if r["metric"] == "exact_line_rate")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
    for x, y in points:
        ax.annotate(f"{y:.1f}%".replace(".", ","), (x, y), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(xs, [f"{x:g}".replace(".", ",") for x in xs])
    ax.set_xlabel("Lượng dữ liệu huấn luyện (triệu âm tiết)", color=MUTED, fontsize=9)
    ax.set_ylim(0, 100)
    style(ax, "Dòng khôi phục dấu đúng hoàn toàn (%)")
    fig.tight_layout()
    fig.savefig(out / "report_diacritic_restoration.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Vẽ các biểu đồ gọn cho báo cáo từ bảng phân tích trong results/v2/analysis')
    parser.add_argument("--analysis", type=Path, default=ROOT / "results/v2/analysis")
    parser.add_argument("--out", type=Path, default=ROOT / "results/v2/figures")
    args = parser.parse_args()
    global ANALYSIS
    ANALYSIS = args.analysis
    args.out.mkdir(parents=True, exist_ok=True)
    main_cer(args.out)
    diacritics(args.out)
    dsc(args.out)
    grammar(args.out)
    learning_curve(args.out)
    print(f"Đã ghi 5 biểu đồ vào {args.out}")


if __name__ == "__main__":
    main()
