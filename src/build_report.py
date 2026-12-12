"""Generate report tables from verified benchmark and extended-analysis artifacts."""

from __future__ import annotations

import csv
import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {
    "baseline": "OCR gốc",
    "vietnamese-correction-v2": "BARTpho-v2",
    "vn-spell-correction-small": "VN-Spell-Small",
    "coedit-large": "CoEdIT",
    "qwen3.5-2b-basic": "Qwen basic",
    "qwen3.5-2b-strict": "Qwen strict",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def escape(value: str) -> str:
    return "".join(
        {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#"}.get(char, char) for char in value
    )


def table(headers: list[str], rows: list[list[str]]) -> str:
    columns = "l" + "r" * (len(headers) - 1)
    lines = [
        r"\begin{center}\small",
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(escape(value) for value in row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    return "\n".join(lines) + "\n"


def generate(root: Path = ROOT) -> None:
    out = root / "report/generated"
    out.mkdir(parents=True, exist_ok=True)
    summary = read_csv(root / "results/summary.csv")
    for lang in ("vi", "en"):
        rows = [
            [
                MODEL_NAMES[r["model"]],
                r["noise"],
                *[
                    f"{float(r[key]):.2f}"
                    for key in (
                        "cer_pct",
                        "wer_pct",
                        "worse_rate_pct",
                        "clean_corrupted_rate_pct",
                        "number_preservation_pct",
                    )
                ],
            ]
            for r in summary
            if r["lang"] == lang
        ]
        (out / f"results_{lang}.tex").write_text(
            table(["Mô hình", "Nhiễu", "CER", "WER", "Worse", "CleanBad", "NumPres"], rows),
            encoding="utf-8",
        )
    behavior = read_csv(root / "results/extended/behavior.csv")
    selected = {
        ("vn-spell-correction-small", "vi", "light"),
        ("vietnamese-correction-v2", "vi", "light"),
        ("qwen3.5-2b-basic", "vi", "light"),
        ("coedit-large", "en", "light"),
        ("qwen3.5-2b-basic", "en", "light"),
        ("vn-spell-correction-small", "vi", "heavy"),
        ("qwen3.5-2b-basic", "vi", "heavy"),
    }
    rows = [
        [
            f"{MODEL_NAMES[r['model']]} / {r['lang']} {r['noise']}",
            f"{r['dirty_exact_fixed']}/{r['n_dirty']}",
            f"{r['clean_corrupted']}/{r['n_clean']}",
        ]
        for r in behavior
        if (r["model"], r["lang"], r["noise"]) in selected
    ]
    (out / "behavior.tex").write_text(
        table(["Cấu hình", "Sửa khớp/OCR sai", "Làm hỏng/OCR đúng"], rows), encoding="utf-8"
    )
    uncertainty = read_csv(root / "results/extended/uncertainty.csv")
    rows = [
        [
            f"{MODEL_NAMES[r['model']]} / {r['lang']} {r['noise']}",
            r["metric"],
            f"{float(r['delta_pp']):+.3f}",
            f"[{float(r['low95_pp']):+.3f}; {float(r['high95_pp']):+.3f}]",
        ]
        for r in uncertainty
        if r["noise"] == "heavy" and r["model"] in ("vn-spell-correction-small", "qwen3.5-2b-basic")
    ]
    (out / "uncertainty.tex").write_text(
        table(["Cấu hình", "Metric", r"Delta (điểm \%)", r"Khoảng 95\%"], rows), encoding="utf-8"
    )
    policy = read_csv(root / "results/extended/conservative_policy.csv")
    rows = [
        [
            f"{MODEL_NAMES[r['model']]} / {r['lang']} {r['noise']}",
            *[
                f"{float(r[key]):.2f}"
                for key in ("edit_coverage_pct", "cer_pct", "wer_pct", "clean_bad_pct")
            ],
        ]
        for r in policy
        if r["model"] == "qwen3.5-2b-basic"
    ]
    (out / "policy.tex").write_text(
        table(["Cấu hình + bộ lọc", "Coverage", "CER", "WER", "CleanBad"], rows), encoding="utf-8"
    )
    print(f"Generated report tables in {out}")


def compile_pdfs(root: Path = ROOT) -> None:
    directory = root / "report"
    commands = [
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["bibtex", "main"],
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "slides.tex"],
        ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "slides.tex"],
    ]
    for command in commands:
        if shutil.which(command[0]) is None:
            raise FileNotFoundError(f"Install a TeX distribution with {command[0]}.")
        completed = subprocess.run(
            command,
            cwd=directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode:
            raise RuntimeError(f"{' '.join(command)} failed:\n{completed.stdout[-3000:]}")
    print("Compiled report/main.pdf and report/slides.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    generate()
    if args.compile:
        compile_pdfs()
