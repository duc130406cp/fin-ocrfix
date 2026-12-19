# Choose the rule baseline settings on the validation set only (CER pooled over light and heavy noise)

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import metrics_v2  # noqa: E402

from fin2.rule_postocr import Lexicon, RuleConfig, correct_lines  # noqa: E402

GRID = {
    "min_count": (2, 3, 5),
    "min_share": (0.6, 0.8),
    "levenshtein": (False, True),
    "min_len_edit": (3, 5),
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def tune(lang: str, val: Path, train: Path) -> dict:
    rows = read_jsonl(val)
    sources, targets = [r["source"] for r in rows], [r["target"] for r in rows]
    lexicon = Lexicon.from_jsonl(train, lang)
    trials = []
    for values in itertools.product(*GRID.values()):
        cfg = RuleConfig(**dict(zip(GRID, values)))
        if not cfg.levenshtein and cfg.min_len_edit != GRID["min_len_edit"][0]:
            continue
        preds = correct_lines(sources, lexicon, cfg)
        outcome = metrics_v2.line_outcomes(preds, sources, targets)
        trials.append({"config": asdict(cfg), "cer": round(float(outcome["cer"]), 5),
                       "worse_rate": round(float(outcome["worse_rate"]), 4)})
    best = min(trials, key=lambda t: (t["cer"], t["worse_rate"]))
    cer_src = float(metrics_v2.line_outcomes(sources, sources, targets)["cer"])
    return {"lang": lang, "val": str(val.relative_to(ROOT)), "n": len(rows), "cer_source": round(cer_src, 5),
            "best": best, "trials": trials}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Choose the rule baseline settings on the validation set only (CER pooled over light and heavy noise)')
    parser.add_argument("--out", type=Path, default=ROOT / "results/v3/rule_baseline/tuning.json")
    parser.add_argument("--config_out", type=Path, default=ROOT / "results/v3/rule_baseline/config.json")
    args = parser.parse_args(argv)
    report = {lang: tune(lang, ROOT / f"data/v2/val_{lang}.jsonl", ROOT / f"data/v2/train_ocr_mix_{lang}.jsonl")
              for lang in ("vi", "en")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.config_out.write_text(json.dumps({lang: r["best"]["config"] for lang, r in report.items()},
                                          ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for lang, r in report.items():
        print(lang, "source", r["cer_source"], "best", r["best"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
