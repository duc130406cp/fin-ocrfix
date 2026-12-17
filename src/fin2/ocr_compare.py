"""Paired comparison of OCR engines on a saved prediction file, clustered by company.

Lines from the same report are not independent, so the CER difference between two engines
is tested with the cluster sign-flip test and a CR1 interval from stats_v2.
"""

from __future__ import annotations

import argparse
import json
import sys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import metrics  # noqa: E402
import stats_v2  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402


LINE_ID = re.compile(r"^scan_([A-Z0-9]+)_(vi|en)_p\d+_l\d+$")


def company(line_id: str) -> str:
    match = LINE_ID.match(line_id)
    if not match:
        raise ValueError(f"unexpected line id: {line_id}")
    return match.group(1)


def compare(rows: list[dict], preds_a: list[str], preds_b: list[str]) -> dict:
    """CER(a) - CER(b) on the same lines; negative means engine a makes fewer errors."""
    if not len(rows) == len(preds_a) == len(preds_b):
        raise ValueError("rows and predictions differ in length")
    targets = [metrics.normalize_text(row["target"]) for row in rows]
    errors_a = [Levenshtein.distance(metrics.normalize_text(p), t) for p, t in zip(preds_a, targets)]
    errors_b = [Levenshtein.distance(metrics.normalize_text(p), t) for p, t in zip(preds_b, targets)]
    clusters = [company(row["id"]) for row in rows]
    delta, lengths = stats_v2.paired_cluster_totals(errors_a, errors_b, [len(t) for t in targets], clusters)
    interval = stats_v2.cr1_interval(delta, lengths)
    test = stats_v2.sign_flip_test(delta, lengths)
    return {"delta_cer": round(interval.estimate, 4), "ci95": [round(interval.low, 4), round(interval.high, 4)],
            "p_sign_flip": round(test.p_two_sided, 4), "min_attainable_p": round(test.min_p, 4),
            "clusters": int(len(lengths)), "lines": len(rows), "line_errors": [sum(errors_a), sum(errors_b)]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds", default=str(ROOT / "results/v3/ocr_preds_scan_eval_vi.json"))
    parser.add_argument("--reference", default="pp-ocrv5+vietocr")
    parser.add_argument("--mode", default="page")
    parser.add_argument("--out", default=str(ROOT / "results/v3/ocr_compare_scan_eval_vi.json"))
    args = parser.parse_args(argv)
    data = json.loads(Path(args.preds).read_text(encoding="utf-8"))
    engines = data["predictions"][args.mode]
    report = {"preds": Path(args.preds).name, "mode": args.mode, "reference": args.reference,
              "sign": "delta_cer = CER(engine) - CER(reference)", "engines": {}}
    for engine, preds in engines.items():
        if engine != args.reference:
            report["engines"][engine] = compare(data["rows"], preds, engines[args.reference])
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["engines"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
