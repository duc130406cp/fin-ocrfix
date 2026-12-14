"""v2 · Tính lại chỉ số từ dự đoán v2 đã commit và so với file chỉ số đã lưu (job CI).

Mỗi results/v2/predictions/<run>.jsonl (mỗi dòng có id, prediction) đi với
results/v2/metrics/<run>.json gồm gold_file, lang, metrics (khóa của metrics_v2.compute_v2) và
terms_file nếu có. Chưa có dự đoán v2 thì thoát 0 mà không làm gì.

    python -X utf8 src/recompute_v2.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2paths import RESULTS_V2  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def same_value(stored: Any, fresh: Any) -> bool:
    if isinstance(stored, list) and isinstance(fresh, (list, tuple)):
        return len(stored) == len(fresh) and all(map(same_value, stored, fresh))
    if stored is None or (isinstance(stored, float) and math.isnan(stored)):
        return fresh is None or (isinstance(fresh, float) and math.isnan(fresh))
    if isinstance(stored, (int, float)) and isinstance(fresh, (int, float)):
        return math.isclose(stored, fresh, rel_tol=1e-9, abs_tol=1e-12)
    return stored == fresh


def recompute_run(pred_path: Path, metrics_path: Path) -> list[str]:
    """Danh sách lỗi (rỗng nếu chỉ số tính lại khớp file đã lưu)."""
    if not metrics_path.is_file():
        return [f"{pred_path.name}: thiếu file chỉ số {metrics_path}"]
    import metrics
    import metrics_v2

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    gold = {row["id"]: row for row in read_jsonl(ROOT / saved["gold_file"])}
    preds = read_jsonl(pred_path)
    missing = [row["id"] for row in preds if row["id"] not in gold]
    if missing:
        return [f"{pred_path.name}: {len(missing)} id không có trong {saved['gold_file']}"]
    terms = metrics.load_terms(ROOT / saved["terms_file"]) if saved.get("terms_file") else None
    fresh = metrics_v2.compute_v2(
        [row["prediction"] for row in preds],
        [gold[row["id"]]["source"] for row in preds],
        [gold[row["id"]]["target"] for row in preds],
        saved["lang"],
        terms,
    )
    return [
        f"{pred_path.name}: {key} đã lưu {value!r}, tính lại {fresh.get(key)!r}"
        for key, value in saved["metrics"].items()
        if key not in fresh or not same_value(value, fresh[key])
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred_dir", type=Path, default=RESULTS_V2 / "predictions")
    parser.add_argument("--metrics_dir", type=Path, default=RESULTS_V2 / "metrics")
    args = parser.parse_args(argv)

    pred_files = sorted(args.pred_dir.glob("*.jsonl")) if args.pred_dir.is_dir() else []
    if not pred_files:
        print(f"Chưa có dự đoán v2 trong {args.pred_dir}; không có gì để tính lại.")
        return 0
    errors: list[str] = []
    for path in pred_files:
        errors += recompute_run(path, args.metrics_dir / f"{path.stem}.json")
    for line in errors:
        print(line, file=sys.stderr)
    if errors:
        return 1
    print(f"Verified {len(pred_files)} v2 runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
