"""Recompute the frozen v1 summary from committed predictions."""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate  # noqa: E402
import metrics  # noqa: E402


class TestV1Summary(unittest.TestCase):
    def test_summary_matches_predictions(self) -> None:
        data_dir = ROOT / "data"
        pred_dir = ROOT / "results" / "predictions"
        terms = metrics.load_terms(data_dir / "terms.csv")
        with (ROOT / "results" / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            official_rows = list(csv.DictReader(stream))
        official = {(row["model"], row["lang"], row["noise"]): row for row in official_rows}
        self.assertTrue(official_rows)
        self.assertEqual(len(official), len(official_rows))

        files = sorted(pred_dir.glob("*.jsonl"))
        keys = []
        for path in files:
            with self.subTest(prediction=path.name):
                name = evaluate.parse_pred_filename(path)
                key = (name.model, name.lang, name.noise)
                keys.append(key)
                record = evaluate.evaluate_file(
                    path, terms_by_lang=terms, data_dir=data_dir, log_dir=pred_dir.parent / "logs"
                )
                # Match the original exact comparison after summary_row formats the values.
                self.assertEqual(evaluate.summary_row(record, path), official.get(key))
        self.assertCountEqual(keys, official)


if __name__ == "__main__":
    unittest.main()
