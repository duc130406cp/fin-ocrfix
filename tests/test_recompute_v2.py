"""Unit tests cho src/recompute_v2.py: tính lại chỉ số v2 từ dự đoán đã commit."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import recompute_v2  # noqa: E402

HAS_RAPIDFUZZ = importlib.util.find_spec("rapidfuzz") is not None

GOLD = [
    {"id": "vi_1_light", "source": "Tổng tài sản ngăn hạn", "target": "Tổng tài sản ngắn hạn"},
    {"id": "vi_2_light", "source": "Doanh thu 1.234.567", "target": "Doanh thu 1.234.567"},
]
PREDS = [
    {"id": "vi_1_light", "prediction": "Tổng tài sản ngắn hạn"},
    {"id": "vi_2_light", "prediction": "Doanh thu 1.234.567"},
]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = recompute_v2.main(argv)
    return code, out.getvalue(), err.getvalue()


class TestSameValue(unittest.TestCase):
    def test_rules(self) -> None:
        self.assertTrue(recompute_v2.same_value(0.1 + 0.2, 0.3))
        self.assertTrue(recompute_v2.same_value(None, float("nan")))
        self.assertTrue(recompute_v2.same_value(float("nan"), None))
        self.assertTrue(recompute_v2.same_value([1, 0.5], (1, 0.5)))
        self.assertFalse(recompute_v2.same_value(0.3, 0.31))
        self.assertFalse(recompute_v2.same_value(None, 0.0))
        self.assertFalse(recompute_v2.same_value([1], [1, 2]))


class TestRecompute(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pred_dir = self.tmp / "predictions"
        self.metrics_dir = self.tmp / "metrics"
        self.argv = ["--pred_dir", str(self.pred_dir), "--metrics_dir", str(self.metrics_dir)]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_nothing_to_do(self) -> None:
        code, out, _ = run(self.argv)
        self.assertEqual(code, 0)
        self.assertIn("không có gì", out)
        self.pred_dir.mkdir()
        self.assertEqual(run(self.argv)[0], 0)

    @unittest.skipUnless(HAS_RAPIDFUZZ, "cần rapidfuzz")
    def test_match_and_mismatch(self) -> None:
        import metrics_v2

        gold = self.tmp / "vi_test.jsonl"
        write_jsonl(gold, GOLD)
        write_jsonl(self.pred_dir / "s2s-b_vi_light.jsonl", PREDS)
        fresh = metrics_v2.compute_v2(
            [p["prediction"] for p in PREDS],
            [g["source"] for g in GOLD],
            [g["target"] for g in GOLD],
            "vi",
        )
        stored = {k: v for k, v in fresh.items() if isinstance(v, (int, float))}
        record = {"gold_file": str(gold), "lang": "vi", "metrics": stored}
        metrics_path = self.metrics_dir / "s2s-b_vi_light.json"
        metrics_path.parent.mkdir(parents=True)
        metrics_path.write_text(json.dumps(record), encoding="utf-8")

        code, out, err = run(self.argv)
        self.assertEqual(code, 0, err)
        self.assertIn("Verified 1 v2 runs", out)

        record["metrics"]["n_lines"] = 3
        metrics_path.write_text(json.dumps(record), encoding="utf-8")
        code, _, err = run(self.argv)
        self.assertEqual(code, 1)
        self.assertIn("n_lines", err)

    @unittest.skipUnless(HAS_RAPIDFUZZ, "cần rapidfuzz")
    def test_terms_file_and_list_metrics(self) -> None:
        import metrics
        import metrics_v2

        gold = self.tmp / "vi_test.jsonl"
        write_jsonl(gold, GOLD)
        write_jsonl(self.pred_dir / "llm-0.8_vi_light.jsonl", PREDS)
        fresh = metrics_v2.compute_v2(
            [p["prediction"] for p in PREDS],
            [g["source"] for g in GOLD],
            [g["target"] for g in GOLD],
            "vi",
            metrics.load_terms(ROOT / "data" / "terms.csv"),
        )
        record = {
            "gold_file": str(gold),
            "lang": "vi",
            "terms_file": "data/terms.csv",
            "metrics": json.loads(json.dumps(fresh)),
        }
        metrics_path = self.metrics_dir / "llm-0.8_vi_light.json"
        metrics_path.parent.mkdir(parents=True)
        metrics_path.write_text(json.dumps(record), encoding="utf-8")
        code, _, err = run(self.argv)
        self.assertEqual(code, 0, err)

        del record["terms_file"]
        metrics_path.write_text(json.dumps(record), encoding="utf-8")
        code, _, err = run(self.argv)
        self.assertEqual(code, 1)
        self.assertIn("term_", err)

    def test_unknown_id(self) -> None:
        gold = self.tmp / "vi_test.jsonl"
        write_jsonl(gold, GOLD)
        write_jsonl(self.pred_dir / "s2s-b_vi_light.jsonl", [{"id": "vi_9_light", "prediction": ""}])
        record = {"gold_file": str(gold), "lang": "vi", "metrics": {}}
        self.metrics_dir.mkdir()
        (self.metrics_dir / "s2s-b_vi_light.json").write_text(json.dumps(record), "utf-8")
        code, _, err = run(self.argv)
        self.assertEqual(code, 1)
        self.assertIn("1 id không có", err)

    def test_missing_metrics_file(self) -> None:
        write_jsonl(self.pred_dir / "s2s-b_vi_light.jsonl", PREDS)
        code, _, err = run(self.argv)
        self.assertEqual(code, 1)
        self.assertIn("thiếu file chỉ số", err)


if __name__ == "__main__":
    unittest.main()
