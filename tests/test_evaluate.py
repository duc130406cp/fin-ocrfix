"""Unit tests cho src/evaluate.py (R5): chấm predictions, ghi metrics/*.json và summary.csv.

Mọi file đều nằm trong thư mục tạm; không đọc/ghi results/ thật.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate  # noqa: E402
import metrics  # noqa: E402

T1 = "Doanh thu 1.250 tỷ VND"
T2 = "Lợi nhuận sau thuế tăng mạnh"

GOLD_VI = [
    {"id": "vi_a_light", "lang": "vi", "split": "test", "noise": "light", "has_number": True,
     "source": "Doanh thu 1.25O tỷ VND", "target": T1, "error_types": ["SO"]},
    {"id": "vi_b_light", "lang": "vi", "split": "test", "noise": "light", "has_number": False,
     "source": T2, "target": T2, "error_types": []},  # dòng sạch
    {"id": "vi_a_heavy", "lang": "vi", "split": "test", "noise": "heavy", "has_number": True,
     "source": "Doanh thu l.25O ty VND", "target": T1, "error_types": []},
    {"id": "vi_b_heavy", "lang": "vi", "split": "test", "noise": "heavy", "has_number": False,
     "source": "Loi nhuan sau thue tang manh", "target": T2, "error_types": []},
]

GOLD_EN = [
    {"id": "en_a_light", "lang": "en", "split": "test", "noise": "light", "has_number": False,
     "source": "Net revenue increased", "target": "Net revenue increased", "error_types": []},
    {"id": "en_b_light", "lang": "en", "split": "test", "noise": "light", "has_number": False,
     "source": "Gross proflt fell", "target": "Gross profit fell", "error_types": []},
]

TERMS_CSV = (
    "term,lang,group\n"
    "lợi nhuận sau thuế,vi,chỉ tiêu\n"
    "VND,vi,đơn vị\n"
    "net revenue,en,chỉ tiêu\n"
    "gross profit,en,chỉ tiêu\n"
)

EXPECTED_JSON_KEYS = {
    "model", "checkpoint", "prompt_variant", "lang", "noise", "n_lines",
    "pred_file", "gold_file", "gold_sha256", "metrics", "counts",
}
EXPECTED_METRIC_KEYS = {
    "cer", "wer", "cer_source", "wer_source", "cer_improvement", "worse_rate",
    "clean_corrupted_rate", "number_preservation", "term_preservation", "diacritic_error_rate",
    "fix_DAU", "fix_KT", "fix_SO", "fix_TACH", "fix_MAT",
}
EXPECTED_COUNT_KEYS = {
    "n_clean_lines", "n_number_lines", "broken_valid_numbers", "n_term_occurrences",
    "n_diacritic_pairs", "n_DAU", "n_KT", "n_SO", "n_TACH", "n_MAT",
}
EXPECTED_SUMMARY_HEADER = [
    "model", "checkpoint", "prompt_variant", "lang", "noise", "n_lines",
    "cer_pct", "wer_pct", "cer_source_pct", "wer_source_pct", "cer_improvement_pct",
    "worse_rate_pct", "clean_corrupted_rate_pct", "n_clean_lines",
    "number_preservation_pct", "n_number_lines", "broken_valid_numbers",
    "term_preservation_pct", "n_term_occurrences",
    "diacritic_error_rate_pct", "n_diacritic_pairs",
    "fix_DAU_pct", "fix_KT_pct", "fix_SO_pct", "fix_TACH_pct", "fix_MAT_pct",
    "n_DAU", "n_KT", "n_SO", "n_TACH", "n_MAT",
]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def pred_rows(gold: list[dict], noise: str, use_target: bool) -> list[dict]:
    return [
        {"id": r["id"], "source": r["source"], "prediction": r["target"] if use_target else r["source"]}
        for r in gold
        if r["noise"] == noise
    ]


def read_summary(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


class EvaluateTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="test_evaluate_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data_dir = self.tmp / "data"
        self.pred_dir = self.tmp / "results" / "predictions"
        self.log_dir = self.tmp / "results" / "logs"
        self.metrics_dir = self.tmp / "results" / "metrics"
        self.summary = self.tmp / "results" / "summary.csv"
        self.terms_path = self.data_dir / "terms.csv"

        write_jsonl(self.data_dir / "vi_test.jsonl", GOLD_VI)
        write_jsonl(self.data_dir / "en_test.jsonl", GOLD_EN)
        self.terms_path.write_text(TERMS_CSV, encoding="utf-8")
        self.terms_by_lang = metrics.load_terms(self.terms_path)

        # Mô hình sửa đúng hết trên VI light, có meta của R4.
        self.light_pred = self.pred_dir / "mymodel-basic_vi_light.jsonl"
        write_jsonl(self.light_pred, pred_rows(GOLD_VI, "light", use_target=True))
        self.log_dir.mkdir(parents=True)
        (self.log_dir / "mymodel-basic_vi_light.meta.json").write_text(
            json.dumps({"model_id": "Org/MyModel", "prompt_variant": "basic", "elapsed_sec": 1.5}),
            encoding="utf-8",
        )
        # Baseline "không sửa" trên VI heavy, không có meta.
        self.heavy_baseline = self.pred_dir / "baseline_vi_heavy.jsonl"
        write_jsonl(self.heavy_baseline, pred_rows(GOLD_VI, "heavy", use_target=False))

    def common_args(self) -> list[str]:
        return [
            "--data_dir", str(self.data_dir),
            "--terms", str(self.terms_path),
            "--log_dir", str(self.log_dir),
            "--metrics_dir", str(self.metrics_dir),
            "--summary", str(self.summary),
        ]

    def run_main(self, *args: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = evaluate.main([*args, *self.common_args()])
        return code, out.getvalue(), err.getvalue()

    def evaluate_one(self, path: Path) -> dict:
        return evaluate.evaluate_file(
            path, terms_by_lang=self.terms_by_lang, data_dir=self.data_dir, log_dir=self.log_dir
        )

    def load_json(self, stem: str) -> dict:
        return json.loads((self.metrics_dir / f"{stem}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------
# 1. File json & summary.csv
# ------------------------------------------------------------------------------
class Test01Outputs(EvaluateTestBase):
    def test_json_keys_and_ratio_values(self) -> None:
        code, _, err = self.run_main("--pred", str(self.light_pred))
        self.assertEqual(code, 0, err)
        rec = self.load_json("mymodel-basic_vi_light")

        self.assertEqual(set(rec), EXPECTED_JSON_KEYS)
        self.assertEqual(set(rec["metrics"]), EXPECTED_METRIC_KEYS)
        self.assertEqual(set(rec["counts"]), EXPECTED_COUNT_KEYS)
        self.assertEqual(
            (rec["model"], rec["checkpoint"], rec["prompt_variant"], rec["lang"], rec["noise"]),
            ("mymodel-basic", "Org/MyModel", "basic", "vi", "light"),
        )
        self.assertEqual(rec["n_lines"], 2)  # chỉ các dòng light của gold
        self.assertEqual(len(rec["gold_sha256"]), 64)

        m, c = rec["metrics"], rec["counts"]
        # Thang tỷ lệ [0, 1] trong json.
        self.assertAlmostEqual(m["cer"], 0.0)
        self.assertAlmostEqual(m["cer_source"], 1 / (len(T1) + len(T2)))
        self.assertAlmostEqual(m["wer_source"], 1 / 11)
        self.assertAlmostEqual(m["cer_improvement"], 1.0)
        self.assertAlmostEqual(m["worse_rate"], 0.0)
        self.assertAlmostEqual(m["clean_corrupted_rate"], 0.0)
        self.assertAlmostEqual(m["number_preservation"], 1.0)
        self.assertAlmostEqual(m["term_preservation"], 1.0)
        self.assertAlmostEqual(m["diacritic_error_rate"], 0.0)
        self.assertAlmostEqual(m["fix_SO"], 1.0)
        self.assertIsNone(m["fix_KT"])  # NaN -> null
        self.assertEqual(
            c,
            {"n_clean_lines": 1, "n_number_lines": 1, "broken_valid_numbers": 0,
             "n_term_occurrences": 2, "n_diacritic_pairs": 10,
             "n_DAU": 0, "n_KT": 0, "n_SO": 1, "n_TACH": 0, "n_MAT": 0},
        )
        self.assertNotIn("NaN", (self.metrics_dir / "mymodel-basic_vi_light.json").read_text("utf-8"))

    def test_summary_columns_and_percent_scale(self) -> None:
        code, _, err = self.run_main("--pred", str(self.light_pred))
        self.assertEqual(code, 0, err)
        header, rows = read_summary(self.summary)
        self.assertEqual(header, EXPECTED_SUMMARY_HEADER)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["checkpoint"], "Org/MyModel")
        self.assertEqual(row["n_lines"], "2")
        self.assertEqual(row["cer_pct"], "0.0000")
        self.assertEqual(row["cer_source_pct"], f"{round(100 / (len(T1) + len(T2)), 4):.4f}")
        self.assertEqual(row["cer_improvement_pct"], "100.0000")
        self.assertEqual(row["number_preservation_pct"], "100.0000")
        self.assertEqual(row["term_preservation_pct"], "100.0000")
        self.assertEqual(row["fix_SO_pct"], "100.0000")
        self.assertEqual(row["fix_KT_pct"], "")  # NaN -> ô trống
        self.assertEqual(row["n_KT"], "0")
        self.assertEqual(row["n_diacritic_pairs"], "10")

    def test_summary_rebuilt_from_all_json_sorted(self) -> None:
        self.assertEqual(self.run_main("--pred", str(self.light_pred))[0], 0)
        self.assertEqual(self.run_main("--pred", str(self.heavy_baseline))[0], 0)
        _, rows = read_summary(self.summary)
        self.assertEqual(
            [(r["model"], r["lang"], r["noise"]) for r in rows],
            [("baseline", "vi", "heavy"), ("mymodel-basic", "vi", "light")],
        )

    def test_english_has_no_diacritic_metric(self) -> None:
        pred = self.pred_dir / "baseline_en_light.jsonl"
        write_jsonl(pred, pred_rows(GOLD_EN, "light", use_target=False))
        code, _, err = self.run_main("--pred", str(pred), "--gold", str(self.data_dir / "en_test.jsonl"))
        self.assertEqual(code, 0, err)
        rec = self.load_json("baseline_en_light")
        self.assertIsNone(rec["metrics"]["diacritic_error_rate"])
        self.assertIsNone(rec["counts"]["n_diacritic_pairs"])
        self.assertAlmostEqual(rec["metrics"]["term_preservation"], 0.5)  # "gross profit" bị mất
        _, rows = read_summary(self.summary)
        self.assertEqual(rows[0]["diacritic_error_rate_pct"], "")
        self.assertEqual(rows[0]["n_diacritic_pairs"], "")

    def test_prompt_variant_from_model_suffix_without_meta(self) -> None:
        pred = self.pred_dir / "qwen3.5-2b-strict_vi_light.jsonl"
        write_jsonl(pred, pred_rows(GOLD_VI, "light", use_target=False))
        rec = self.evaluate_one(pred)
        self.assertEqual((rec["checkpoint"], rec["prompt_variant"]), ("", "strict"))


# ------------------------------------------------------------------------------
# 2. Baseline "không sửa"
# ------------------------------------------------------------------------------
class Test02Baseline(EvaluateTestBase):
    def test_prediction_equals_source(self) -> None:
        code, _, err = self.run_main("--pred", str(self.heavy_baseline))
        self.assertEqual(code, 0, err)
        _, rows = read_summary(self.summary)
        row = rows[0]
        self.assertEqual(row["worse_rate_pct"], "0.0000")
        self.assertEqual(row["cer_pct"], row["cer_source_pct"])
        self.assertEqual(row["wer_pct"], row["wer_source_pct"])
        self.assertEqual(row["cer_improvement_pct"], "0.0000")
        self.assertEqual(row["clean_corrupted_rate_pct"], "")  # heavy không có dòng sạch -> NaN
        self.assertEqual((row["checkpoint"], row["prompt_variant"]), ("", ""))
        self.assertGreater(float(row["cer_pct"]), 0.0)


# ------------------------------------------------------------------------------
# 3. Kiểm tra đầu vào: lỗi thì dừng, không ghi gì
# ------------------------------------------------------------------------------
class Test03Validation(EvaluateTestBase):
    def assert_nothing_written(self) -> None:
        self.assertFalse(list(self.metrics_dir.glob("*.json")) if self.metrics_dir.exists() else [])
        self.assertFalse(self.summary.exists())

    def test_missing_id_raises(self) -> None:
        pred = self.pred_dir / "m_vi_light.jsonl"
        write_jsonl(pred, pred_rows(GOLD_VI, "light", use_target=True)[:1])
        with self.assertRaisesRegex(evaluate.EvaluationError, "vi_b_light"):
            self.evaluate_one(pred)
        code, _, err = self.run_main("--pred", str(pred))
        self.assertEqual(code, 1)
        self.assertIn("vi_b_light", err)
        self.assert_nothing_written()

    def test_source_mismatch_raises(self) -> None:
        rows = pred_rows(GOLD_VI, "light", use_target=True)
        rows[1]["source"] = "Lợi nhuận trước thuế tăng mạnh"
        pred = self.pred_dir / "m_vi_light.jsonl"
        write_jsonl(pred, rows)
        with self.assertRaisesRegex(evaluate.EvaluationError, "vi_b_light"):
            self.evaluate_one(pred)

    def test_source_whitespace_and_unicode_form_tolerated(self) -> None:
        rows = pred_rows(GOLD_VI, "light", use_target=True)
        rows[1]["source"] = "  Lợi nhuận   sau thuế tăng mạnh "
        pred = self.pred_dir / "m_vi_light.jsonl"
        write_jsonl(pred, rows)
        self.assertEqual(self.evaluate_one(pred)["n_lines"], 2)

    def test_bad_filename_raises(self) -> None:
        for name in ("m_vi_medium.jsonl", "predictions.jsonl", "m_fr_light.jsonl", "m_vi_light.json"):
            with self.subTest(name=name):
                pred = self.pred_dir / name
                write_jsonl(pred, pred_rows(GOLD_VI, "light", use_target=True))
                with self.assertRaisesRegex(evaluate.EvaluationError, "sai mẫu"):
                    self.evaluate_one(pred)

    def test_prediction_must_be_string(self) -> None:
        rows = pred_rows(GOLD_VI, "light", use_target=True)
        del rows[0]["prediction"]
        pred = self.pred_dir / "m_vi_light.jsonl"
        write_jsonl(pred, rows)
        with self.assertRaisesRegex(evaluate.EvaluationError, "vi_a_light.*prediction"):
            self.evaluate_one(pred)
        rows[0]["prediction"] = None
        write_jsonl(pred, rows)
        with self.assertRaisesRegex(evaluate.EvaluationError, "vi_a_light.*prediction"):
            self.evaluate_one(pred)

    def test_empty_prediction_is_valid(self) -> None:
        rows = pred_rows(GOLD_VI, "light", use_target=True)
        rows[0]["prediction"] = ""
        pred = self.pred_dir / "m_vi_light.jsonl"
        write_jsonl(pred, rows)
        rec = self.evaluate_one(pred)
        self.assertAlmostEqual(rec["metrics"]["worse_rate"], 0.5)

    def test_pred_dir_stops_on_bad_file(self) -> None:
        write_jsonl(self.pred_dir / "broken_vi_light.jsonl", pred_rows(GOLD_VI, "light", True)[:1])
        code, _, err = self.run_main("--pred_dir", str(self.pred_dir))
        self.assertEqual(code, 1)
        self.assertIn("broken_vi_light", err)
        self.assert_nothing_written()


# ------------------------------------------------------------------------------
# 4. --pred_dir & tính tái lập
# ------------------------------------------------------------------------------
class Test04PredDirAndDeterminism(EvaluateTestBase):
    def test_pred_dir_scores_standard_names_only(self) -> None:
        (self.pred_dir / "notes.jsonl").write_text("{}\n", encoding="utf-8")
        code, out, err = self.run_main("--pred_dir", str(self.pred_dir))
        self.assertEqual(code, 0, err)
        self.assertIn("notes.jsonl", err)  # báo bỏ qua, không im lặng
        self.assertEqual(
            sorted(p.name for p in self.metrics_dir.glob("*.json")),
            ["baseline_vi_heavy.json", "mymodel-basic_vi_light.json"],
        )
        self.assertIn("mymodel-basic_vi_light", out)  # có in bảng kết quả

    def test_rerun_is_byte_identical(self) -> None:
        def snapshot() -> dict[str, bytes]:
            self.assertEqual(self.run_main("--pred_dir", str(self.pred_dir))[0], 0)
            files = sorted(self.metrics_dir.glob("*.json")) + [self.summary]
            return {p.name: p.read_bytes() for p in files}

        first = snapshot()
        second = snapshot()
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        self.assertNotIn(b"\r\n", first["summary.csv"])


# ------------------------------------------------------------------------------
# 5. Tích hợp với analyze.py (R3)
# ------------------------------------------------------------------------------
class Test05AnalyzeIntegration(EvaluateTestBase):
    def test_analyze_reads_pct_columns_without_rescaling(self) -> None:
        try:
            import analyze
        except ImportError as exc:  # pragma: no cover
            self.skipTest(f"Không import được analyze: {exc}")
        if not getattr(analyze, "HAS_DATA_STACK", False):
            self.skipTest("Thiếu pandas/matplotlib")

        self.assertEqual(self.run_main("--pred_dir", str(self.pred_dir))[0], 0)
        _, csv_rows = read_summary(self.summary)
        df = analyze.load_and_standardize_summary(self.summary)

        for col in (*analyze.RATE_COLUMNS, "broken_valid_numbers", "prompt_variant"):
            self.assertIn(col, df.columns, col)

        for csv_row in csv_rows:
            key = analyze.canonicalize_model_key(csv_row["model"], csv_row["prompt_variant"])
            match = df[(df["model_key"] == key) & (df["lang"] == "vi") & (df["noise"] == csv_row["noise"])]
            self.assertEqual(len(match), 1, key)
            got = match.iloc[0]
            for canonical in ("cer", "cer_source", "wer", "number_preservation", "term_preservation"):
                self.assertAlmostEqual(
                    float(got[canonical]), float(csv_row[f"{canonical}_pct"]), places=4, msg=canonical
                )
