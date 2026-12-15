"""Unit tests cho src/recompute_v2.py: chấm lại lệnh test chính thức và so với chỉ số đã lưu."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import recompute_v2  # noqa: E402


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


class TestRewrite(unittest.TestCase):
    def test_paths_become_repo_relative_and_outputs_move(self) -> None:
        command = ["-X", "utf8", "src/evaluate_v2.py", "--split", "scan",
                   "--pred", r"F:\old\results\v2\evaluation\test\scan\a.jsonl",
                   "--metrics_dir", r"F:\old\results\v2\metrics\selected", "--summary", "/x/summary.csv"]
        out = Path("tmp-out")
        args = recompute_v2.rewrite(command, out)
        self.assertEqual(args[:5], ["-X", "utf8", "src/evaluate_v2.py", "--split", "scan"])
        self.assertEqual(Path(args[6]), ROOT / "results/v2/evaluation/test/scan/a.jsonl")
        self.assertEqual(args[args.index("--metrics_dir") + 1], str(out / "metrics"))
        self.assertEqual(args[args.index("--summary") + 1], str(out / "summary.csv"))
        self.assertEqual(args[args.index("--access_log") + 1], str(out / "access.log"))

    def test_plain_arguments_are_kept(self) -> None:
        self.assertEqual(recompute_v2.portable("guard"), "guard")
        self.assertEqual(recompute_v2.portable("results/v2/guards/s2s-b.json"), "results/v2/guards/s2s-b.json")

    def test_gec_output_stays_in_temporary_metrics(self) -> None:
        out = Path("tmp-out")
        args = recompute_v2.rewrite(["src/gec_eval.py", "--out",
                                     r"F:\old\results\v2\metrics\selected\vi.gec.json"], out)
        self.assertEqual(Path(args[args.index("--out") + 1]), out / "metrics/vi.gec.json")

    def test_l1_uses_current_ids_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "test/l1/gr-s2s-s1-l1_vi_gram.jsonl"
            current = original.parents[1] / "l1_current" / original.name
            command = ["--split", "l1", "--pred", str(original)]
            self.assertEqual(Path(recompute_v2.rewrite(command, Path(tmp))[3]), original)
            current.parent.mkdir(parents=True)
            current.touch()
            self.assertEqual(Path(recompute_v2.rewrite(command, Path(tmp))[3]), current)


class TestCompare(unittest.TestCase):
    def test_gec_scores_are_compared(self) -> None:
        saved = {"overall": {"primary": {"value": 0.5}}, "by_origin": {"a": {"items": 2}}}
        fresh = {"overall": {"primary": {"value": 0.4}}, "by_origin": {"a": {"items": 1}}}
        self.assertEqual(recompute_v2.compare(saved, saved, "vi.gec.json"), [])
        self.assertEqual(len(recompute_v2.compare(saved, fresh, "vi.gec.json")), 2)

    def test_reports_changed_values_per_variant(self) -> None:
        saved = {"metrics": {"cer": 0.1}, "variants": {"guard": {"metrics": {"cer": 0.2}}}}
        self.assertEqual(recompute_v2.compare(saved, saved, "run"), [])
        fresh = {"metrics": {"cer": 0.1}, "variants": {"guard": {"metrics": {"cer": 0.25}}}}
        errors = recompute_v2.compare(saved, fresh, "run")
        self.assertEqual(len(errors), 1)
        self.assertIn("[guard] cer", errors[0])


class TestMain(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_selections(self, commands: list[list[str]]) -> Path:
        path = self.tmp / "selections.json"
        path.write_text(json.dumps({"official_test_commands": commands}), encoding="utf-8")
        return path

    def test_no_matching_command_fails(self) -> None:
        path = self.write_selections([["src/evaluate_v2.py", "--pred", "a.jsonl"]])
        code, _, err = run(["--selections", str(path), "--match", "khong-co"])
        self.assertEqual(code, 1)
        self.assertIn("Không có lệnh", err)

    def test_missing_predictions_fail_instead_of_passing(self) -> None:
        missing = str(self.tmp / "results/v2/evaluation/test/x.jsonl")
        path = self.write_selections([["src/evaluate_v2.py", "--pred", missing]])
        code, _, err = run(["--selections", str(path)])
        self.assertEqual(code, 1)
        self.assertIn("download_data.py --predictions", err)

    def test_success_without_metrics_fails(self) -> None:
        path = self.write_selections([["src/evaluate_v2.py", "--pred", "a.jsonl"]])
        with patch.object(recompute_v2.subprocess, "run") as process:
            process.return_value.returncode = 0
            code, _, err = run(["--selections", str(path)])
        self.assertEqual(code, 1)
        self.assertIn("không tạo", err)


if __name__ == "__main__":
    unittest.main()
