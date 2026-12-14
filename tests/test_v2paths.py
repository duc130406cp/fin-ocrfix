"""Unit tests cho src/v2paths.py: chặn ghi vào đường dẫn v1."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import v2paths  # noqa: E402

BLOCKED = [
    "results/predictions",
    "results/predictions/new_vi_light.jsonl",
    "results/metrics/new.json",
    "results/summary.csv",
    "results/logs/run.meta.json",
    "results/figures/plot.png",
    "results/extended",
    "results/dev/summary.csv",
    "results/validation/frozen_inputs.json",
    "data/vi_test.jsonl",
    "data/new_train.jsonl",
    "data/dataset.lock.json",
    "data/dataset.v2.json",
    "data/terms.csv",
    "data/sources.csv",
    "data/qa/adjudication.csv",
    "data/samples/week1_day1_2/vi_dev.jsonl",
    "data/pdf/VCB_2024_vi.pdf",
    "prompts/vi_basic.txt",
    "prompts/en_strict.txt",
    "results/v2/../../data/v2/../dataset.postqa.json",
    "data",
    "results",
    ".",
    "results/v2/../summary.csv",
    "data/v2/../en_dev.jsonl",
]

ALLOWED = [
    "results/v2",
    "results/v2/predictions/s2s-b_vi_light.jsonl",
    "results/v2/metrics/s2s-b_vi_light.json",
    "results/v2/test_access.log",
    "data/v2",
    "data/v2/ownership.csv",
    "data/v2/sources_val.csv",
    "results/recheck/extended",
    "docs/eval_protocol_v2.md",
    "report/numbers.tex",
    "prompts/v2/vi_llm.txt",
    "results/summary.csv.v2",
    "results/v2/summary.csv",
]


class TestV2Paths(unittest.TestCase):
    def test_blocks_v1_locations(self) -> None:
        for rel in BLOCKED:
            with self.subTest(path=rel):
                self.assertTrue(v2paths.is_v1_path(ROOT / rel))
                with self.assertRaises(v2paths.V1PathError):
                    v2paths.assert_v2_path(ROOT / rel)
                with self.assertRaises(v2paths.V1PathError):
                    v2paths.resolve_output(ROOT / rel)

    def test_allows_v2_locations(self) -> None:
        for rel in ALLOWED:
            with self.subTest(path=rel):
                self.assertFalse(v2paths.is_v1_path(ROOT / rel))
                v2paths.assert_v2_path(ROOT / rel)
                self.assertEqual(v2paths.resolve_output(ROOT / rel), (ROOT / rel).resolve())

    def test_relative_paths_resolve_against_cwd(self) -> None:
        cwd = os.getcwd()
        try:
            os.chdir(ROOT)
            with self.assertRaises(v2paths.V1PathError):
                v2paths.resolve_output("results/metrics")
            out = v2paths.resolve_output(Path("results") / "v2" / "metrics")
            self.assertTrue(out.is_absolute())
            self.assertEqual(out, v2paths.RESULTS_V2 / "metrics")
        finally:
            os.chdir(cwd)

    def test_outside_repo_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = v2paths.resolve_output(Path(tmp) / "results" / "predictions" / "x.jsonl")
            self.assertTrue(str(out).startswith(str(Path(tmp).resolve())))

    def test_symlink_into_v1_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            link = Path(tmp) / "out"
            try:
                link.symlink_to(ROOT / "results" / "predictions", target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("không tạo được symlink")
            with self.assertRaises(v2paths.V1PathError):
                v2paths.resolve_output(link / "s2s-b_vi_light.jsonl")

    def test_ancestor_of_repo_is_blocked(self) -> None:
        self.assertTrue(v2paths.is_v1_path(ROOT.parent))
        self.assertFalse(v2paths.is_v1_path(ROOT.parent / "elsewhere" / "out.json"))

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(v2paths.V1PathError, ValueError))

    @unittest.skipUnless(os.name == "nt", "chỉ Windows không phân biệt hoa thường")
    def test_case_insensitive_on_windows(self) -> None:
        self.assertTrue(v2paths.is_v1_path(ROOT / "Results" / "Predictions"))


if __name__ == "__main__":
    unittest.main()
