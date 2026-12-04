"""Unit tests (CPU, không cần Gradio/GPU) cho src/demo.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import demo  # noqa: E402


class TestDemo(unittest.TestCase):
    def test_split_input_lines_normalizes_nfc(self) -> None:
        raw = "\n  Doanh thu thua\u0302\u0300n  \n\nLợi nhuận 1.250 tỷ\n"
        self.assertEqual(demo.split_input_lines(raw), ["Doanh thu thuần", "Lợi nhuận 1.250 tỷ"])

    def test_run_baseline_returns_normalized_lines(self) -> None:
        lines = ["Doanh   thu 1.250 tỷ", "Lợi nhuận sau thuế"]
        out = demo.run_model_on_lines("baseline", lines, lang="vi")
        self.assertEqual(out, ["Doanh thu 1.250 tỷ", "Lợi nhuận sau thuế"])

    def test_compare_outputs_counts_changes_and_numbers(self) -> None:
        sources = ["Doanh thu thuan 1.250 ty", "Chi phi khac 500 ty"]
        outputs = {
            "baseline": sources,
            "model_a": ["Doanh thu thuần 1.250 tỷ", "Chi phí khác 505 tỷ"],
        }
        table = demo.compare_outputs(sources, outputs)
        self.assertEqual(table[0][0], "baseline")
        self.assertEqual(table[0][2], "0/2")
        self.assertEqual(table[0][3], "2/2")
        self.assertEqual(table[1][0], "model_a")
        self.assertEqual(table[1][2], "2/2")
        self.assertEqual(table[1][3], "1/2")

    def test_unsupported_model_raises(self) -> None:
        with self.assertRaises(ValueError):
            demo.run_model_on_lines("unknown/model", ["abc"], lang="vi")


if __name__ == "__main__":
    unittest.main()
