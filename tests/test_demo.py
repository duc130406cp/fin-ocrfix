"""Unit tests (CPU, không cần GPU) cho lõi demo src/demo.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import demo  # noqa: E402


class TestDemo(unittest.TestCase):
    def test_split_input_lines_normalizes_nfc(self) -> None:
        raw = "\n  Doanh thu thuần  \n\nLợi nhuận 1.250 tỷ\n"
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

    def test_compare_outputs_exact_match_with_target(self) -> None:
        table = demo.compare_outputs(
            ["Doanh thu thuan", "Chi phi"],
            {"m": ["Doanh thu thuần", "Chi phi"]},
            target_lines=["Doanh thu thuần", "Chi phí"],
        )
        self.assertEqual(table[0][4], "1/2")
        self.assertEqual(demo.compare_outputs(["a"], {"m": ["a"]})[0][4], "-")

    def test_line_stats_number_corruption_on_clean_line(self) -> None:
        s = demo.line_stats("Doanh thu 1.250 tỷ", "Doanh thu 1.205 tỷ", "Doanh thu 1.250 tỷ")
        self.assertTrue(s["changed"])
        self.assertTrue(s["numbers_changed"])
        self.assertFalse(s["exact"])
        self.assertTrue(s["worse_than_ocr"])
        self.assertTrue(s["corrupted_clean"])

    def test_line_stats_numbers_fixed_vs_wrong(self) -> None:
        fixed = demo.line_stats("NĂM 2O24", "NĂM 2024", "NĂM 2024")
        self.assertTrue(fixed["numbers_fixed"])
        self.assertFalse(fixed["numbers_wrong"])
        wrong = demo.line_stats("NĂM 2O24", "NĂM 224.", "NĂM 2024")
        self.assertFalse(wrong["numbers_fixed"])
        self.assertTrue(wrong["numbers_wrong"])
        no_target = demo.line_stats("NĂM 2O24", "NĂM 224.")
        self.assertTrue(no_target["numbers_changed"])
        self.assertIsNone(no_target["numbers_wrong"])

    def test_line_stats_good_fix(self) -> None:
        s = demo.line_stats("NĂM 2O24", "NĂM 2024", "NĂM 2024")
        self.assertTrue(s["exact"])
        self.assertFalse(s["worse_than_ocr"])
        self.assertFalse(s["corrupted_clean"])
        self.assertEqual(s["cer_pred"], 0.0)

    def test_line_stats_without_target(self) -> None:
        s = demo.line_stats("chi phi", "chi phi")
        self.assertFalse(s["changed"])
        self.assertIsNone(s["exact"])
        self.assertIsNone(s["worse_than_ocr"])

    def test_examples_have_matching_line_counts(self) -> None:
        for lang, items in demo.EXAMPLES.items():
            for _, src, tgt in items:
                self.assertEqual(len(demo.split_input_lines(src)), len(demo.split_input_lines(tgt)), lang)

    def test_every_listed_model_has_info_and_defaults_are_valid(self) -> None:
        for lang, models in demo.AVAILABLE_MODELS.items():
            for m in models:
                self.assertIn(m, demo.MODEL_INFO)
            self.assertTrue(set(demo.DEFAULT_MODELS[lang]) <= set(models))

    def test_lru_cache_evicts_oldest(self) -> None:
        demo.unload_models(keep=0)
        old_max = demo.MAX_LOADED_MODELS
        try:
            demo.MAX_LOADED_MODELS = 2
            demo._cached("a", lambda: "A")
            demo._cached("b", lambda: "B")
            demo._cached("a", lambda: "A2")          # dùng lại "a" -> "b" thành cũ nhất
            demo._cached("c", lambda: "C")           # phải đẩy "b" ra
            self.assertEqual(demo.loaded_model_keys(), ["a", "c"])
            self.assertEqual(demo._cached("a", lambda: "X"), "A")  # vẫn là bản đã cache
        finally:
            demo.MAX_LOADED_MODELS = old_max
            demo.unload_models(keep=0)

    def test_baseline_counts_as_downloaded(self) -> None:
        self.assertTrue(demo.is_model_downloaded("baseline"))

    def test_model_runner_functions_exist(self) -> None:
        # Bản demo Gradio cũ gọi nhầm tên hàm của run_seq2seq_en nên CoEdIT không chạy được.
        import run_llm
        import run_seq2seq_en
        import run_seq2seq_vi

        for module, names in [
            (run_seq2seq_vi, ["load_model_and_tokenizer", "generate_batch", "default_max_input_length"]),
            (run_seq2seq_en, ["load_seq2seq_model_and_tokenizer", "generate_seq2seq_batch",
                              "postprocess_seq2seq_output", "DEFAULT_COEDIT_PREFIX"]),
            (run_llm, ["load_model_and_tokenizer", "generate_batch", "fill_prompt", "postprocess_output"]),
        ]:
            for name in names:
                self.assertTrue(hasattr(module, name), f"{module.__name__}.{name}")

    def test_unsupported_model_raises(self) -> None:
        with self.assertRaises(ValueError):
            demo.run_model_on_lines("unknown/model", ["abc"], lang="vi")


if __name__ == "__main__":
    unittest.main()
