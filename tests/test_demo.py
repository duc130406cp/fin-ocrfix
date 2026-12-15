"""Unit tests (CPU, không cần GPU) cho lõi demo src/demo.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import demo  # noqa: E402
import model_catalog  # noqa: E402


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
            self.assertEqual(demo._cached("a", lambda: "X"), "A")
        finally:
            demo.MAX_LOADED_MODELS = old_max
            demo.unload_models(keep=0)

    def test_baseline_counts_as_downloaded(self) -> None:
        self.assertTrue(demo.is_model_downloaded("baseline"))

    def test_model_runner_functions_exist(self) -> None:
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

    def test_catalog_dispatches_loader_and_runner_and_caches(self) -> None:
        calls = []

        def load(entry, dtype):
            calls.append(("load", entry["path"], dtype))
            return "loaded"

        def run(entry, loaded, lines, lang, budget, scores):
            self.assertEqual(loaded, "loaded")
            calls.append(("run", lang, budget))
            return ["thuần" for _ in lines]

        entry = {"id": "fake", "family": "byt5", "path": "fake/path", "dtype_rule": "t5",
                 "loader": load, "runner": run, "langs": ("vi", "en")}
        demo.unload_models()
        try:
            with patch.dict(demo.MODEL_CATALOG, {"fake": entry}), \
                    patch.object(demo, "resolve_dtype", return_value="fp32"):
                self.assertEqual(demo.run_model_on_lines("fake", ["thuan"], "vi"), ["thuần"])
                demo.run_model_on_lines("fake", ["thuan"], "en")
            self.assertEqual(calls, [("load", "fake/path", "fp32"), ("run", "vi", 256), ("run", "en", 256)])
        finally:
            demo.unload_models()

    def test_t5_dtype_rule_on_cpu_turing_and_ampere(self) -> None:
        entry = demo.MODEL_CATALOG["byt5-base"]
        for available, major, expected in [(False, 0, "fp32"), (True, 7, "fp32"), (True, 8, "bf16"), (True, 9, "bf16")]:
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available,
                                                         get_device_capability=lambda i: (major, 0)))
            with self.subTest(available=available, major=major), patch.dict(sys.modules, {"torch": torch}):
                self.assertEqual(model_catalog.resolve_dtype(entry, "auto"), expected)
                self.assertEqual(model_catalog.resolve_dtype(entry, "fp16"), expected)
                self.assertEqual(model_catalog.resolve_dtype(demo.MODEL_CATALOG["grammarly/coedit-large"]), expected)

    def test_byt5_loader_restores_saved_dsc(self) -> None:
        calls = []
        model = SimpleNamespace(to=lambda device: model, eval=lambda: calls.append("eval"))
        tokenizer = SimpleNamespace()
        transformers = SimpleNamespace(
            AutoModelForSeq2SeqLM=SimpleNamespace(from_pretrained=lambda path, **kw: model),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda path: tokenizer),
        )
        torch = SimpleNamespace(device=lambda value: value, float32="fp32", bfloat16="bf16",
                                cuda=SimpleNamespace(is_available=lambda: False))
        train_common = SimpleNamespace(attach_saved_dsc=lambda model, path: calls.append(("dsc", path)))
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers, "train_common": train_common}):
            loaded = model_catalog.load_byt5({"path": "saved/custom-dsc"}, "fp32")
        self.assertIs(loaded[0], model)
        self.assertEqual(tokenizer.padding_side, "right")
        self.assertEqual(calls, [("dsc", "saved/custom-dsc"), "eval"])

    def test_qwen_catalog_loads_fine_tuned_checkpoint(self) -> None:
        import run_llm

        entry = demo.MODEL_CATALOG["qwen-0.8b"]
        with patch.object(run_llm, "load_model_and_tokenizer", return_value="merged") as load:
            self.assertEqual(model_catalog.load_qwen(entry, "bf16"), "merged")
            load.assert_called_once_with(entry["path"], dtype_arg="bf16")

    def test_qwen_catalog_rejects_unmerged_adapter_directory(self) -> None:
        import run_llm

        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "adapter_config.json").write_text("{}", encoding="utf-8")
            with patch.object(run_llm, "load_model_and_tokenizer") as load:
                with self.assertRaisesRegex(ValueError, "adapter LoRA"):
                    model_catalog.load_qwen({"path": directory}, "fp32")
                load.assert_not_called()

    def test_score_collection_preserves_predictions_and_provides_edit_confidence(self) -> None:
        def run(entry, loaded, lines, lang, budget, scores):
            if scores is not None:
                scores.append({"text": "thuần", "char_end": [1, 2, 3, 4, 5], "logprobs": [-0.01] * 5})
            return ["thuần"]

        entry = {"id": "fake", "family": "byt5", "path": "fake", "dtype_rule": "t5",
                 "loader": lambda entry, dtype: None, "runner": run, "langs": ("vi",)}
        demo.unload_models()
        try:
            with patch.dict(demo.MODEL_CATALOG, {"fake": entry}), patch.object(demo, "resolve_dtype", return_value="fp32"):
                plain = demo.run_model_on_lines("fake", ["thuan"], "vi")
                scored = demo.run_model_on_lines("fake", ["thuan"], "vi", save_scores=True)
            self.assertEqual(plain, scored)
            self.assertGreater(demo.last_edit_scores()[0][0], 0.98)
        finally:
            demo.unload_models()


if __name__ == "__main__":
    unittest.main()
