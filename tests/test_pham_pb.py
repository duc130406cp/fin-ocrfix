"""Kiểm thử các baseline Pham, bộ sửa chỉ dấu và CLI trên corpus đồ chơi."""

from __future__ import annotations

import itertools
import json
import math
import sys
import tempfile
import unittest
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import metrics
from ngram_lm import tokenize
from pham_pb import (
    PhamPB, ambiguous_syllable_accuracy, changed_base_letter_rate, corpus_bleu,
    evaluate, line_exact_match, main, strip_vi_diacritics, syllable_accuracy,
)
from v2paths import V1PathError


class TestPhamPB(unittest.TestCase):
    LINES = ["lợi nhuận sau thuế", "doanh thu thuần", "tiền và tương đương tiền"]

    def test_strip_is_shared_case_preserved(self) -> None:
        self.assertIs(strip_vi_diacritics, metrics.strip_vi_diacritics)
        self.assertEqual(strip_vi_diacritics("ĐỒNG Đồng đồng"), "DONG Dong dong")

    def test_restore_unambiguous_for_both_orders_and_systems(self) -> None:
        for order in (3, 4):
            model = PhamPB.train(iter(self.LINES), order=order)
            for system in ("pb", "lm", "ocr"):
                with self.subTest(order=order, system=system):
                    self.assertEqual(model.decode("loi nhuan sau thue", system), "lợi nhuận sau thuế")
                    self.assertEqual(model.decode("Doanh THU Thuan", system), "Doanh THU Thuần")
                    self.assertEqual(model.decode("ABCxyz", system), "ABCxyz")
                    self.assertEqual(model.decode(" \t ", system), " \t ")

    def test_phrase_counts_probabilities_and_max_length(self) -> None:
        model = PhamPB.train(["má tôi"] * 3 + ["mà tôi"], max_phrase=4)
        entries = {p.target: p for p in model.phrase_table[("ma",)]}
        self.assertAlmostEqual(entries[("má",)].forward, math.log10(0.75))
        self.assertAlmostEqual(entries[("mà",)].forward, math.log10(0.25))
        self.assertEqual(entries[("má",)].reverse, 0.0)
        self.assertIn(("ma", "toi"), model.phrase_table)
        self.assertTrue(all(len(key) <= 4 for key in model.phrase_table))
        with self.assertRaises(ValueError):
            PhamPB.from_pairs([("khac", "má")])
        with self.assertRaises(ValueError):
            PhamPB.train(self.LINES, max_phrase=5)

    def test_dictionary_probability_one_overrides_training_probability(self) -> None:
        model = PhamPB.train(["má"] * 20 + ["mà"], weights={"lm": 0.0})
        self.assertEqual(model.decode("ma"), "má")
        model.add_dictionary([("ma", "mà")])
        self.assertEqual(model.decode("ma"), "mà")
        entry = next(p for p in model.phrase_table[("ma",)] if p.dictionary)
        self.assertEqual((entry.forward, entry.reverse), (0.0, 0.0))
        self.assertEqual(model.decode("ma", use_dictionary=False), "má")
        model.add_dictionary([("dong", "đồng")])
        self.assertEqual(model.decode("Dong"), "Đồng")
        with self.assertRaises(ValueError):
            model.add_dictionary([("dong", "tiền")])
        with self.assertRaises(ValueError):
            model.add_dictionary([("123", "124")])

    def test_lm_dictionary_lattice_and_exact_viterbi(self) -> None:
        # Bỏ một mục khỏi bảng ứng viên để kiểm tra đóng góp riêng của Dict.
        model = PhamPB.train(["đồng tiền"] * 10 + ["dòng tiền"])
        model.candidates["dong"] = {"dòng"}
        model.add_dictionary([("dong", "đồng")])
        self.assertEqual(model.decode("dong tien", "lm"), "đồng tiền")
        self.assertEqual(model.decode("dong tien", "lm", False), "dòng tiền")
        model = PhamPB.train(["má tôi mà", "mà tôi má", "má tôi má"] * 2, beam_size=1)
        source = "ma toi ma"
        options = [sorted({w, *model.candidates.get(strip_vi_diacritics(w), ())})
                   for w in tokenize(source)]
        possibilities = list(itertools.product(*options))
        best = min(possibilities, key=lambda words: (-model.lm.score(" ".join(words)), words))
        self.assertEqual(model.decode(source, "lm"), " ".join(best))

    def test_ocr_same_base_letters_and_keep_feature(self) -> None:
        model = PhamPB.train(self.LINES + ["má", "mà", "mã"])
        sources = ["Lơi nhuân 1.250,00!", "MÃ ma mả mạ", "Kh0ng chac: xyz", "ĐÔNG đồng"]
        for system in ("pb", "lm", "ocr"):
            predictions = [model.decode(line, system) for line in sources]
            self.assertEqual(changed_base_letter_rate(predictions, sources), 0.0)
            for source, prediction in zip(sources, predictions):
                self.assertEqual(strip_vi_diacritics(source), strip_vi_diacritics(prediction))
        model = PhamPB.train(["má"] * 10, weights={"keep": 100.0})
        self.assertEqual(model.decode("ma", "ocr"), "ma")
        model.weights["keep"] = 0.0
        self.assertEqual(model.decode("ma", "ocr"), "má")

    def test_numbers_punctuation_spacing_and_mixed_case_untouched(self) -> None:
        model = PhamPB.train(self.LINES)
        text = "\tLoi  nhuan: (1.250,50) / 2024; +15% — XYZ_12!\n"
        expected = "\tLợi  nhuận: (1.250,50) / 2024; +15% — XYZ_12!\n"
        for system in ("pb", "lm", "ocr"):
            self.assertEqual(model.decode(text, system), expected)
        self.assertEqual(model.decode("lOi nHuAn"), "lỢi nHuẬn")
        nfd = unicodedata.normalize("NFD", "Lơi nhuân")
        self.assertEqual(model.decode(nfd), "Lợi nhuận")

    def test_tuning_improves_and_is_deterministic(self) -> None:
        for system in ("pb", "ocr"):
            weights = {"lm": 1.0, "forward": 0.0, "keep": 100.0 if system == "ocr" else 0.0}
            lines = ["má"] * 20 + ["mà"]
            pairs = [("ma", "má" if system == "ocr" else "mà")]
            first = PhamPB.train(lines, weights=weights)
            second = PhamPB.train(lines, weights=weights)
            report = first.tune(pairs, system, grid=(-1.0, 0.0, 1.0), passes=3)
            self.assertEqual(report, second.tune(pairs, system, grid=(-1.0, 0.0, 1.0), passes=3))
            self.assertGreaterEqual(report["best"], report["initial"])
            self.assertEqual(report["best"][0], 1.0)
        with self.assertRaises(ValueError):
            first.tune([])

    def test_model_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = PhamPB.train(self.LINES, order=4, dictionary=[("dong", "đồng")])
            first, second = Path(directory) / "a.json", Path(directory) / "b.json"
            model.save(first)
            loaded = PhamPB.load(first)
            loaded.save(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertNotIn(b"\r", first.read_bytes())
            for system in ("pb", "lm", "ocr"):
                self.assertEqual(model.decode("Loi nhuan dong!", system),
                                 loaded.decode("Loi nhuan dong!", system))


class TestPhamMetrics(unittest.TestCase):
    def test_accuracy_helpers(self) -> None:
        self.assertEqual(line_exact_match(["má tôi", "mà tôi"], ["má tôi", "má tôi"]), 0.5)
        self.assertEqual(syllable_accuracy(["má tôi", "mà tôi"], ["má tôi", "má tôi"]), 0.75)
        self.assertEqual(ambiguous_syllable_accuracy(
            ["má tôi", "mà tôi"], ["má tôi", "má tôi"], {"ma": {"má", "mà"}, "toi": {"tôi"}}
        ), 0.5)
        self.assertEqual(changed_base_letter_rate(["má khác"], ["ma toi"]), 0.5)
        self.assertEqual(syllable_accuracy(["má"], ["má tôi"]), 0.5)
        self.assertEqual(syllable_accuracy(["má tôi"], ["má"]), 0.5)
        self.assertEqual(changed_base_letter_rate(["má"], ["ma toi"]), 0.5)
        with self.assertRaises(ValueError):
            line_exact_match(["a"], [])

    def test_bleu_identical_and_standard_brevity_penalty(self) -> None:
        lines = ["lợi nhuận sau thuế tăng mạnh", "doanh thu thuần tăng"]
        self.assertEqual(corpus_bleu(lines, lines), 1.0)
        self.assertAlmostEqual(corpus_bleu(["a b c d"], ["a b c d e f"]), math.exp(-0.5))
        self.assertEqual(corpus_bleu(["a b c d"], ["x y z w"]), 0.0)
        self.assertEqual(corpus_bleu([], []), 0.0)

    def test_empty_metric_conventions(self) -> None:
        result = evaluate([], [], [], {})
        self.assertEqual(set(result), {"line_exact_match", "syllable_accuracy",
                                      "ambiguous_syllable_accuracy", "changed_base_letter_rate", "bleu"})
        self.assertTrue(all(value == 0.0 for value in result.values()))


class TestPhamCLI(unittest.TestCase):
    def test_train_tune_decode_eval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, dev = root / "train.jsonl", root / "dev.jsonl"
            model, tuned, report = root / "model.json", root / "tuned.json", root / "report.json"
            source, output, scores = root / "source.txt", root / "output.txt", root / "scores.json"
            train.write_text(json.dumps({"target": "lợi nhuận sau thuế"}, ensure_ascii=False) + "\n",
                             encoding="utf-8")
            dev.write_text(json.dumps({"source": "loi nhuan sau thue", "target": "lợi nhuận sau thuế"},
                                      ensure_ascii=False) + "\n", encoding="utf-8")
            source.write_text("Loi nhuan sau thue: 2024!\n", encoding="utf-8")
            main(["train", "--input", str(train), "--output", str(model), "--order", "4"])
            main(["tune", "--model", str(model), "--input", str(dev), "--output", str(tuned),
                  "--report", str(report), "--passes", "1", "--grid", "0", "1"])
            main(["decode", "--model", str(tuned), "--input", str(source), "--output", str(output)])
            self.assertEqual(output.read_text(encoding="utf-8"), "Lợi nhuận sau thuế: 2024!\n")
            main(["eval", "--model", str(tuned), "--input", str(dev), "--output", str(scores)])
            self.assertEqual(json.loads(scores.read_text())["line_exact_match"], 1.0)
            decoded = root / "decoded.jsonl"
            main(["decode", "--model", str(model), "--input", str(dev), "--output", str(decoded),
                  "--system", "lm"])
            self.assertEqual(json.loads(decoded.read_text(encoding="utf-8"))["prediction"],
                             "lợi nhuận sau thuế")
            text_train = root / "train.txt"
            text_train.write_text("lợi nhuận sau thuế\n", encoding="utf-8")
            main(["train", "--input", str(text_train), "--output", str(model)])
            main(["eval", "--model", str(model), "--input", str(text_train), "--output", str(scores)])
            self.assertEqual(json.loads(scores.read_text())["line_exact_match"], 1.0)

    def test_v1_output_rejected_before_input_read(self) -> None:
        with self.assertRaises(V1PathError):
            main(["train", "--input", "not-a-real-input.txt", "--output",
                  str(ROOT / "results" / "predictions" / "pham_should_not_exist.json")])


if __name__ == "__main__":
    unittest.main()
