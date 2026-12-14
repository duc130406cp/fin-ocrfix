"""Kiểm thử CPU cho LM âm tiết modified Kneser–Ney."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
import unicodedata
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ngram_lm import BOS, EOS, UNK, NgramLM, load_lm, tokenize
from v2paths import V1PathError


class TestNgramLM(unittest.TestCase):
    LINES = ["tôi yêu tiếng Việt.", "tôi yêu quê hương.", "em yêu tiếng Việt.",
             "tiếng Việt đẹp.", "tôi yêu tiếng Việt.", "", "a"]

    def test_probabilities_normalized(self) -> None:
        for order in (3, 4):
            lm = NgramLM.train(iter(self.LINES), order)
            contexts = [(), (BOS,), (BOS, "tôi"), ("yêu", "tiếng"),
                        ("tôi", "yêu", "tiếng"), ("unseen",), (EOS,)]
            for context in contexts:
                with self.subTest(order=order, context=context):
                    self.assertAlmostEqual(
                        sum(lm.probability(w, context) for w in lm.vocabulary), 1.0, places=10
                    )
                    self.assertGreater(lm.probability(UNK, context), 0.0)
            self.assertNotIn(BOS, lm.vocabulary)
            self.assertEqual(lm.probability(BOS), 0.0)

    def test_continuation_counts(self) -> None:
        lm = NgramLM.train(["a x"] * 10 + ["b y", "c y"])
        self.assertEqual(lm.counts[1][("x",)], 1)
        self.assertEqual(lm.counts[1][("y",)], 2)
        self.assertGreater(lm.probability("y"), lm.probability("x"))
        self.assertEqual(lm.counts[3][(BOS, "a", "x")], 10)
        varied = NgramLM.train(["a x"] + ["b y"] * 2 + ["c z"] * 3 + ["d q"] * 4)
        self.assertGreater(len(set(round(d, 5) for d in varied.discounts[3])), 1)

    def test_tokenization_nfc_lowercase_numbers_and_punctuation(self) -> None:
        text = unicodedata.normalize("NFD", "ĐỒNG 1.250,50 (VND)!")
        self.assertEqual(tokenize(text), ["đồng", "1", ".", "250", ",", "50",
                                          "(", "vnd", ")", "!"])

    def test_streaming_matches_sentence_score_and_log10(self) -> None:
        for order in (3, 4):
            lm = NgramLM.train(self.LINES, order)
            for text in ("tôi yêu tiếng Việt.", "chưa thấy 2024", ""):
                state, total = lm.begin_state(), 0.0
                for token in tokenize(text) + [EOS]:
                    previous = state
                    state, score = lm.advance(state, token)
                    self.assertAlmostEqual(score, math.log10(lm.probability(token, previous)))
                    self.assertLessEqual(len(state), order - 1)
                    total += score
                self.assertAlmostEqual(total, lm.score(text))
                self.assertTrue(math.isfinite(total))
            self.assertEqual(lm.score("", bos=False, eos=False), 0.0)

    def test_save_load_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "a.json", Path(directory) / "b.json"
            lm = NgramLM.train(self.LINES, 4)
            lm.save(first)
            loaded = NgramLM.load(first)
            loaded.save(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertNotIn(b"\r", first.read_bytes())
            self.assertAlmostEqual(lm.score(self.LINES[0]), loaded.score(self.LINES[0]))
            NgramLM.train(reversed(self.LINES), 4).save(second)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_optional_kenlm_fallback(self) -> None:
        lm = NgramLM.train(self.LINES)
        self.assertIs(load_lm(None, lm), lm)
        with patch.dict(sys.modules, {"kenlm": None}):
            self.assertIs(load_lm("unused.arpa", lm), lm)

    def test_invalid_training_and_protected_output(self) -> None:
        with self.assertRaises(ValueError):
            NgramLM.train([])
        with self.assertRaises(ValueError):
            NgramLM.train(["a"], order=2)
        with self.assertRaises(ValueError):
            NgramLM().probability("a")
        with self.assertRaises(V1PathError):
            NgramLM.train(["a"]).save(ROOT / "data" / "pham_should_not_exist.json")


if __name__ == "__main__":
    unittest.main()
