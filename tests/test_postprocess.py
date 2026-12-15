"""Unit tests cho phần hậu xử lý chung trong src/postprocess.py."""

from __future__ import annotations

import dataclasses
import json
import random
import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import postprocess  # noqa: E402
from postprocess import (  # noqa: E402
    PostprocessConfig,
    PostResult,
    clean_output,
    clean_outputs,
    flag_counts,
    local_alignment,
    trim_overgeneration,
)

PRED_DIR = ROOT / "results" / "predictions"
PROMPT_DIR = ROOT / "prompts"


def clean(source: str, output: str, lang: str = "en", **kwargs) -> str:
    return clean_output(source, output, lang, **kwargs).text


class TestBasics(unittest.TestCase):
    def test_config_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            PostprocessConfig().trim_k = 1  # type: ignore[misc]

    def test_identity_and_nfc_strip(self) -> None:
        source = "Doanh thu thuần"
        self.assertEqual(clean_output(source, source, "vi"), PostResult(source, ()))
        result = clean_output(source, "  " + unicodedata.normalize("NFD", source) + "\n", "vi")
        self.assertEqual(result, PostResult(source, ()))
        result = clean_output("doanh thu thuan", unicodedata.normalize("NFD", "doanh thu thuần"), "vi")
        self.assertEqual(result.text, "doanh thu thuần")
        self.assertTrue(unicodedata.is_normalized("NFC", result.text))

    def test_invalid_lang(self) -> None:
        with self.assertRaises(ValueError):
            clean_output("a", "b", "fr")

    def test_empty_source_gives_empty_output(self) -> None:
        self.assertEqual(clean_output("", "", "vi"), PostResult("", ()))
        for source in ("", "   "):
            self.assertEqual(clean_output(source, "something", "vi"), PostResult("", ("empty_source",)))

    def test_empty_output_falls_back_to_source(self) -> None:
        for output in ("", "   "):
            self.assertEqual(clean_output("abc", output, "en"), PostResult("abc", ("empty_output",)))

    def test_ordinary_fix_untouched(self) -> None:
        self.assertEqual(clean_output("net incone rose", "net income rose", "en"),
                         PostResult("net income rose", ()))


class TestPromptLeak(unittest.TestCase):
    def test_markers(self) -> None:
        source = "net income rose"
        for marker in ("Dòng OCR", "OCR line", "Dòng đã sửa", "Corrected line"):
            for output in (f"{marker}: net income rose", f"net income rose {marker.lower()}"):
                self.assertEqual(clean_output(source, output, "en"), PostResult(source, ("prompt_leak",)))

    def test_marker_in_source_is_not_a_leak(self) -> None:
        self.assertEqual(clean("OCR line quality is low", "OCR line quality is lower"),
                         "OCR line quality is lower")

    def test_first_prompt_line(self) -> None:
        source = "net income rose"
        output = "You are a tool that corrects OCR errors. net income rose"
        prompts = ("You are a tool that corrects OCR errors.\nLine: {source}",)
        result = clean_output(source, output, "en", prompt_texts=prompts)
        self.assertEqual(result, PostResult(source, ("prompt_leak",)))
        self.assertNotIn("prompt_leak", clean_output(source, output, "en").flags)

    @unittest.skipUnless(PROMPT_DIR.is_dir(), "thiếu prompts/")
    def test_repo_prompts(self) -> None:
        prompt = (PROMPT_DIR / "vi_basic.txt").read_text(encoding="utf-8")
        first = prompt.splitlines()[0]
        source = "Doanh thu thuần"
        result = clean_output(source, f"{first} {source}", "vi", prompt_texts=(prompt,))
        self.assertEqual(result.flags, ("prompt_leak",))


class TestTrim(unittest.TestCase):
    def test_local_alignment(self) -> None:
        self.assertEqual(local_alignment("abcdef", "xxabcdefyy"), (6.0, 0, 6, 2, 8))
        self.assertIsNone(local_alignment("abc", "xyz"))
        self.assertIsNone(local_alignment("", "abc"))
        score, *_ = local_alignment("abcd", "abXYcd")
        self.assertAlmostEqual(score, 2.5)
        self.assertEqual(local_alignment("abXYcd", "abcd"), (2.5, 0, 6, 0, 4))

    def test_local_alignment_matches_reference(self) -> None:
        def reference(a: str, b: str) -> float:
            neg = float("-inf")
            h = [[0.0] * (len(b) + 1) for _ in range(len(a) + 1)]
            e = [[neg] * (len(b) + 1) for _ in range(len(a) + 1)]
            f = [[neg] * (len(b) + 1) for _ in range(len(a) + 1)]
            for i in range(1, len(a) + 1):
                for j in range(1, len(b) + 1):
                    e[i][j] = max(h[i - 1][j] - 1, e[i - 1][j] - 0.5)
                    f[i][j] = max(h[i][j - 1] - 1, f[i][j - 1] - 0.5)
                    diag = h[i - 1][j - 1] + (1 if a[i - 1] == b[j - 1] else -1)
                    h[i][j] = max(0.0, diag, e[i][j], f[i][j])
            return max(max(row) for row in h)

        rng = random.Random(0)
        for _ in range(300):
            a = "".join(rng.choice("abc") for _ in range(rng.randint(1, 10)))
            b = "".join(rng.choice("abcd") for _ in range(rng.randint(1, 10)))
            aligned = local_alignment(a, b)
            self.assertEqual(0.0 if aligned is None else aligned[0], reference(a, b), (a, b))

    def test_prompt_continuation_trimmed(self) -> None:
        output = "net income rose. Here is the corrected text with extra words"
        self.assertEqual(trim_overgeneration("net income rose", output), "net income rose.")
        result = clean_output("net income rose", output, "en")
        self.assertEqual(result, PostResult("net income rose.", ("trim",)))

    def test_leading_overgeneration_trimmed(self) -> None:
        self.assertEqual(clean("net income rose", "Sure, the fixed text is net income rose"),
                         "net income rose")

    def test_structural_fix_not_trimmed(self) -> None:
        for source, output in (
            ("for the.sarvie'reporting", "for the same reporting"),
            ("doanh thu thuần của côngty mẹ", "doanh thu thuần của công ty mẹ"),
            ("net incone", "net income"),
            ("Shareholders,’in the second", "Shareholders, in the second"),
        ):
            self.assertEqual(clean_output(source, output, "en"), PostResult(output, ()), source)

    def test_short_tail_needs_length_excess(self) -> None:
        source, output = "net income rose", "net income rose to"
        self.assertEqual(clean(source, output), output)
        strict = PostprocessConfig(trim_min_tail=1)
        self.assertEqual(clean(source, output, config=strict), source)
        long_source = "net income of the group rose"
        long_output = long_source + " xy"
        self.assertEqual(clean(long_source, long_output, config=PostprocessConfig(trim_k=0)),
                         long_source)

    def test_trim_cuts_at_token_boundary(self) -> None:
        text = trim_overgeneration("doanh thu thuần", "doanh thu thuầnxyz abc def ghi")
        self.assertEqual(text, "doanh thu thuầnxyz")

    def test_trim_ignores_whitespace(self) -> None:
        self.assertEqual(trim_overgeneration("doanh thu thuần", "doanhthu thuần"), "doanhthu thuần")

    def test_trim_needs_coverage(self) -> None:
        source = "net income rose sharply this year"
        output = "profits went up a lot in the period"
        self.assertEqual(trim_overgeneration(source, output), output)

    def test_trim_switch(self) -> None:
        output = "net income rose. Here is the corrected text with extra words"
        config = PostprocessConfig(trim=False, max_length_ratio=10.0)
        self.assertEqual(clean("net income rose", output, config=config), output)


class TestSanity(unittest.TestCase):
    def test_repetition_loop(self) -> None:
        source = "lợi nhuận sau thuế của công ty mẹ tăng mạnh trong năm nay"
        output = "lợi nhuận sau thuế sau thuế sau thuế sau thuế của công ty mẹ tăng mạnh trong năm nay"
        self.assertEqual(clean_output(source, output, "vi"), PostResult(source, ("repetition",)))

    def test_repetition_present_in_source_allowed(self) -> None:
        source = "a b c a b c a b c"
        self.assertEqual(clean(source, "a b c a b c a b c."), "a b c a b c a b c.")

    def test_length_ratio(self) -> None:
        config = PostprocessConfig(trim=False)
        result = clean_output("Doanh thu", "Doanh thu thuần về bán hàng và cung cấp dịch vụ", "vi",
                              config=config)
        self.assertEqual(result, PostResult("Doanh thu", ("length_ratio",)))
        source = "Doanh thu thuần về bán hàng và cung cấp dịch vụ"
        self.assertEqual(clean_output(source, "Doanh", "vi").flags, ("length_ratio",))


class TestBatch(unittest.TestCase):
    def test_batch(self) -> None:
        results = clean_outputs(["a b", "", "net income"], ["a b", "x", "OCR line: x"], "en")
        self.assertEqual([r.text for r in results], ["a b", "", "net income"])
        self.assertEqual(flag_counts(results), {"empty_source": 1, "prompt_leak": 1})
        with self.assertRaises(ValueError):
            clean_outputs(["a"], [], "en")


@unittest.skipUnless(PRED_DIR.is_dir(), "thiếu results/predictions")
class TestFrozenPredictions(unittest.TestCase):
    def test_properties(self) -> None:
        sources: dict[str, str] = {}
        for lang in postprocess.LANGS:
            with open(ROOT / "data" / f"{lang}_test.jsonl", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    sources[row["id"]] = row["source"]
        n = 0
        for path in sorted(PRED_DIR.glob("*_heavy.jsonl")):
            lang = "vi" if "_vi_" in path.name else "en"
            with open(path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    source = unicodedata.normalize("NFC", sources[row["id"]]).strip()
                    result = clean_output(source, row["prediction"], lang)
                    n += 1
                    if not source:
                        self.assertEqual(result.text, "")
                    elif result.text != source:
                        self.assertIn(result.text, unicodedata.normalize("NFC", row["prediction"]))
                    self.assertEqual(clean_output(source, result.text, lang).text, result.text)
        self.assertGreater(n, 5_000)


if __name__ == "__main__":
    unittest.main()
