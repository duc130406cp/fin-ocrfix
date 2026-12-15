"""Unit tests cho src/edits.py: chỉnh sửa mức ký tự và mức từ trên toạ độ nguồn."""

from __future__ import annotations

import itertools
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edits import (  # noqa: E402
    Edit,
    WordEdit,
    apply_char_edits,
    apply_word_edits,
    char_edits,
    word_edits,
)


def random_line(rng: random.Random) -> str:
    words = ["doanh", "thu", "thuần", "1.250", "l5", "tỷ", "đồng", "côngty", "a", ""]
    seps = [" ", " ", " ", "  "]
    parts = [rng.choice(words) for _ in range(rng.randint(0, 6))]
    return "".join(p + rng.choice(seps) for p in parts).strip(" " if rng.random() < 0.7 else "")


class TestCharEdits(unittest.TestCase):
    def test_merged_opcodes(self) -> None:
        self.assertEqual(char_edits("rnay", "may"), [Edit(0, 2, "m")])
        self.assertEqual(char_edits("abc", "abc."), [Edit(3, 3, ".")])
        self.assertEqual(char_edits("Lợi nhuận", "Lợi nhuận"), [])

    def test_no_normalization(self) -> None:
        (edit,) = char_edits("a  b", "a b")
        self.assertEqual((edit.end - edit.start, edit.replacement), (1, ""))

    def test_roundtrip(self) -> None:
        rng = random.Random(1)
        for _ in range(300):
            a, b = random_line(rng), random_line(rng)
            self.assertEqual(apply_char_edits(a, char_edits(a, b)), b, (a, b))


class TestWordEdits(unittest.TestCase):
    def test_substitution(self) -> None:
        self.assertEqual(
            word_edits("doanh thu thuan", "doanh thu thuần"),
            [WordEdit(10, 15, "thuan", "thuần")],
        )

    def test_consecutive_words_merged(self) -> None:
        self.assertEqual(
            word_edits("lợi nhuộn sau thuê thu nhập", "lợi nhuận sau thuế thu nhập"),
            [WordEdit(4, 9, "nhuộn", "nhuận"), WordEdit(14, 18, "thuê", "thuế")],
        )
        self.assertEqual(
            word_edits("for the.sarvie'reporting", "for the same reporting"),
            [WordEdit(4, 24, "the.sarvie'reporting", "the same reporting")],
        )
        self.assertEqual(
            word_edits("a bx cy d", "a b c d"),
            [WordEdit(2, 7, "bx cy", "b c")],
        )

    def test_insert_and_delete_carry_one_space(self) -> None:
        self.assertEqual(word_edits("the cat", "the big cat"), [WordEdit(4, 4, "", "big ")])
        self.assertEqual(word_edits("the big cat", "the cat"), [WordEdit(4, 8, "big ", "")])
        self.assertEqual(word_edits("cat", "cat sat"), [WordEdit(3, 3, "", " sat")])
        self.assertEqual(word_edits("x cat", "cat"), [WordEdit(0, 2, "x ", "")])

    def test_split_merge_and_whitespace_only(self) -> None:
        self.assertEqual(word_edits("côngty mẹ", "công ty mẹ"), [WordEdit(0, 6, "côngty", "công ty")])
        self.assertEqual(word_edits("công ty", "côngty"), [WordEdit(0, 7, "công ty", "côngty")])
        self.assertEqual(word_edits("a  b", "a b"), [WordEdit(2, 3, " ", "")])

    def test_empty_sides(self) -> None:
        self.assertEqual(word_edits("", ""), [])
        self.assertEqual(word_edits("", "abc"), [WordEdit(0, 0, "", "abc")])
        self.assertEqual(word_edits("abc", ""), [WordEdit(0, 3, "abc", "")])
        self.assertEqual(word_edits("abc", "abc"), [])

    def test_offsets_point_into_source(self) -> None:
        rng = random.Random(2)
        for _ in range(500):
            a, b = random_line(rng), random_line(rng)
            for edit in word_edits(a, b):
                self.assertEqual(a[edit.src_start : edit.src_end], edit.src_text, (a, b))

    def test_roundtrip(self) -> None:
        rng = random.Random(3)
        for _ in range(500):
            a, b = random_line(rng), random_line(rng)
            self.assertEqual(apply_word_edits(a, word_edits(a, b)), b, (a, b))

    def test_edits_separated_by_unchanged_token(self) -> None:
        rng = random.Random(4)
        for _ in range(500):
            a, b = random_line(rng), random_line(rng)
            found = word_edits(a, b)
            for left, right in zip(found, found[1:]):
                self.assertTrue(a[left.src_end : right.src_start].strip(), (a, b))

    def test_subset_keeps_untouched_tokens(self) -> None:
        source, target = "Tổng tài sản l5.230 tỷ dòng", "Tổng tài sản 15.230 tỷ đồng"
        first, second = word_edits(source, target)
        self.assertEqual(apply_word_edits(source, [first]), "Tổng tài sản 15.230 tỷ dòng")
        self.assertEqual(apply_word_edits(source, [second]), "Tổng tài sản l5.230 tỷ đồng")
        for k in range(3):
            for subset in itertools.combinations((first, second), k):
                self.assertIn(" tỷ ", apply_word_edits(source, subset))

    def test_overlapping_edits_rejected(self) -> None:
        with self.assertRaises(ValueError):
            apply_word_edits("abcdef", [WordEdit(0, 3, "abc", "x"), WordEdit(2, 4, "cd", "y")])


if __name__ == "__main__":
    unittest.main()
