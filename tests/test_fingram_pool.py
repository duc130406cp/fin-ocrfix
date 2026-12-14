"""Unit tests cho src/fingram_pool.py: dựng đoạn, lọc câu, chia chỉ tiêu, lấy mẫu có seed."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fingram_pool as fp  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"
POOLS = [(split, lang) for split in ("test", "dev") for lang in ("vi", "en")]


def paragraph(text: str, lang: str = "vi", doc: str = "AAA_2024_BCTN_VI", page: int = 1,
              number: int = 0, bullet: bool = False) -> dict:
    return {"paragraph_id": f"{doc}_p{page:03d}_{number:03d}", "doc_id": doc,
            "company": doc[:3], "lang": lang, "page": page, "section": "narrative",
            "bullet": bullet, "n_lines": 1, "text": text}


class TextTests(unittest.TestCase):
    def test_norm_key_and_hash(self) -> None:
        decomposed = unicodedata.normalize("NFD", "Lợi  Nhuận")
        self.assertEqual(fp.norm_key(decomposed), "lợi nhuận")
        self.assertEqual(fp.sha_text(decomposed),
                         hashlib.sha256("Lợi  Nhuận".encode()).hexdigest())

    def test_join_lines_dehyphenates_by_document_vocabulary(self) -> None:
        vocabulary = Counter({"management": 5, "management-": 0, "long-term": 3, "longterm": 0})
        self.assertEqual(fp.join_lines(["The manage-", "ment of the Bank"], "en", vocabulary),
                         "The management of the Bank")
        self.assertEqual(fp.join_lines(["a long-", "term loan"], "en", vocabulary),
                         "a long-term loan")
        self.assertEqual(fp.join_lines(["Ban Tổng Giám đốc đã", " phê duyệt"], "vi", Counter()),
                         "Ban Tổng Giám đốc đã phê duyệt")

    def test_heading_and_tags(self) -> None:
        self.assertTrue(fp.heading_like("BÁO CÁO CỦA BAN GIÁM ĐỐC VỀ TÌNH HÌNH HOẠT ĐỘNG NĂM 2024"))
        self.assertFalse(fp.heading_like("Ngân hàng đã hoàn thành kế hoạch năm."))
        tags = fp.sentence_tags("Theo Thông tư số 200/2014/TT-BTC ngày 22 tháng 12 năm 2014.")
        self.assertIn("legal", tags)
        self.assertIn("numeric", tags)
        self.assertIn("list", fp.sentence_tags("a) Tiền gửi tại các tổ chức tín dụng khác;"))
        self.assertIn("list", fp.sentence_tags("Tiền gửi tại các tổ chức tín dụng;", listed=True))

    def test_visible_line_strips_bullets_and_hidden_spans(self) -> None:
        line = {"spans": [{"text": " ", "font": "Symbol", "alpha": 255},
                          {"text": "Doanh thu tăng", "font": "Arial", "alpha": 255},
                          {"text": " ẩn", "font": "GlyphLessFont", "alpha": 255}]}
        text, spans, bullet = fp.visible_line(line)
        self.assertEqual(text, "Doanh thu tăng")
        self.assertTrue(bullet)
        self.assertEqual(len(spans), 2)

    def test_continues(self) -> None:
        first = {"bbox": (50, 100, 300, 110), "bullet": False}
        self.assertTrue(fp.continues(first, {"bbox": (50, 112, 290, 122), "bullet": False}))
        self.assertFalse(fp.continues(first, {"bbox": (50, 140, 290, 150), "bullet": False}))
        self.assertFalse(fp.continues(first, {"bbox": (320, 112, 500, 122), "bullet": False}))
        self.assertFalse(fp.continues(first, {"bbox": (50, 112, 290, 122), "bullet": True}))


class FilterTests(unittest.TestCase):
    def test_sentence_filter_reasons(self) -> None:
        good = "Ngân hàng đã hoàn thành vượt mức kế hoạch lợi nhuận năm 2024."
        self.assertIsNone(fp.sentence_filter(good, "vi"))
        self.assertEqual(fp.sentence_filter("Doanh thu tăng mạnh.", "vi"), "length")
        self.assertEqual(fp.sentence_filter(" ".join(["từ"] * 61) + ".", "vi"), "length")
        self.assertEqual(fp.sentence_filter("Số dư 1.234 5.678 9.000 12 3 tỷ đồng.", "vi"), "numeric")
        self.assertEqual(fp.sentence_filter("Mục lục chung của báo cáo ........ 12", "vi"),
                         "toc_leader")
        self.assertEqual(fp.sentence_filter(good, "en"), "language")
        self.assertEqual(fp.sentence_filter("và đã hoàn thành vượt mức kế hoạch đề ra.", "vi"),
                         "fragment")
        unfinished = ("Ngân hàng tiếp tục triển khai các giải pháp nâng cao chất lượng tín dụng "
                      "và kiểm soát nợ xấu trong")
        self.assertEqual(fp.sentence_filter(unfinished, "vi"), "no_terminal")
        self.assertIsNone(fp.sentence_filter(unfinished, "vi", listed=True))
        self.assertEqual(fp.sentence_filter("Ngân hàng đã​ hoàn thành kế hoạch.", "vi"),
                         "bad_chars")
        self.assertIsNone(fp.sentence_filter(
            "The Bank completed its profit plan for the year 2024.", "en"))

    def test_candidate_sentences_dedup_and_ids(self) -> None:
        text = "Ngân hàng đã hoàn thành vượt mức kế hoạch lợi nhuận năm 2024."
        paragraphs = [paragraph(text), paragraph(text, page=2)]
        rows, reasons = fp.candidate_sentences(paragraphs, [[text, "Ngắn."], [text]], "test")
        self.assertEqual(len(rows), 1)
        self.assertEqual(reasons, Counter({"length": 1, "duplicate": 1}))
        row = rows[0]
        self.assertEqual(row["sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertTrue(row["id"].startswith("fg_test_vi_"))
        self.assertEqual(row["id"], fp.sentence_id("test", "vi", row["paragraph_id"], 0, text))


class SamplingTests(unittest.TestCase):
    def test_allocate_even_with_spill(self) -> None:
        self.assertEqual(fp.allocate(10, {"a": 10, "b": 10, "c": 10}), {"a": 4, "b": 3, "c": 3})
        self.assertEqual(fp.allocate(10, {"a": 1, "b": 10, "c": 10}), {"a": 1, "b": 5, "c": 4})
        self.assertEqual(fp.allocate(10, {"a": 2, "b": 3}), {"a": 2, "b": 3})
        self.assertEqual(fp.allocate(4, {"a": 0, "b": 9}), {"a": 0, "b": 4})

    def test_sample_pool_is_seeded_and_order_free(self) -> None:
        rows = [{"id": f"s{i}", "doc_id": "AB"[i % 2], "page": i, "paragraph_id": f"p{i}",
                 "sentence_index": 0} for i in range(40)]
        chosen, quota = fp.sample_pool(rows, 10, 1, "test", "vi")
        self.assertEqual(quota, {"A": 5, "B": 5})
        self.assertEqual(len(chosen), 10)
        again, _ = fp.sample_pool(list(reversed(rows)), 10, 1, "test", "vi")
        self.assertEqual(chosen, again)
        other, _ = fp.sample_pool(rows, 10, 2, "test", "vi")
        self.assertNotEqual({r["id"] for r in chosen}, {r["id"] for r in other})

    def test_split_by_length_restores_order(self) -> None:
        class FakeSat:
            def __init__(self) -> None:
                self.seen: list[str] = []

            def split(self, texts: list[str], batch_size: int):
                self.seen = list(texts)
                return iter([text.split(". ") for text in texts])

        sat = FakeSat()
        texts = ["Một. Hai. Ba", "Ngắn", "Câu dài hơn. Thêm nữa", ""]
        pieces = fp.split_by_length(sat, texts, 32)
        self.assertEqual(pieces, [t.split(". ") for t in texts])
        self.assertEqual(sat.seen, sorted(texts, key=len))

    def test_constants_match_plan(self) -> None:
        self.assertEqual(fp.POOL_SIZES, {"test": 500, "dev": 150})
        self.assertNotEqual(fp.SEEDS["test"], fp.SEEDS["dev"])


@unittest.skipUnless((DATA_V2 / "fingram_pool_meta.json").is_file(),
                     "chưa có fingram_pool_meta.json")
class FrozenPoolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = json.loads((DATA_V2 / "fingram_pool_meta.json").read_text(encoding="utf-8"))
        cls.pools = {}
        for split, lang in POOLS:
            path = DATA_V2 / f"fingram_pool_{split}_{lang}.jsonl"
            cls.pools[(split, lang)] = (path.read_bytes(), [
                json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()])

    def companies(self, split: str, lang: str) -> set[str]:
        name = {"test": "sources_testB.csv", "dev": "sources_val.csv"}[split]
        with (DATA_V2 / name).open(encoding="utf-8", newline="") as stream:
            return {row["ticker"] for row in csv.DictReader(stream) if row["lang"] == lang}

    def test_files_match_meta(self) -> None:
        for split, lang in POOLS:
            raw, rows = self.pools[(split, lang)]
            entry = self.meta["pools"][f"{split}_{lang}"]
            self.assertEqual(entry["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(entry["sentences"], len(rows))
            self.assertNotIn(b"\r", raw)
            text = raw.decode("utf-8")
            self.assertEqual(text, unicodedata.normalize("NFC", text))

    def test_sizes_sources_and_hashes(self) -> None:
        for split, lang in POOLS:
            _, rows = self.pools[(split, lang)]
            self.assertEqual(len(rows), fp.POOL_SIZES[split])
            self.assertEqual({row["company"] for row in rows}, self.companies(split, lang))
            for row in rows:
                self.assertEqual((row["split"], row["lang"]), (split, lang))
                self.assertEqual(row["sha256"], fp.sha_text(row["text"]))
                self.assertIsNone(fp.sentence_filter(row["text"], lang, "list" in row["tags"]))

    def test_ids_and_texts_unique_across_pools(self) -> None:
        ids = [row["id"] for _, rows in self.pools.values() for row in rows]
        self.assertEqual(len(ids), len(set(ids)))
        for lang in ("vi", "en"):
            test = {fp.norm_key(r["text"]) for r in self.pools[("test", lang)][1]}
            dev = {fp.norm_key(r["text"]) for r in self.pools[("dev", lang)][1]}
            self.assertFalse(test & dev)


if __name__ == "__main__":
    unittest.main()
