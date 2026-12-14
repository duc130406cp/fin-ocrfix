"""Unit tests cho src/qa_v2.py: chuẩn hóa, luật so dòng và nội dung chứa, sở hữu, công thức, mẫu QA."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import qa_v2 as qa  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"


def write_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class NormalizeTests(unittest.TestCase):
    def test_rules(self) -> None:
        text = unicodedata.normalize("NFD", "Doanh thu, năm 2024: TĂNG 12%!")
        self.assertEqual(qa.normalize(text), "doanh thu năm 0000 tăng 00")
        self.assertEqual(qa.normalize(text, keep_digits=True), "doanh thu năm 2024 tăng 12")

    def test_seeded_sample_ignores_input_order(self) -> None:
        items = [f"id{i}" for i in range(50)]
        first = qa.seeded_sample(items, 7, 1, "tag")
        self.assertEqual(first, qa.seeded_sample(reversed(items), 7, 1, "tag"))
        self.assertNotEqual(first, qa.seeded_sample(items, 7, 2, "tag"))


class ContainmentTests(unittest.TestCase):
    def test_contains_run_respects_word_boundaries(self) -> None:
        self.assertTrue(qa.contains_run("a b c d e f", "b c d"))
        self.assertFalse(qa.contains_run("ab c d", "b c d"))

    def test_window_hits(self) -> None:
        words = "x a b c d y".split()
        grams = {"a b", "c d", "b c"}
        self.assertEqual(qa.window_hits(words, grams, 2, 4), 3)
        self.assertEqual(qa.window_hits(words, grams, 2, 2), 1)

    def test_short_and_long_targets(self) -> None:
        short = "một hai ba bốn năm"
        long_target = " ".join(f"w{i}" for i in range(12))
        page = "đầu " + short + " giữa " + " ".join(f"w{i}" for i in range(10)) + " cuối"
        result = qa.containment_scan([short, long_target, "hai ba"], [page])
        self.assertEqual(result["targets_short"], 1)
        self.assertEqual(result["targets_long"], 1)
        self.assertEqual(result["hits"], 2)
        self.assertEqual(result["targets_under_5_words"], 1)
        self.assertEqual(result["under_5_words_contained"], 1)

    def test_long_target_below_half(self) -> None:
        target = " ".join(f"w{i}" for i in range(16))
        page = " ".join(f"w{i}" for i in range(11))
        self.assertEqual(qa.containment_scan([target], [page])["hits"], 0)

    def test_proxy_uses_five_grams(self) -> None:
        target = " ".join(f"w{i}" for i in range(10))
        page = "x " + " ".join(f"w{i}" for i in range(6)) + " y"
        self.assertEqual(qa.containment_scan([target], [page], kind="proxy")["hits"], 1)
        self.assertEqual(qa.containment_scan([target], [page])["hits"], 0)


class SimilarityTests(unittest.TestCase):
    def test_rules(self) -> None:
        target = "doanh thu thuần về bán hàng và cung cấp dịch vụ trong năm"
        units = ["doanh thu thuần về bán hàng và cung cấp dịch vụ trong năm nay",
                 "báo cáo của ban giám đốc"]
        row = qa.similarity_scan([target], units, "standard")[0]
        self.assertGreaterEqual(row["ratio"], 95)
        self.assertEqual(row["ratio_unit"], units[0])
        self.assertGreaterEqual(row["token_set"], 95)
        self.assertEqual(row["partial"], 100)

    def test_token_set_needs_balanced_length(self) -> None:
        target = "lợi nhuận sau thuế"
        unit = "lợi nhuận sau thuế của công ty mẹ và các công ty con trong năm tài chính"
        row = qa.similarity_scan([target], [unit], "standard")[0]
        self.assertEqual(row["token_set"], 0)
        self.assertNotIn("partial", row)

    def test_partial_skips_short_units(self) -> None:
        target = "the board of directors approved the plan for the year"
        row = qa.similarity_scan([target], ["board of directors"], "standard")[0]
        self.assertNotIn("partial", row)

    def test_partial_limit_zero(self) -> None:
        target = "the board of directors approved the plan for the year"
        row = qa.similarity_scan([target], [target], "standard", partial_limit=0)[0]
        self.assertNotIn("partial", row)
        self.assertEqual(row["ratio"], 100)


class OwnershipTests(unittest.TestCase):
    def row(self, ticker: str, parent: str, relation: str = "parent",
            related: str = "") -> dict[str, str]:
        return {"ticker": ticker, "parent_or_group": parent, "relation": relation,
                "related_to": related, "note": ""}

    def test_shared_parent_and_named(self) -> None:
        rows = [self.row("AAA", "Alpha Holdings"), self.row("BBB", "Alpha Holdings JSC"),
                self.row("CCC", "Gamma Group (DDD)"), self.row("EEE", "Other Corp")]
        links = qa.ownership_links(rows, train={"AAA", "DDD"}, evaluation={"BBB", "CCC", "EEE"})
        found = {(link["ticker"], link["other"], link["rule"]) for link in links}
        self.assertIn(("AAA", "BBB", "shared_parent"), found)
        self.assertIn(("CCC", "DDD", "named"), found)
        self.assertEqual(len(found), 2)

    def test_city_abbreviation_is_not_a_ticker(self) -> None:
        rows = [self.row("NBB", "CII (CTCP Dau tu Ha tang Ky thuat TP.HCM)")]
        self.assertEqual(qa.ownership_links(rows, train={"HCM"}, evaluation={"NBB"}), [])

    def test_below_control_is_not_a_link(self) -> None:
        rows = [self.row("AAA", "Beta", "associate_below_control", "BBB"),
                self.row("BBB", "Beta", "associate_below_control")]
        self.assertEqual(qa.ownership_links(rows, train={"AAA"}, evaluation={"BBB"}), [])


class RecipeTests(unittest.TestCase):
    def test_profile(self) -> None:
        records = []
        for doc in ("D1", "D2"):
            for index in range(4):
                for noise in ("light", "heavy"):
                    records.append({"id": f"vi_{doc}{index}_{noise}", "doc_id": doc,
                                    "noise": noise, "has_number": index == 0})
        profile = qa.recipe_profile(records)
        self.assertEqual(profile["base_lines"], 8)
        self.assertEqual(profile["lines_per_doc"], [4])
        self.assertEqual(profile["numeric_per_doc"], [1])
        self.assertTrue(profile["every_base_has_light_and_heavy"])
        profile = qa.recipe_profile(records[:-1])
        self.assertFalse(profile["every_base_has_light_and_heavy"])


class FileCheckTests(unittest.TestCase):
    def test_crlf_and_nfc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.jsonl"
            good.write_bytes('{"a": "năm"}\n'.encode("utf-8"))
            bad = Path(tmp) / "bad.jsonl"
            bad.write_bytes(unicodedata.normalize("NFD", '{"a": "năm"}\r\n').encode("utf-8"))
            ok, wrong = qa.file_check(good), qa.file_check(bad)
            self.assertTrue(ok["nfc"])
            self.assertFalse(ok["crlf"])
            self.assertEqual(ok["rows"], 1)
            self.assertTrue(wrong["crlf"])
            self.assertFalse(wrong["nfc"])


class RerunTests(unittest.TestCase):
    def test_compare_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pairs, rerun = Path(tmp) / "pairs", Path(tmp) / "rerun"
            full = [{"id": f"b{i}_{v}", "base_id": f"b{i}", "x": i} for i in range(3)
                    for v in ("light", "rand")]
            analysis = [{"base_id": f"b{i}", "doc_id": "D"} for i in range(3)]
            write_lines(pairs / "D.jsonl", full)
            write_lines(pairs / "D.analysis.jsonl", analysis)
            write_lines(rerun / "D.jsonl", full[2:4])
            write_lines(rerun / "D.analysis.jsonl", analysis[1:2])
            result = qa.compare_rerun(rerun, pairs, ["b1"])
            self.assertTrue(result["identical"])
            self.assertEqual(result["pair_rows_identical"], 2)
            changed = dict(full[2], x=9)
            write_lines(rerun / "D.jsonl", [changed, full[3]])
            result = qa.compare_rerun(rerun, pairs, ["b1"])
            self.assertFalse(result["identical"])
            self.assertEqual(result["pair_rows_mismatched"], ["b1_light"])


class QaSampleTests(unittest.TestCase):
    def lines(self) -> list[dict]:
        rows = []
        for lang in qa.LANGS:
            for path in ("v1", "spread_left", "bg_image+spread_right"):
                for index in range(15):
                    rows.append({"base_id": f"{lang}_{path}_{index}", "split": "train",
                                 "lang": lang, "extraction_path": path})
            for index in range(12):
                rows.append({"base_id": f"{lang}_vt_{index}", "split": "val_train",
                             "lang": lang, "extraction_path": "v1"})
        return rows

    def test_allocation(self) -> None:
        val = [{"base_id": f"{lang}_val_{i}", "split": "val", "lang": lang}
               for lang in qa.LANGS for i in range(20)]
        chosen = qa.qa_sample(self.lines(), val, seed=3)
        self.assertEqual(len(chosen), 100)
        self.assertEqual([row["qa_index"] for row in chosen], list(range(1, 101)))
        strata = {row["stratum"] for row in chosen}
        self.assertIn("train/bg_image/vi", strata)
        self.assertEqual(chosen, qa.qa_sample(reversed(self.lines()), val, seed=3))

    def test_record(self) -> None:
        sample = [{"qa_index": 1, "stratum": "train/v1/vi", "base_id": "vi_1", "split": "train",
                   "lang": "vi", "doc_id": "D", "page": 1, "half": None,
                   "extraction_path": "v1", "target": "Doanh thu thuần năm 2024 tăng mạnh",
                   "has_number": True}]
        render = [{"qa_index": 1, "crop": "qa_001.png", "crop_pixel_sha256": "x",
                   "clip_text": unicodedata.normalize("NFD", "g y Doanh thu thuần năm 2024 "
                                                             "tăng mạnh"),
                   "clean_ocr": "", "clean_ocr_cer": 0.0}]
        verdicts = [{"qa_index": 1, "verdict": "agree"}]
        report, spot = qa.qa_record(sample, render, verdicts, {"model": "m"}, seed=1)
        self.assertEqual(report["summary"]["automatic_ok"], 1)
        self.assertEqual(report["summary"]["reader_1_agree"], 1)
        self.assertEqual(len(spot), 0)


class CommittedReportTests(unittest.TestCase):
    def test_verify_report(self) -> None:
        path = DATA_V2 / "qa_verify.json"
        if not path.exists():
            self.skipTest("qa_verify.json chưa có")
        report = json.loads(path.read_text(encoding="utf-8"))
        for key in ("splits", "recipes", "files", "gate0_recheck", "determinism_generate",
                    "determinism_ocr_mix", "decontam"):
            self.assertIn(key, report)
        self.assertTrue(report["recipes"]["passed"])
        self.assertTrue(report["gate0_recheck"]["passed"])
        if "ligatures" in report:
            self.assertTrue(report["ligatures"]["passed"])
            self.assertTrue(report["grammar_units"]["passed"])
            self.assertTrue(report["decontam"]["families_passed"]["grammar"])

    def test_qa_trainval(self) -> None:
        path = DATA_V2 / "qa_trainval.json"
        if not path.exists():
            self.skipTest("qa_trainval.json chưa có")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["lines"], 100)
        self.assertEqual(len(report["lines"]), 100)
        self.assertEqual(report["spotcheck"]["rows"], 10)


if __name__ == "__main__":
    unittest.main()
