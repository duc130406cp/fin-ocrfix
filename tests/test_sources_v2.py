"""Unit tests cho src/sources_v2.py: tách tập, bảng sở hữu, bốc thăm test-B, đếm hạn ngạch."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import unicodedata
import unittest
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_dataset as bd  # noqa: E402
import sources_v2 as sv  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"


def read_rows(name: str) -> list[dict[str, str]]:
    with (DATA_V2 / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class SplitTests(unittest.TestCase):
    def test_sets_are_disjoint(self) -> None:
        sv.check_disjoint()
        self.assertEqual(len(sv.TRAIN), 24)
        self.assertEqual(len(sv.TESTB_VI), 12)
        self.assertEqual(len(sv.TESTB_EN), 9)
        self.assertNotIn("VTP", sv.TESTB_VI)

    def test_metadata_covers_every_set(self) -> None:
        for ticker, name in sv.assignments().items():
            if name != "test_v1":
                self.assertIn(ticker, sv.COMPANIES)
        self.assertEqual(sv.COMPANIES["HPT"].fiscal_year_end, "2025-03-31")
        self.assertEqual(sv.COMPANIES["CTD"].fiscal_year_end, "2024-06-30")


class OwnershipTests(unittest.TestCase):
    def row(self, ticker: str, relation: str, note: str, related: str = "") -> dict[str, str]:
        return {"ticker": ticker, "company_name": ticker, "parent_or_group": "", "ownership_pct": "",
                "relation": relation, "related_to": related, "source_url": "", "note": note}

    def test_keeps_checked_and_linked_rows(self) -> None:
        rows = [
            self.row("TRA", "associate_below_control", "set=testB_vi_pool; SCIC"),
            self.row("LPB", "unknown", "set=rejected (wrong 1-page file); not checked"),
            self.row("LPB", "associate_below_control", "set=testB_vi_pool_extra (bank); VNPost"),
            self.row("VSC", "unknown", "set=rejected; holds ~1% of EIB (scan)"),
            self.row("DGC", "unknown", "set=rejected (scanned AR); not checked"),
            self.row("VTP", "parent", "set=testB_vi_pool_extra; Viettel", "MBB"),
            self.row("VRE", "associate_below_control", "set=train (val fallback not needed); x"),
        ]
        merged = sv.merge_ownership(rows)
        self.assertEqual([r["ticker"] for r in merged], ["TRA", "LPB", "VSC", "VTP", "VRE"])
        notes = {r["ticker"]: r["note"] for r in merged}
        self.assertEqual(notes["LPB"], "set=testB_vi_pool; VNPost")
        self.assertTrue(notes["VTP"].startswith("set=testB_vi_dropped;"))
        self.assertEqual(notes["VRE"], "set=train; x")
        self.assertEqual(notes["VSC"], "set=rejected; holds ~1% of EIB (scan)")


class DrawTests(unittest.TestCase):
    def test_en_subsets_match_constraints(self) -> None:
        subsets = sv.en_subsets()
        expected = [c for c in combinations(sorted(sv.TESTB_EN), 5)
                    if set(c) & {"VBB", "SSB"}
                    and len(set(c) & {"VCI", "VDS", "DSE", "AGR"}) <= 2]
        self.assertEqual(subsets, expected)
        self.assertEqual(len(subsets), 75)

    def test_initial_draw_is_deterministic_and_valid(self) -> None:
        for seed in (1, 2, sv.SEED):
            vi = sv.initial_draw(seed, "vi")
            self.assertEqual(vi, sv.initial_draw(seed, "vi"))
            self.assertEqual(len(set(vi)), 8)
            self.assertIn("LPB", vi)
            self.assertEqual(vi[1:], sv.ranked(seed, "vi", sv.VI_STRATA["non_bank"])[:7])
            en = sv.initial_draw(seed, "en")
            self.assertEqual(len(set(en)), 5)
            self.assertTrue(sv.en_valid(en))

    def test_rank_key_is_sha256_of_seed_lang_ticker(self) -> None:
        self.assertEqual(sv.rank_key(7, "vi", "TRA"), hashlib.sha256(b"7:vi:TRA").hexdigest())

    def test_replacement_takes_next_in_same_stratum(self) -> None:
        seed = sv.SEED
        initial = sv.initial_draw(seed, "vi")
        order = sv.ranked(seed, "vi", sv.VI_STRATA["non_bank"])
        drawn, log = sv.draw(seed, "vi", {initial[1]})
        self.assertEqual(drawn[1], order[7])
        self.assertEqual(log, [{"out": initial[1], "in": order[7], "rule": "same_stratum"}])
        drawn, log = sv.draw(seed, "vi", {initial[1], order[7]})
        self.assertEqual(drawn[1], order[8])
        self.assertEqual([entry["in"] for entry in log], [order[7], order[8]])

    def test_bank_failure_falls_back_to_pool(self) -> None:
        drawn, log = sv.draw(sv.SEED, "vi", {"LPB"})
        self.assertNotIn("LPB", drawn)
        self.assertEqual(len(set(drawn)), 8)
        self.assertEqual(log[0]["rule"], "pool_fallback")

    def test_en_replacement_keeps_constraints(self) -> None:
        for seed in range(30):
            initial = sv.initial_draw(seed, "en")
            for out in initial:
                drawn, log = sv.draw(seed, "en", {out})
                self.assertNotIn(out, drawn)
                self.assertTrue(sv.en_valid(drawn), (seed, out, drawn))
                self.assertEqual(len(drawn), 5)
        banks = set(sv.EN_STRATA["bank"])
        drawn, log = sv.draw(sv.SEED, "en", banks)
        self.assertFalse(sv.en_valid(drawn) and len(drawn) == 5)
        self.assertIn("none_left", [entry["rule"] for entry in log])

    def test_no_failures_means_no_replacement(self) -> None:
        drawn, log = sv.draw(sv.SEED, "en", ())
        self.assertEqual(drawn, sv.initial_draw(sv.SEED, "en"))
        self.assertEqual(log, [])


class QuotaTests(unittest.TestCase):
    def test_cross_document_duplicates_count_for_nobody(self) -> None:
        counts = sv.quota_counts({
            "A": [("x", False), ("y", True), ("z", False)],
            "B": [("x", False), ("w", True)],
        })
        self.assertEqual(counts["A"], {"candidates": 3, "cross_doc_dup": 1, "numeric": 1,
                                       "non_numeric": 1})
        self.assertEqual(counts["B"], {"candidates": 2, "cross_doc_dup": 1, "numeric": 1,
                                       "non_numeric": 0})

    def test_quota_thresholds(self) -> None:
        self.assertTrue(sv.quota_ok("vi", {"numeric": 20, "non_numeric": 80}))
        self.assertFalse(sv.quota_ok("vi", {"numeric": 19, "non_numeric": 500}))
        self.assertFalse(sv.quota_ok("vi", {"numeric": 200, "non_numeric": 79}))
        self.assertTrue(sv.quota_ok("en", {"numeric": 0, "non_numeric": 50}))
        self.assertFalse(sv.quota_ok("en", {"numeric": 10, "non_numeric": 39}))


class RowTests(unittest.TestCase):
    def test_doc_ids_follow_v1_pattern(self) -> None:
        self.assertEqual(sv.doc_id_for("HDB", "2024", "vi", part="fs_notes"),
                         "HDB_2024_BCTN_VI_FSNOTES")
        self.assertEqual(sv.doc_id_for("ACB", "2024", "vi", "BCTCKT"), "ACB_2024_BCTCKT_VI")
        self.assertEqual(sv.fs_range("91-96 (abridged)"), ("91", "96"))
        self.assertEqual(sv.fs_range(""), ("", ""))
        self.assertEqual(sv.relative_path("F:/fin-ocrfix-data/pdf/ACB/a.pdf"), "pdf/ACB/a.pdf")

    def test_train_rows_use_whole_pdf(self) -> None:
        g1a = [{"ticker": "MBB", "lang": "vi", "year": "2024", "doc_type": "annual_report",
                "url": "u", "sha256": "h", "file": "pdf/MBB/m.pdf", "pages": "184",
                "fs_pages": "129-181", "status": "ok", "notes": "", "part": ""},
               {"ticker": "STB", "lang": "vi", "year": "2024", "doc_type": "annual_report",
                "url": "u", "sha256": "h", "file": "pdf/STB/s.pdf", "pages": "134",
                "fs_pages": "78-132", "status": "ok", "notes": "", "part": ""}]
        train = sv.trainval_rows(g1a, sv.TRAIN, "train", whole=True)
        val = sv.trainval_rows(g1a, sv.VAL, "val", whole=False)
        self.assertEqual([(r["doc_id"], r["page_start"], r["page_end"]) for r in train],
                         [("MBB_2024_BCTN_VI", "1", "184")])
        self.assertEqual([(r["doc_id"], r["page_start"], r["page_end"]) for r in val],
                         [("STB_2024_BCTN_VI", "78", "132")])
        self.assertEqual(train[0]["fs_page_start"], "129")


@unittest.skipUnless((DATA_V2 / "sources_train.csv").exists(), "chưa ghi sources_*.csv")
class CommittedSourcesTests(unittest.TestCase):
    def test_columns_and_split_membership(self) -> None:
        required = {"doc_id", "company", "year", "report_type", "lang", "filename", "url"}
        expected = {"sources_train.csv": set(sv.TRAIN), "sources_val.csv": set(sv.VAL),
                    "sources_testB_pool.csv": set(sv.TESTB_VI + sv.TESTB_EN),
                    "sources_scan.csv": set(sv.SCAN + sv.SCAN_APP)}
        for name, tickers in expected.items():
            rows = read_rows(name)
            self.assertTrue(required <= set(rows[0]), name)
            self.assertEqual({r["ticker"] for r in rows}, tickers, name)
            self.assertEqual(len({r["doc_id"] for r in rows}), len(rows), name)
            for row in rows:
                self.assertEqual(row["filename"], row["local_path"])
                self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(row["page_start"] and row["page_end"], row["doc_id"])

    def test_valtrain_is_whole_val_pdfs_with_fs_range(self) -> None:
        val = {r["doc_id"]: r for r in read_rows("sources_val.csv")}
        rows = read_rows("sources_valtrain.csv")
        self.assertEqual({r["doc_id"] for r in rows}, set(val))
        for row in rows:
            self.assertEqual(row["split"], "val_train")
            self.assertEqual((row["page_start"], row["page_end"]), ("1", row["pages"]))
            self.assertEqual((row["fs_page_start"], row["fs_page_end"]),
                             (val[row["doc_id"]]["page_start"], val[row["doc_id"]]["page_end"]))
            self.assertEqual(row["sha256"], val[row["doc_id"]]["sha256"])

    def test_train_excludes_every_evaluation_ticker(self) -> None:
        train = {r["ticker"] for r in read_rows("sources_train.csv")}
        others = set(sv.TEST_V1 + sv.VAL + sv.TESTB_VI + sv.TESTB_EN + sv.SCAN + sv.SCAN_APP)
        self.assertFalse(train & others)

    def test_files_are_lf_and_nfc(self) -> None:
        for path in DATA_V2.glob("sources_*.csv"):
            raw = path.read_bytes()
            self.assertNotIn(b"\r", raw, path.name)
            text = raw.decode("utf-8")
            self.assertEqual(text, unicodedata.normalize("NFC", text), path.name)

    def test_load_sources_accepts_columns(self) -> None:
        with (DATA_V2 / "sources_val.csv").open(encoding="utf-8", newline="") as stream:
            fields = csv.DictReader(stream).fieldnames or []
        self.assertTrue({"doc_id", "company", "year", "report_type", "lang", "filename",
                         "url"} <= set(fields))
        self.assertTrue(callable(bd.load_sources))


@unittest.skipUnless((DATA_V2 / "testB_draw.json").exists(), "chưa bốc thăm test-B")
class CommittedDrawTests(unittest.TestCase):
    def test_draw_reproduces_from_seed_and_failures(self) -> None:
        record = json.loads((DATA_V2 / "testB_draw.json").read_text(encoding="utf-8"))
        seed = record["seed"]
        for lang in ("vi", "en"):
            self.assertEqual(record["initial"][lang], sv.initial_draw(seed, lang))
            failed = {t for r in record["rounds"][lang] for t in r["failed"]}
            drawn, log = sv.draw(seed, lang, failed)
            self.assertEqual(sorted(drawn), record["drawn"][lang])
            self.assertEqual(log, record["replacements"][lang])
        rows = read_rows("sources_testB.csv")
        self.assertEqual(sorted(r["ticker"] for r in rows),
                         sorted(record["drawn"]["vi"] + record["drawn"]["en"]))
        self.assertTrue(sv.en_valid(record["drawn"]["en"]))

    def test_quota_check_passes_for_val_and_drawn(self) -> None:
        rows = read_rows("quota_check.csv")
        for row in rows:
            if row["set"] in ("val", "testB"):
                self.assertEqual(row["quota_ok"], "True", row["doc_id"])


if __name__ == "__main__":
    unittest.main()
