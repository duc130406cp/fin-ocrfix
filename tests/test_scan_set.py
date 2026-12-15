"""Unit tests cho src/scan_set.py: ánh xạ trang, tầng trang, loại dòng, ghép đích, thủ tục chọn dòng."""

from __future__ import annotations

import json
import sys
import unicodedata
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import scan_set as ss  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"


def map_row(scan_page: int, digital: str | None, score: float, margin: float) -> dict:
    return {"scan_page": scan_page, "digital": digital, "score": score, "margin": margin}


def candidate(page: int, line: int, stratum: str, category: str, status: str) -> dict:
    return {"page": page, "line": line, "stratum": stratum, "category": category,
            "status": status}


class NormalizationTests(unittest.TestCase):
    def test_match_norm_keeps_accents_digits_punctuation(self) -> None:
        text = unicodedata.normalize("NFD", "  Tổng  CỘNG:\t1.234,5 ")
        self.assertEqual(ss.match_norm(text), "tổng cộng: 1.234,5")

    def test_strip_accents(self) -> None:
        self.assertEqual(ss.strip_accents("BẢNG CÂN ĐỐI KẾ TOÁN (tiếp)"),
                         "bang can doi ke toan tiep")

    def test_unit_key_orders_spread_halves(self) -> None:
        units = ["64", "63R", "63L", "62"]
        self.assertEqual(sorted(units, key=ss.unit_key), ["62", "63L", "63R", "64"])
        self.assertEqual(ss.unit_page("63R"), (63, "R"))
        self.assertEqual(ss.unit_page("7"), (7, None))


class PageMapTests(unittest.TestCase):
    def test_anchor_chain_is_longest_monotone(self) -> None:
        rows = [map_row(1, "10", 0.9, 0.5), map_row(2, "30", 0.9, 0.5),
                map_row(3, "11", 0.9, 0.5), map_row(4, "12", 0.9, 0.5),
                map_row(5, "13", 0.4, 0.5)]
        self.assertEqual([r["scan_page"] for r in ss.anchor_chain(rows)], [1, 3, 4])

    def test_page_map_kinds(self) -> None:
        rows = [map_row(1, "10", 0.9, 0.5), map_row(2, "11", 0.3, 0.0),
                map_row(3, "40", 0.3, 0.0), map_row(4, "12", 0.9, 0.5),
                map_row(5, "20", 0.2, 0.0), map_row(6, "25", 0.2, 0.0)]
        result = ss.page_map(rows, fs_start=10, fs_end=21)
        self.assertEqual(result[1]["kind"], "anchor")
        self.assertEqual(result[2], {"unit": "11", "kind": "bracket", "score": 0.3})
        self.assertEqual(result[3]["kind"], "none")
        self.assertEqual(result[5]["unit"], "20")
        self.assertEqual(result[6]["kind"], "none")

    def test_page_map_drops_units_outside_fs(self) -> None:
        rows = [map_row(1, "9", 0.9, 0.5), map_row(2, "10", 0.9, 0.5)]
        result = ss.page_map(rows, fs_start=10, fs_end=12)
        self.assertEqual(result[1]["kind"], "outside_fs")
        self.assertIsNone(result[1]["unit"])
        self.assertEqual(result[2]["kind"], "anchor")


class StrataTests(unittest.TestCase):
    def test_title_markers(self) -> None:
        markers = ss.title_markers(["NGÂN HÀNG TMCP", "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT"])
        self.assertTrue(markers["statements"])
        self.assertFalse(markers["notes"])
        notes = ss.title_markers(["Notes to the consolidated financial statements"])
        self.assertTrue(notes["notes"])
        long_line = "bảng cân đối kế toán " + "và các khoản khác " * 5
        self.assertFalse(ss.title_markers([long_line])["statements"])

    def test_page_strata_skips_table_of_contents(self) -> None:
        empty = {"statements": False, "notes": False, "toc": False}
        markers = {
            1: {**empty, "toc": True, "statements": True, "notes": True},
            2: dict(empty),
            3: {**empty, "statements": True},
            4: dict(empty),
            5: {**empty, "notes": True},
            6: dict(empty),
        }
        self.assertEqual(ss.page_strata(markers), {1: "report", 2: "report", 3: "statements",
                                                    4: "statements", 5: "notes", 6: "notes"})

    def test_page_strata_without_titles(self) -> None:
        markers = {1: {"statements": False, "notes": False, "toc": False}}
        self.assertEqual(ss.page_strata(markers), {1: "report"})


class LineTests(unittest.TestCase):
    def words(self, *boxes: list[int]) -> list[dict]:
        return [{"w": f"w{i}", "box": box} for i, box in enumerate(boxes)]

    def test_line_category(self) -> None:
        boxes = self.words([0, 0, 10, 10], [12, 0, 20, 10])
        self.assertEqual(ss.line_category("Lợi nhuận sau thuế của Ngân hàng tăng", boxes, 10),
                         "prose")
        self.assertEqual(ss.line_category("Tiền mặt 1.234.567", boxes, 10), "numeric")
        self.assertEqual(ss.line_category("1.234.567 2.345", boxes, 10), "other")
        self.assertEqual(ss.line_category("Thuyết minh", boxes, 10), "other")

    def test_large_gap_is_not_prose(self) -> None:
        text = "Tiền và các khoản tương đương tiền"
        gap = self.words([0, 0, 10, 10], [100, 0, 110, 10])
        self.assertNotEqual(ss.line_category(text, gap, 10), "prose")
        rule = self.words([0, 0, 10, 10], [50, 0, 52, 10], [60, 0, 70, 10])
        rule[1]["w"] = "|"
        self.assertEqual(ss.line_category(text, rule, 30), "prose")

    def test_crop_box_and_skip(self) -> None:
        bbox = {"x": 5, "y": 5, "width": 100, "height": 20}
        self.assertEqual(ss.crop_box(bbox, (103, 200)), [2, 2, 103, 28])
        self.assertEqual(ss.crop_box({**bbox, "x": 1, "y": 0}, (500, 500)), [0, 0, 104, 23])
        self.assertIsNone(ss.crop_skip(bbox, 28, 20.0))
        self.assertEqual(ss.crop_skip(bbox, 8, 20.0), "too_small")
        self.assertEqual(ss.crop_skip({**bbox, "width": 10}, 28, 20.0), "not_a_line")
        self.assertEqual(ss.crop_skip({**bbox, "height": 60}, 68, 20.0), "too_tall")
        boxes = [{"bbox": {"height": h}} for h in (10, 30, 20, 40)]
        self.assertEqual(ss.median_height(boxes), 25.0)
        self.assertIsNone(ss.median_height([]))

    def test_case_differs(self) -> None:
        self.assertTrue(ss.case_differs("VIETNAM EXPORT IMPORT BANK", "Vietnam Export Import Bank"))
        self.assertFalse(ss.case_differs("Vietnam Export Import", "Vietnam Export Import"))
        self.assertFalse(ss.case_differs("AB", None))


class AlignTests(unittest.TestCase):
    def page(self) -> tuple[list[str], list[list[int]]]:
        lines = [
            {"text": "Ngân hàng đã lập báo cáo tài chính hợp nhất", "bbox": [0, 0, 300, 10]},
            {"text": "cho năm tài chính kết thúc ngày 31 tháng 12 năm 2024", "bbox": [0, 12, 300, 22]},
            {"text": "Thuyết minh 5", "bbox": [320, 12, 400, 22]},
        ]
        return ss.reading_streams(lines)

    def test_reading_streams_row_order(self) -> None:
        words, (block, row) = self.page()
        self.assertEqual(block, list(range(len(words))))
        self.assertEqual(words[row[-1]], "5")
        self.assertEqual(sorted(row), block)

    def test_window_lengths(self) -> None:
        self.assertEqual(list(ss.window_lengths("a b c d")), list(range(2, 7)))
        self.assertEqual(list(ss.window_lengths("a | b")), list(range(1, 6)))
        self.assertEqual(len(ss.window_lengths("")), 0)

    def test_align_proposes_exact_digital_words(self) -> None:
        words, streams = self.page()
        result = ss.align("cho năm tài chính kết thúc ngày 31 tháng 12 năm 2O24", words, streams)
        self.assertEqual(result["target"], "cho năm tài chính kết thúc ngày 31 tháng 12 năm 2024")
        self.assertGreaterEqual(result["score"], 90)
        self.assertEqual(ss.match_status(result), "proposed")

    def test_align_ambiguous_on_repeated_text(self) -> None:
        lines = [{"text": "Lợi nhuận sau thuế thu nhập doanh nghiệp", "bbox": [0, 0, 300, 10]},
                 {"text": "Lợi nhuận sau thuế thu nhập doanh nghiệp", "bbox": [0, 40, 300, 50]}]
        words, streams = ss.reading_streams(lines)
        result = ss.align("Lợi nhuận sau thuế thu nhập doanh nghiệp", words, streams)
        self.assertEqual(result["score"], 100.0)
        self.assertEqual(result["margin"], 0.0)
        self.assertEqual(ss.match_status(result), "ambiguous")

    def test_match_status_thresholds(self) -> None:
        base = {"target": "abc def", "score": 90.0, "margin": None}
        self.assertEqual(ss.match_status(base), "proposed")
        self.assertEqual(ss.match_status({**base, "score": 89.99}), "low_score")
        self.assertEqual(ss.match_status({**base, "margin": 4.99}), "ambiguous")
        self.assertEqual(ss.match_status({**base, "margin": 5.0}), "proposed")
        self.assertEqual(ss.match_status({**base, "target": None}), "no_text")
        self.assertEqual(ss.match_status({**base, "target": "a�b"}), "bad_target")
        self.assertEqual((ss.MATCH_MIN, ss.MATCH_MARGIN), (90.0, 5.0))

    def test_align_empty_page(self) -> None:
        result = ss.align("abc def", [], [[], []])
        self.assertEqual(ss.match_status(result), "no_text")


class SelectionTests(unittest.TestCase):
    def test_largest_remainder(self) -> None:
        self.assertEqual(ss.largest_remainder(10, {"a": 1, "b": 1, "c": 1}),
                         {"a": 4, "b": 3, "c": 3})
        self.assertEqual(ss.largest_remainder(5, {"a": 0}), {"a": 0})

    def test_cell_quotas_follow_page_share(self) -> None:
        quotas = ss.cell_quotas(45, {"report": 3, "statements": 6, "notes": 36})
        self.assertEqual(sum(quotas.values()), 45)
        self.assertEqual(quotas[("notes", "prose")] + quotas[("notes", "numeric")], 36)
        self.assertGreaterEqual(quotas[("notes", "prose")], 2 * quotas[("notes", "numeric")])

    def test_pair_quotas_match_plan(self) -> None:
        pairs = [{"pair": p, "set": "scan", "lang": "vi"} for p in ("ACB_vi", "EIB_vi",
                                                                    "NVL_vi", "PDR_vi")]
        pairs += [{"pair": p, "set": "scan", "lang": "en"} for p in ("EIB_en", "NVL_en")]
        pairs += [{"pair": p, "set": "scan_app", "lang": "vi"} for p in ("KHG_vi", "RAL_vi")]
        quotas = ss.pair_quotas(pairs)
        self.assertEqual(sum(quotas[p] for p in ("ACB_vi", "EIB_vi", "NVL_vi", "PDR_vi")), 180)
        self.assertEqual(quotas["EIB_en"] + quotas["NVL_en"], 120)
        self.assertEqual(quotas["KHG_vi"] + quotas["RAL_vi"], 80)

    def test_visit_order_round_robin(self) -> None:
        rows = [candidate(page, line, "notes", "prose", "proposed")
                for page in (1, 2, 3) for line in range(3)]
        order = ss.visit_order(rows, 7, "X")
        self.assertEqual(sorted(r["page"] for r in order[:3]), [1, 2, 3])
        self.assertEqual(order, ss.visit_order(list(reversed(rows)), 7, "X"))

    def test_select_pair_freezes_examined_and_fills_quota(self) -> None:
        rows = []
        for page in range(1, 5):
            for line in range(10):
                status = "proposed" if line % 2 else "low_score"
                category = "prose" if line < 7 else "numeric"
                rows.append(candidate(page, line, "notes", category, status))
        examined, log = ss.select_pair(rows, {"notes": 4}, 10, 3, "X")
        accepted = [r for r in examined if r["status"] == "proposed"]
        self.assertEqual(len(accepted), 10)
        self.assertEqual(log["quotas"], {"notes/numeric": 3, "notes/prose": 7,
                                         "report/numeric": 0, "report/prose": 0,
                                         "statements/numeric": 0, "statements/prose": 0})
        self.assertTrue(any(r["status"] == "low_score" for r in examined))
        self.assertEqual(len({(r["page"], r["line"]) for r in examined}), len(examined))
        self.assertEqual(examined, ss.select_pair(rows, {"notes": 4}, 10, 3, "X")[0])

    def test_select_pair_fallback_to_other_strata(self) -> None:
        rows = [candidate(1, 0, "report", "prose", "proposed")]
        rows += [candidate(2, i, "notes", "prose", "proposed") for i in range(5)]
        rows += [candidate(2, 10 + i, "notes", "numeric", "proposed") for i in range(5)]
        examined, log = ss.select_pair(rows, {"report": 5, "notes": 5}, 6, 1, "X")
        self.assertEqual(sum(r["status"] == "proposed" for r in examined), 6)
        self.assertEqual(log["fallback"][-1]["unfilled"], 0)


class SourcesTests(unittest.TestCase):
    def test_read_sources(self) -> None:
        pairs = ss.read_sources()
        self.assertEqual([p["pair"] for p in pairs],
                         ["ACB_vi", "EIB_en", "EIB_vi", "KHG_vi", "NVL_en", "NVL_vi",
                          "PDR_vi", "RAL_vi"])
        by_name = {p["pair"]: p for p in pairs}
        self.assertEqual(by_name["RAL_vi"]["set"], "scan_app")
        self.assertEqual(by_name["RAL_vi"]["map_file"], "RAL_vi_part.json")
        self.assertEqual(by_name["EIB_en"]["lang"], "en")
        self.assertEqual({p["lang"] for p in pairs if p["set"] == "scan_app"}, {"vi"})


def crop(item: str, status: str = "proposed", set_name: str = "scan", lang: str = "vi",
         target: str | None = "Tổng cộng tài sản 12.345") -> dict:
    return {"id": item, "set": set_name, "lang": lang, "doc_id": "X_2024_BCTCKT_VI", "page": 3,
            "line": 4, "stratum": "notes", "has_number": False, "crop_path": f"v2/{item}.png",
            "crop_pixel_sha256": "0" * 64, "ocr_proxy": "Tổng cộng tài san 12.345",
            "proposed_target": target if status == "proposed" else None, "status": status}


def verdict(item: str, value: str, corrected: str = "") -> dict:
    return {"id": item, "verdict": value, "corrected": corrected}


class LabelTests(unittest.TestCase):
    def fixture(self) -> tuple[list[dict], dict, dict, dict]:
        crops = [crop("a1"), crop("a2"), crop("a3"), crop("a4"), crop("a5"), crop("a6"),
                 crop("a7", set_name="scan_app"), crop("b1", "low_score"),
                 crop("b2", "ambiguous"), crop("b3", "no_text", lang="en")]
        reader_a = {v["id"]: v for v in [
            verdict("a1", "agree"), verdict("a2", "disagree", "Tổng cộng  tài sản 12.346"),
            verdict("a3", "agree"), verdict("a4", "disagree", "Tổng tài sản"),
            verdict("a5", "unreadable"), verdict("a6", "unsure"), verdict("a7", "agree")]}
        reader_b = {v["id"]: v for v in [
            verdict("a1", "agree"), verdict("a2", "disagree", "Tổng cộng tài sản 12.346"),
            verdict("a3", "disagree", "Tổng cộng tài sản 12.347"), verdict("a4", "agree"),
            verdict("a5", "unreadable"), verdict("a6", "unsure"), verdict("a7", "agree")]}
        arbitration = {
            "concordant_corrections": [{"id": "a2", "decision": "accept_corrected",
                                        "final_target": "Tổng cộng tài sản 12.346"}],
            "arbitrated": [
                {"id": "a3", "decision": "accept_proposed",
                 "final_target": "Tổng cộng tài sản 12.345"},
                {"id": "a4", "decision": "accept_corrected", "final_target": "Tổng tài sản"},
                {"id": "a6", "decision": "exclude", "final_target": None}],
            "excluded_unreadable": ["a5"],
        }
        return crops, reader_a, reader_b, arbitration

    def test_label_class(self) -> None:
        self.assertEqual(ss.label_class(verdict("x", "agree"), verdict("x", "agree")), "agree")
        self.assertEqual(ss.label_class(verdict("x", "disagree", "ab  c"),
                                        verdict("x", "disagree", "ab c")), "concordant")
        self.assertEqual(ss.label_class(verdict("x", "disagree", "ab"),
                                        verdict("x", "disagree", "ac")), "dispute")
        self.assertEqual(ss.label_class(verdict("x", "disagree"), verdict("x", "disagree")),
                         "dispute")
        self.assertEqual(ss.label_class(verdict("x", "unreadable"),
                                        verdict("x", "unreadable")), "unreadable")
        self.assertEqual(ss.label_class(verdict("x", "unsure"), verdict("x", "unsure")),
                         "dispute")

    def test_agreement_and_kappa(self) -> None:
        a = {f"x{i}": verdict(f"x{i}", "agree" if i < 8 else "disagree") for i in range(10)}
        b = {f"x{i}": verdict(f"x{i}", "agree" if i < 7 or i == 9 else "unsure")
             for i in range(10)}
        stats = ss.agreement(a, b, sorted(a))
        self.assertEqual(stats["table"], {"both_agree": 7, "a_agree_b_not": 1,
                                          "a_not_b_agree": 1, "both_not": 1})
        self.assertEqual(stats["agreement_rate"], 0.8)
        self.assertEqual(stats["expected_agreement"], 0.68)
        self.assertEqual(stats["cohen_kappa"], round((0.8 - 0.68) / 0.32, 4))
        self.assertEqual(stats["verdict_pairs"]["disagree/unsure"], 1)
        self.assertIsNone(ss.agreement(a, b, [])["cohen_kappa"])

    def test_lock_labels_resolves_every_path(self) -> None:
        crops, reader_a, reader_b, arbitration = self.fixture()
        kept, log = ss.lock_labels(crops, reader_a, reader_b, arbitration)
        targets = {row["id"]: row["target"] for row in kept}
        self.assertEqual(targets, {"a1": "Tổng cộng tài sản 12.345",
                                   "a2": "Tổng cộng tài sản 12.346",
                                   "a3": "Tổng cộng tài sản 12.345", "a4": "Tổng tài sản",
                                   "a7": "Tổng cộng tài sản 12.345"})
        self.assertEqual(log["removed"], {"low_score": 1, "ambiguous": 1, "no_text": 1,
                                          "readers_unreadable": 1, "arbitration_exclude": 1})
        self.assertEqual(log["removed_ids"], {"readers_unreadable": ["a5"],
                                              "arbitration_exclude": ["a6"]})
        self.assertEqual(log["target_source"], {"arbitration_accept_corrected": 1,
                                                "arbitration_accept_proposed": 1,
                                                "both_agree": 2, "concordant_correction": 1})
        self.assertEqual(log["removed_by_group"]["scan_en"], {"no_text": 1})
        row = next(row for row in kept if row["id"] == "a4")
        self.assertEqual(tuple(row), ss.LABEL_FIELDS)
        self.assertFalse(row["has_number"])
        self.assertEqual(row["ocr"], "Tổng cộng tài san 12.345")
        self.assertTrue(next(r for r in kept if r["id"] == "a1")["has_number"])

    def test_lock_labels_rejects_inconsistent_inputs(self) -> None:
        crops, reader_a, reader_b, arbitration = self.fixture()
        with self.assertRaises(ValueError):
            ss.lock_labels(crops, {k: v for k, v in reader_a.items() if k != "a1"}, reader_b,
                           arbitration)
        moved = {**arbitration, "arbitrated": arbitration["arbitrated"][1:]}
        with self.assertRaises(ValueError):
            ss.lock_labels(crops, reader_a, reader_b, moved)
        wrong = {**arbitration, "arbitrated": [
            {**arbitration["arbitrated"][0], "final_target": "khác"},
            *arbitration["arbitrated"][1:]]}
        with self.assertRaises(ValueError):
            ss.lock_labels(crops, reader_a, reader_b, wrong)
        odd = {**arbitration, "arbitrated": [
            *arbitration["arbitrated"][:2], {"id": "a6", "decision": "maybe"}]}
        with self.assertRaises(ValueError):
            ss.lock_labels(crops, reader_a, reader_b, odd)

    def test_spotcheck_sample_is_seeded_tenth(self) -> None:
        rows = [{"id": f"r{i:03d}"} for i in range(299)]
        sample = ss.spotcheck_sample(rows, 5, "scan")
        self.assertEqual(len(sample), 30)
        self.assertEqual(sample, ss.spotcheck_sample(list(reversed(rows)), 5, "scan"))
        self.assertNotEqual(sample, ss.spotcheck_sample(rows, 6, "scan"))
        self.assertEqual([r["id"] for r in sample], sorted(r["id"] for r in sample))
        self.assertEqual(len(ss.spotcheck_sample(rows[:80], 5, "scan_app")), 8)
        self.assertEqual(ss.spotcheck_sample([], 5, "scan"), [])

    def test_command_labels_end_to_end(self) -> None:
        import csv
        import tempfile

        crops, reader_a, reader_b, arbitration = self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            data, labels = Path(tmp) / "data", Path(tmp) / "labels"
            data.mkdir()
            labels.mkdir()
            crops_path = data / "scan_crops.jsonl"
            crops_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                          for r in crops), encoding="utf-8")
            (data / "scan_meta.json").write_text(json.dumps(
                {"outputs": {"scan_crops_sha256": ss.file_sha256(crops_path)}}), encoding="utf-8")
            items = list(reader_a.values())
            for part, chunk in enumerate((items[:4], items[4:])):
                (labels / f"scan_reader_a_{part}.json").write_text(
                    json.dumps(chunk, ensure_ascii=False), encoding="utf-8")
            (labels / "scan_reader_b.json").write_text(json.dumps(
                {"reader": "cli", "missing": [], "verdicts": list(reader_b.values())},
                ensure_ascii=False), encoding="utf-8")
            (labels / "scan_arbitration.json").write_text(
                json.dumps(arbitration, ensure_ascii=False), encoding="utf-8")
            report = Path(tmp) / "reverse.json"
            report.write_text(json.dumps({"version": "decontam-v2.1", "matches": []}),
                              encoding="utf-8")
            self.assertEqual(ss.main(["labels", "--data_dir", str(data), "--labels_dir",
                                      str(labels), "--seed", "3",
                                      "--reverse_report", str(report)]), 0)
            meta = json.loads((data / "scan_labels_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["initial_crops"], 10)
            self.assertEqual(meta["kept"], {"scan_app_vi": 1, "scan_en": 0, "scan_vi": 4,
                                            "total": 5})
            self.assertEqual(meta["readers"]["reader_a"]["files"],
                             ["scan_reader_a_0.json", "scan_reader_a_1.json"])
            for name, digest in meta["outputs"].items():
                self.assertEqual(ss.file_sha256(data / name), digest, name)
            with (data / "spotcheck" / "scan_eval.csv").open(encoding="utf-8",
                                                             newline="") as stream:
                sheet = list(csv.DictReader(stream))
            self.assertEqual(len(sheet), 1)
            self.assertEqual(tuple(sheet[0]), ss.SPOTCHECK_FIELDS)
            self.assertEqual((sheet[0]["checker_ok"], sheet[0]["checker_note"]), ("", ""))
            self.assertEqual((data / "scan_eval_en.jsonl").read_bytes(), b"")
            self.assertEqual(meta["removed"]["reverse_decontam"], 0)

    def test_reverse_matches_dropped_and_counted(self) -> None:
        crops, reader_a, reader_b, arbitration = self.fixture()
        kept, log = ss.lock_labels(crops, reader_a, reader_b, arbitration)
        target = kept[0]["id"]
        rest, log2 = ss.drop_reverse_matches(crops, kept, log, {target: ["ratio"]})
        self.assertEqual([r["id"] for r in rest], [r["id"] for r in kept[1:]])
        self.assertEqual(log2["removed"]["reverse_decontam"], 1)
        self.assertEqual(log2["removed_ids"]["reverse_decontam"], [target])
        group = next(f"{c['set']}_{c['lang']}" for c in crops if c["id"] == target)
        self.assertEqual(log2["removed_by_group"][group]["reverse_decontam"], 1)
        self.assertNotIn("reverse_decontam", log["removed"])


@unittest.skipUnless((DATA_V2 / "scan_crops.jsonl").is_file(), "chưa có scan_crops.jsonl")
class FrozenScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = (DATA_V2 / "scan_crops.jsonl").read_bytes()
        cls.rows = [json.loads(line) for line in cls.raw.decode("utf-8").splitlines()]
        cls.meta = json.loads((DATA_V2 / "scan_meta.json").read_text(encoding="utf-8"))

    def test_lf_nfc_unique_ids(self) -> None:
        self.assertNotIn(b"\r", self.raw)
        text = self.raw.decode("utf-8")
        self.assertEqual(text, unicodedata.normalize("NFC", text))
        ids = [row["id"] for row in self.rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, sorted(ids))

    def test_schema_and_thresholds(self) -> None:
        for row in self.rows:
            self.assertIn(row["status"], ss.STATUSES)
            self.assertEqual(len(row["crop_png_sha256"]), 64)
            self.assertEqual(len(row["crop_pixel_sha256"]), 64)
            if row["status"] == "proposed":
                self.assertGreaterEqual(row["match_score"], ss.MATCH_MIN)
                self.assertTrue(row["match_margin"] is None
                                or row["match_margin"] >= ss.MATCH_MARGIN)
                self.assertEqual(row["proposed_target"], row["best_target"])
            else:
                self.assertIsNone(row["proposed_target"])

    def test_quotas_and_composition(self) -> None:
        proposed = Counter((row["set"], row["lang"]) for row in self.rows
                           if row["status"] == "proposed")
        self.assertEqual(dict(proposed), {key: n for key, n in ss.QUOTAS.items()})
        self.assertEqual({row["company"] for row in self.rows if row["lang"] == "en"},
                         {"EIB", "NVL"})
        for name, total in self.meta["totals"].items():
            self.assertGreaterEqual(total["prose_share"], 0.6, name)
            self.assertGreaterEqual(total["digit_share"], 0.3, name)

    def test_meta_hash(self) -> None:
        self.assertEqual(self.meta["outputs"]["scan_crops_sha256"],
                         ss.file_sha256(DATA_V2 / "scan_crops.jsonl"))
        self.assertEqual(self.meta["thresholds"]["match_min"], ss.MATCH_MIN)
        self.assertEqual(self.meta["thresholds"]["match_margin"], ss.MATCH_MARGIN)


@unittest.skipUnless((DATA_V2 / "scan_labels_meta.json").is_file(),
                     "chưa có scan_labels_meta.json")
class LockedLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = json.loads((DATA_V2 / "scan_labels_meta.json").read_text(encoding="utf-8"))
        cls.crops = {row["id"]: row for row in map(json.loads, (DATA_V2 / "scan_crops.jsonl")
                                                   .read_text(encoding="utf-8").splitlines())}
        cls.files = {name: (DATA_V2 / name).read_bytes() for name in ss.LABEL_FILES.values()}

    def test_hashes(self) -> None:
        for name, digest in self.meta["outputs"].items():
            self.assertEqual(ss.file_sha256(DATA_V2 / name), digest, name)
        self.assertEqual(self.meta["inputs"]["scan_crops_sha256"],
                         ss.file_sha256(DATA_V2 / "scan_crops.jsonl"))

    def test_schema_and_sets(self) -> None:
        seen = set()
        for (set_name, lang), name in ss.LABEL_FILES.items():
            raw = self.files[name]
            self.assertNotIn(b"\r", raw)
            text = raw.decode("utf-8")
            self.assertEqual(text, unicodedata.normalize("NFC", text))
            rows = [json.loads(line) for line in text.splitlines()]
            self.assertEqual([r["id"] for r in rows], sorted(r["id"] for r in rows))
            for row in rows:
                self.assertEqual(tuple(row), ss.LABEL_FIELDS)
                source = self.crops[row["id"]]
                self.assertEqual((source["set"], source["lang"], source["status"]),
                                 (set_name, lang, "proposed"))
                self.assertEqual(row["ocr"], source["ocr_proxy"])
                self.assertEqual(row["has_number"], ss.has_digit(row["target"]))
                self.assertTrue(ss.target_ok(row["target"]))
                seen.add(row["id"])
        self.assertEqual(len(seen), self.meta["kept"]["total"])
        companies = {self.crops[i]["company"] for i in seen}
        self.assertEqual(companies, {"ACB", "EIB", "NVL", "PDR", "RAL", "KHG"})

    def test_counts_add_up(self) -> None:
        removed = self.meta["removed"]
        self.assertEqual(set(ss.REMOVAL_REASONS) - set(removed), set())
        self.assertEqual(self.meta["initial_crops"], len(self.crops))
        self.assertEqual(self.meta["kept"]["total"] + sum(removed.values()), len(self.crops))
        self.assertEqual(sum(self.meta["target_source"].values()), self.meta["kept"]["total"])
        self.assertIsNotNone(self.meta["pre_arbitration"]["cohen_kappa"])

    def test_spotcheck_sheets(self) -> None:
        import csv

        for set_name, info in self.meta["spotcheck"]["sets"].items():
            with (ROOT / info["file"]).open(encoding="utf-8", newline="") as stream:
                sheet = list(csv.DictReader(stream))
            self.assertEqual(len(sheet), info["checked"])
            self.assertEqual(info["checked"], -(-info["population"] // 10))
            self.assertTrue(all(self.crops[r["id"]]["set"] == set_name for r in sheet))


if __name__ == "__main__":
    unittest.main()
