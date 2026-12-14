"""Unit tests cho src/train_base.py: ngưỡng cổng lệch lớp văn bản, nhãn phần, val-train, giới hạn."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import train_base as tb  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"


def source(doc_id: str, lang: str = "vi", split: str = "train", fs: tuple[str, str] = ("", ""),
           filename: str | None = None, pages: int = 10) -> dict[str, str]:
    return {"doc_id": doc_id, "lang": lang, "split": split, "filename": filename or f"{doc_id}.pdf",
            "page_start": "1", "page_end": str(pages), "fs_page_start": fs[0],
            "fs_page_end": fs[1], "ticker": doc_id.split("_")[0]}


def page(number: int, section: str = "narrative", marker: str = "default",
         cer: dict[str, float] | None = None, background: bool = False) -> dict:
    return {"page": number, "section": section, "section_marker": marker, "bg_image": background,
            "gate": None, "clean_cer": cer if cer is not None else {"page": 0.0}}


def line(doc_id: str, number: int, target: str, lang: str = "vi", split: str = "train",
         section: str = "narrative", gate: str | None = None, half: str | None = None,
         y: float = 100.0) -> dict:
    company = doc_id.split("_")[0]
    key = json.dumps([doc_id, number, target, half, y], ensure_ascii=False).encode()
    return {"base_id": f"{lang}_{hashlib.sha256(key).hexdigest()[:16]}",
            "doc_id": doc_id, "company": company, "year": "2024", "lang": lang, "split": split,
            "filename": f"{doc_id}.pdf", "page": number, "half": half,
            "bbox": [10.0, y, 300.0, y + 10], "target": target, "has_number": False,
            "section": section, "extraction_path": "v1", "prev": None, "next": None,
            "gate": gate, "clean_ocr": target, "clean_cer": 0.0}


def write_extract(directory: Path, doc_id: str, lines: list[dict], pages: list[dict]) -> None:
    (directory / f"{doc_id}.lines.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines), encoding="utf-8")
    (directory / f"{doc_id}.pages.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in pages), encoding="utf-8")
    (directory / f"{doc_id}.stats.json").write_text(json.dumps({
        "doc_id": doc_id, "stats": {"pages": len(pages)}, "gates": {},
        "config": {"allow_bg_image": True, "split_spreads": True},
        "max_page_clean_cer": 1e9, "versions": None}), encoding="utf-8")


class QuantileTests(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        values = [i / 100 for i in range(1, 101)]
        self.assertEqual(tb.nearest_rank(values, 0.99), 0.99)
        self.assertEqual(tb.nearest_rank(values, 0.5), 0.5)
        self.assertEqual(tb.nearest_rank([0.3], 0.99), 0.3)
        with self.assertRaises(ValueError):
            tb.nearest_rank([], 0.99)

    def test_calibration_ignores_background_pages(self) -> None:
        pages = {"BMP_VI": [page(i, cer={"page": i / 1000}) for i in range(1, 101)]
                 + [page(101, cer={"left": 0.9, "right": 0.8}, background=True)]}
        result = tb.calibrate_text_layer(pages)
        self.assertEqual(result["units"], 100)
        self.assertAlmostEqual(result["threshold"], 0.099)
        self.assertEqual(result["units_above"], 1)


class SectionTests(unittest.TestCase):
    def test_outside_fs_range_is_narrative(self) -> None:
        pages = [page(1, "notes", "marker"), page(2, "notes", "inherited"),
                 page(3, "statements", "marker"), page(4, "narrative", "default"),
                 page(5, "notes", "marker"), page(6, "notes", "inherited"),
                 page(7, "narrative", "default")]
        sections = tb.page_sections(pages, (3, 6))
        self.assertEqual(sections[1], ("narrative", "outside_fs_range"))
        self.assertEqual(sections[2], ("narrative", "outside_fs_range"))
        self.assertEqual(sections[3], ("statements", "marker"))
        self.assertEqual(sections[4], ("statements", "fs_range_default"))
        self.assertEqual(sections[5], ("notes", "marker"))
        self.assertEqual(sections[6], ("notes", "inherited"))
        self.assertEqual(sections[7], ("narrative", "outside_fs_range"))

    def test_no_fs_range_is_all_narrative(self) -> None:
        sections = tb.page_sections([page(1, "notes", "marker"), page(2, "statements", "marker")],
                                    None)
        self.assertEqual({value for value in sections.values()}, {("narrative", "no_fs_range")})

    def test_skipped_page_keeps_notes_chain(self) -> None:
        pages = [page(1, "notes", "marker"), {"page": 2, "skipped": "scan"},
                 page(3, "narrative", "default")]
        sections = tb.page_sections(pages, (1, 3))
        self.assertNotIn(2, sections)
        self.assertEqual(sections[3], ("notes", "inherited"))


class CapTests(unittest.TestCase):
    def rows(self, n: int, section: str, prefix: str) -> list[dict]:
        return [{"base_id": f"{prefix}{i}", "section": section} for i in range(n)]

    def test_under_cap_takes_everything(self) -> None:
        rows = self.rows(10, "narrative", "a")
        self.assertEqual(tb.select_capped(rows, 10, 1), {r["base_id"] for r in rows})

    def test_deterministic_and_order_free(self) -> None:
        rows = self.rows(300, "narrative", "a") + self.rows(300, "notes", "b")
        first = tb.select_capped(rows, 200, 7)
        self.assertEqual(first, tb.select_capped(list(reversed(rows)), 200, 7))
        self.assertEqual(len(first), 200)
        self.assertNotEqual(first, tb.select_capped(rows, 200, 8))

    def test_notes_oversampled(self) -> None:
        rows = self.rows(5000, "narrative", "a") + self.rows(5000, "notes", "b")
        chosen = tb.select_capped(rows, 1000, 42)
        notes = sum(name.startswith("b") for name in chosen)
        # Tỷ lệ chọn notes/không notes ≈ 2 khi cap nhỏ so với pool.
        self.assertGreater(notes / (1000 - notes), 1.7)
        self.assertLess(notes / (1000 - notes), 2.3)
        uniform = tb.select_capped(rows, 1000, 42, notes_weight=1.0)
        self.assertLess(abs(sum(n.startswith("b") for n in uniform) - 500), 80)

    def test_key_range(self) -> None:
        for weight in (1.0, 2.0):
            key = tb.cap_key(3, "vi_abc", weight)
            self.assertTrue(0 < key < 1)
        self.assertGreater(tb.cap_key(3, "vi_abc", 2.0), tb.cap_key(3, "vi_abc", 1.0))


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_pipeline(self) -> None:
        sources = [
            source("AAA_2024_BCTN_VI", fs=("3", "4")),
            source("HAH_2024_BCTN_VI", filename="shared.pdf"),
            source("HAH_2024_BCTN_EN", lang="en", filename="shared.pdf"),
            source("STB_2024_BCTN_VI", split="val_train", fs=("2", "2")),
        ]
        write_extract(self.dir, "AAA_2024_BCTN_VI", [
            line("AAA_2024_BCTN_VI", 1, "công ty đã đạt được kết quả tốt trong năm"),
            line("AAA_2024_BCTN_VI", 2, "dòng ở trang có lớp văn bản lệch rất nhiều"),
            line("AAA_2024_BCTN_VI", 3, "thuyết minh về các khoản phải thu ngắn hạn"),
            line("AAA_2024_BCTN_VI", 4, "thuyết minh về các khoản phải thu ngắn hạn", y=200),
            line("AAA_2024_BCTN_VI", 4, "dòng tiếng Anh bị cổng loại", gate="language"),
        ], [page(1, "notes", "marker"), page(2, cer={"page": 0.5}),
            page(3, "notes", "marker"), page(4, "narrative", "default")])
        write_extract(self.dir, "HAH_2024_BCTN_VI", [
            line("HAH_2024_BCTN_VI", 1, "Công ty đã hoàn thành kế hoạch năm"),
            line("HAH_2024_BCTN_VI", 1, "PORT TERMINAL HAIPHONG LOGISTICS JSC", y=200),
        ], [page(1)])
        write_extract(self.dir, "HAH_2024_BCTN_EN", [
            line("HAH_2024_BCTN_EN", 1, "The company completed its annual plan", lang="en"),
            line("HAH_2024_BCTN_EN", 1, "PORT TERMINAL HAIPHONG LOGISTICS JSC", lang="en",
                 y=200),
        ], [page(1)])
        write_extract(self.dir, "STB_2024_BCTN_VI", [
            line("STB_2024_BCTN_VI", 1, "ngân hàng đã mở rộng mạng lưới chi nhánh", split="val_train"),
            line("STB_2024_BCTN_VI", 2, "đích val không được đưa vào val-train", split="val_train"),
        ], [page(1, cer={"page": 0.01}), page(2, "notes", "marker", cer={"page": 0.02}),
            page(3, cer={"left": 0.03, "right": 0.04})])

        result = tb.build(sources, self.dir, cap=2, seed=1)
        self.assertEqual(result["threshold"], 0.04)
        docs = result["documents"]
        aaa = {r["target"]: r for r in docs["AAA_2024_BCTN_VI"]}
        self.assertEqual(aaa["công ty đã đạt được kết quả tốt trong năm"]["section"], "narrative")
        self.assertEqual(aaa["dòng ở trang có lớp văn bản lệch rất nhiều"]["gate"], "text_layer")
        notes = [r for r in docs["AAA_2024_BCTN_VI"]
                 if r["target"].startswith("thuyết minh")]
        self.assertEqual([r["section"] for r in notes], ["notes", "notes"])
        self.assertEqual(sorted(str(r["gate"]) for r in notes), ["None", "duplicate_in_company"])
        self.assertEqual(aaa["dòng tiếng Anh bị cổng loại"]["gate"], "language")
        hah_vi = {r["target"]: r["gate"] for r in docs["HAH_2024_BCTN_VI"]}
        self.assertEqual(hah_vi["PORT TERMINAL HAIPHONG LOGISTICS JSC"],
                         "language_shared_file")
        self.assertIsNone(hah_vi["Công ty đã hoàn thành kế hoạch năm"])
        stb = docs["STB_2024_BCTN_VI"]
        self.assertEqual([r["target"] for r in stb], ["ngân hàng đã mở rộng mạng lưới chi nhánh"])
        self.assertEqual(result["line_reasons"]["STB_2024_BCTN_VI"]["val_fs_range"], 1)
        self.assertEqual(result["page_reasons"]["STB_2024_BCTN_VI"]["val_fs_range_pages"], 1)

    def test_cap_marks_reserve(self) -> None:
        sources = [source("BBB_2024_BCTN_EN", lang="en")]
        rows = [line("BBB_2024_BCTN_EN", 1, f"the company reported line number {i} of text",
                     lang="en", y=float(i)) for i in range(10)]
        write_extract(self.dir, "BBB_2024_BCTN_EN", rows, [page(1)])
        result = tb.build(sources, self.dir, threshold=0.1, cap=4, seed=1)
        gates = Counter(r["gate"] for r in result["documents"]["BBB_2024_BCTN_EN"])
        self.assertEqual(gates, Counter({None: 4, "cap": 6}))
        self.assertTrue(all("cap_key" in r for r in result["documents"]["BBB_2024_BCTN_EN"]))

    def test_shared_files(self) -> None:
        self.assertEqual(tb.shared_files([source("A_VI", filename="x.pdf"),
                                          source("A_EN", lang="en", filename="x.pdf"),
                                          source("B_VI", filename="y.pdf")]), {"x.pdf"})


@unittest.skipUnless((DATA_V2 / "train_base_summary.json").exists(), "chưa dựng dòng gốc")
class CommittedSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.summary = json.loads((DATA_V2 / "train_base_summary.json").read_text(encoding="utf-8"))

    def test_cap_respected_and_sets_disjoint(self) -> None:
        import sources_v2 as sv

        for key, value in self.summary["companies"].items():
            split, company, _ = key.split("/")
            self.assertLessEqual(value["selected"], self.summary["cap"]["lines_per_company_language"])
            expected = sv.TRAIN if split == "train" else sv.VAL
            self.assertIn(company, expected, key)

    def test_file_is_lf_nfc(self) -> None:
        raw = (DATA_V2 / "train_base_summary.json").read_bytes()
        self.assertNotIn(b"\r", raw)
        import unicodedata

        text = raw.decode("utf-8")
        self.assertEqual(unicodedata.normalize("NFC", text), text)


if __name__ == "__main__":
    unittest.main()
