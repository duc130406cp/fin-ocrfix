"""Unit tests cho src/ocr_mix.py: ma trận nhầm lẫn, nhiễu tổng hợp, dòng đối chứng, tỷ lệ thành phần."""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import ocr_mix as om  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"

MODEL = {"diacritic": {"ảá": 0.01, "ạa": 0.02}, "digit_letter": {"0O": 0.05, "1l": 0.03},
         "split": 0.001, "merge": 0.002, "punct": {".": 0.01, ",": 0.005}}


def pair(index: int, lang: str = "vi", variant: str = "v1") -> dict:
    preset = ("light" if index % 2 else "heavy") if variant == "v1" else "rand"
    target = f"Doanh thu năm {2000 + index} của công ty tăng mạnh nhờ mảng bán lẻ"
    return {"id": f"{lang}_{index:04d}_{preset}", "base_id": f"{lang}_{index:04d}", "lang": lang,
            "variant": variant, "degradation": {"preset": preset}, "company": "AAA",
            "doc_id": "AAA_2024_BCTN_VI", "section": "narrative",
            "source": target.replace("ă", "a") if index % 3 else target, "target": target}


class ConfusionTest(unittest.TestCase):
    def test_counts_each_kind(self) -> None:
        counter = om.ConfusionCounter()
        counter.add("báo cáo năm 2024 tăng", "bảo cáo năm 2O24 tăng")
        counter.add("doanh thu tăng", "doa nh thutăng.")
        model = counter.model()
        self.assertEqual(model["counts"]["diacritic"], 1)
        self.assertEqual(model["counts"]["digit_letter"], 1)
        self.assertEqual(model["counts"]["split"], 1)
        self.assertEqual(model["counts"]["merge"], 1)
        self.assertEqual(model["counts"]["punct"], 1)
        self.assertAlmostEqual(model["digit_letter"]["0O"], 1.0)
        self.assertAlmostEqual(model["merge"], 1 / 6)

    def test_digit_confusion_only_in_numeric_tokens(self) -> None:
        counter = om.ConfusionCounter()
        counter.add("Ocean 10", "0cean 1O")
        model = counter.model()
        self.assertEqual(model["digit_letter"], {"0O": 1.0})

    def test_base_letter(self) -> None:
        self.assertEqual(om.base_letter("ặ"), "a")
        self.assertEqual(om.base_letter("Đ"), "D")
        self.assertTrue(om.is_diacritic_pair("đ", "d"))
        self.assertFalse(om.is_diacritic_pair("a", "o"))


class SynthesizeTest(unittest.TestCase):
    def test_at_least_one_edit_and_deterministic(self) -> None:
        text = "Lợi nhuận năm 2024 đạt 1.050 tỷ đồng"
        for seed in range(30):
            first = om.synthesize(text, MODEL, random.Random(seed))
            again = om.synthesize(text, MODEL, random.Random(seed))
            self.assertEqual(first, again)
            self.assertNotEqual(first[0], text)
            self.assertTrue(first[1])
            self.assertTrue(set(first[1]) <= set(om.KINDS))

    def test_no_opportunity(self) -> None:
        empty = {"diacritic": {}, "digit_letter": {}, "split": 0.0, "merge": 0.0, "punct": {}}
        self.assertEqual(om.synthesize("abc", empty, random.Random(0)), ("abc", []))

    def test_digit_letter_stays_in_numbers(self) -> None:
        model = {"diacritic": {}, "digit_letter": {"0O": 1.0}, "split": 0.0, "merge": 0.0,
                 "punct": {}}
        text, kinds = om.synthesize("Ocean 2020 và 0", model, random.Random(1))
        self.assertEqual(text, "Ocean 2O2O và O")
        self.assertEqual(kinds, ["digit_letter"] * 3)


class ComposeTest(unittest.TestCase):
    def test_mix_counts(self) -> None:
        self.assertEqual(om.mix_counts(770), {"synthetic": 150, "control": 80})

    def test_compose_shares_and_ids(self) -> None:
        pairs = [pair(i) for i in range(60)] + [pair(i, variant="rand") for i in range(60)]
        lines = [{"base_id": p["base_id"], "target": p["target"], "company": "AAA",
                  "doc_id": p["doc_id"], "section": "narrative", "lang": "vi"}
                 for p in pairs if p["variant"] == "v1"]
        lines += [{"base_id": f"vi_x{i}", "target": f"Tuy chi phí tăng {i} lần, nhưng lợi nhuận "
                   "vẫn tăng", "company": "AAA", "doc_id": "AAA_2024_BCTN_VI",
                   "section": "notes", "lang": "vi"} for i in range(5)]
        rows = om.compose(pairs, lines, "train", "vi", MODEL, 42, [])
        summary = om.mix_summary(rows)
        self.assertEqual(summary["components"]["real_v1"]["examples"], 60)
        self.assertEqual(summary["components"]["synthetic"]["examples"], 23)
        self.assertGreater(summary["components"]["control"]["examples"], 0)
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(summary["diacritic_strip_share"], 0.0)
        for row in rows:
            if row["component"] == "control":
                self.assertTrue(row["id"].endswith("_ctl"))
                self.assertNotEqual(row["target"], next(
                    line["target"] for line in lines if line["base_id"] == row["base_id"]))
            if row["component"] == "synthetic":
                self.assertTrue(row["synthetic_edits"])
        again = om.compose(pairs, lines, "train", "vi", MODEL, 42, [])
        self.assertEqual(rows, again)

    def test_ligatures_folded_in_targets_not_in_ocr(self) -> None:
        pairs = [pair(i) for i in range(40)]
        for item in pairs:
            item["target"] = item["target"].replace("mảng", "\ufb01 mảng")
            item["source"] = item["source"] + " \ufb02"
        lines = [{"base_id": f"vi_x{i}", "target": f"Tuy chi phí \ufb03 tăng {i} lần, nhưng lợi "
                  "nhuận vẫn tăng", "company": "AAA", "doc_id": "AAA_2024_BCTN_VI",
                  "section": "notes", "lang": "vi"} for i in range(20)]
        rows = om.compose(pairs, lines, "train", "vi", MODEL, 42, [])
        self.assertTrue({"real_v1", "synthetic", "control"} <= {r["component"] for r in rows})
        for row in rows:
            self.assertFalse(any(char in row["target"] for char in om.LIGATURES), row["id"])
            if row["component"] == "control":
                self.assertFalse(any(char in row["source"] for char in om.LIGATURES))
                self.assertIn("ffi", row["target"])
            else:
                self.assertIn("fi mảng", row["target"])
            if row["component"] == "real_v1":
                self.assertTrue(row["source"].endswith("\ufb02"))
        self.assertEqual(lines[0]["target"][12], "\ufb03")

    def test_pick_controls_rotates_rules(self) -> None:
        lines = [{"base_id": f"vi_{i}", "target": text}
                 for i, text in enumerate([
                     "Tuy chi phí tăng mạnh, nhưng lợi nhuận vẫn tăng trưởng tốt",
                     "Công ty sẽ tiếp tục nỗ lực mở rộng thị trường trong năm tới",
                     "Tuy thị trường khó khăn, nhưng doanh thu vẫn giữ vững",
                     "Ban điều hành đã nỗ lực hoàn thành kế hoạch đề ra"])]
        chosen = om.pick_controls(lines, "vi", 3, 42, [])
        self.assertEqual(len(chosen), 3)
        self.assertEqual(len({line["base_id"] for line, _ in chosen}), 3)
        self.assertGreater(len({edit.rule for _, edit in chosen}), 1)

    def test_cell_names(self) -> None:
        self.assertEqual(om.cell_of({"component": "real_v1", "preset": "light"}), "real_v1/light")
        self.assertEqual(om.cell_of({"component": "control", "preset": None}), "control/clean")
        self.assertEqual(om.cell_of({"component": "real_rand", "preset": "rand"}), "real_rand")


@unittest.skipUnless((DATA_V2 / "ocr_mix_summary.json").exists(), "chưa chạy compose")
class SummaryTest(unittest.TestCase):
    def test_shares(self) -> None:
        summary = json.loads((DATA_V2 / "ocr_mix_summary.json").read_text(encoding="utf-8"))
        for cell in summary["cells"].values():
            self.assertGreaterEqual(cell["real_share"], 0.765)
            self.assertLessEqual(cell["components"]["synthetic"]["share"], 0.151)
            self.assertEqual(cell["diacritic_strip_share"], 0.0)
            for check in cell["control_checks"].values():
                self.assertEqual(check, {"id_overlap": 0, "text_overlap": 0})


if __name__ == "__main__":
    unittest.main()
