"""Unit tests cho src/reverse_decontam.py (lọc ngược mục tạo sau khi khóa)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import reverse_decontam as rd  # noqa: E402

SENTENCE = ("Doanh thu thuần của công ty trong năm tài chính tăng mạnh nhờ mở rộng thị trường "
            "xuất khẩu sang châu Âu")


def item(item_id: str, text: str, set_name: str = "fingram_test", field: str = "source",
         lang: str = "vi") -> dict:
    return {"set": set_name, "id": item_id, "lang": lang, "field": field, "text": text}


class FindMatchesTests(unittest.TestCase):
    def test_line_rule_exact_and_digits(self) -> None:
        units = [("vi", "u1", "base_page", ["Lợi nhuận sau thuế năm 2024 đạt 1.250 tỷ đồng"])]
        items = [item("a", "Lợi nhuận sau thuế năm 2023 đạt 9.999 tỷ đồng"),
                 item("b", "Một câu hoàn toàn khác về rủi ro thanh khoản ngân hàng")]
        matches = rd.find_matches(items, units)
        self.assertEqual([(m["id"], m["rule"]) for m in matches], [("a", "digits")])

    def test_containment_in_page_text(self) -> None:
        words = SENTENCE.split()
        lines = ["Phần mở đầu của trang", " ".join(words[:7]), " ".join(words[7:]),
                 "dòng cuối không liên quan"]
        matches = rd.find_matches([item("c", SENTENCE, "scan_eval", "target")],
                                  [("vi", "p1", "base_page", lines)])
        self.assertEqual([(m["id"], m["rule"]) for m in matches], [("c", "window8")])

    def test_only_same_language_and_each_field(self) -> None:
        units = [("en", "u1", "grammar_train", ["Revenue increased strongly in the year"])]
        items = [item("d", "Revenue increased strongly in the year", lang="vi"),
                 item("e", "Revenue increased strongly in the year", lang="en",
                      field="reference_0"),
                 item("e", "Revenue increase strongly in the year", lang="en")]
        matches = rd.find_matches(items, units)
        self.assertEqual({(m["id"], m["field"]) for m in matches},
                         {("e", "reference_0"), ("e", "source")})

    def test_identical_fields_reported_once_each(self) -> None:
        units = [("en", "u1", "base_page", ["Make sure there is no construction on the pipes"])]
        items = [item("g", "Make sure there is no construction on the pipes", lang="en"),
                 item("g", "Make sure there is no construction on the pipes", lang="en",
                      field="reference_0")]
        matches = rd.find_matches(items, units)
        self.assertEqual(sorted(m["field"] for m in matches), ["reference_0", "source"])

    def test_ligatures_folded(self) -> None:
        units = [("en", "u1", "base_page", ["The ﬁnancial statements were audited by KPMG"])]
        matches = rd.find_matches([item("f", "The financial statements were audited by KPMG",
                                        lang="en")], units)
        self.assertEqual([m["rule"] for m in matches], ["exact"])

    def test_base_units_skip_gated_rows(self) -> None:
        def row(base_id: str, target: str, gate: str | None, prev: str | None = None) -> dict:
            return {"base_id": base_id, "doc_id": "D", "lang": "vi", "page": 1, "half": None,
                    "target": target, "gate": gate,
                    "prev": {"text": prev} if prev else None, "next": None}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "D.lines.jsonl"
            rows = [row("a", "dòng được chọn", None, "ngữ cảnh giữ"),
                    row("b", "dòng bị lọc rò rỉ", "decontam_window8", "ngữ cảnh của dòng bị lọc"),
                    row("c", "dòng vượt hạn mức", "cap")]
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                            encoding="utf-8")
            units = list(rd.base_units(Path(tmp)))
        self.assertEqual(units, [("vi", "a:prev", "base_context", ["ngữ cảnh giữ"]),
                                 ("vi", "D:1:None", "base_page", ["dòng được chọn"])])

    def test_excluded_ids_and_report(self) -> None:
        report = rd.build_report(
            [item("a", "x"), item("a", "y", field="reference_0"), item("b", "z", "scan_app")],
            [{"set": "fingram_test", "id": "a", "rule": "ratio"},
             {"set": "scan_app", "id": "b", "rule": "exact"}], {})
        self.assertEqual(report["checked"]["fingram_test"],
                         {"items": 1, "fields": 2, "matched_items": 1})
        self.assertEqual(rd.excluded_ids(report, ["fingram_test"]), {"a": ["ratio"]})
        self.assertEqual(rd.excluded_ids(report, ["scan_eval", "scan_app"]), {"b": ["exact"]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(rd.load_report(path)["matches"], report["matches"])
            path.write_text(json.dumps({"matches": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                rd.load_report(path)


if __name__ == "__main__":
    unittest.main()
