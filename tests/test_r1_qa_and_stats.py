"""Unit tests cho src/r1_qa_and_stats.py (thống kê mô tả dữ liệu & quy trình QA B2/B4)."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import r1_qa_and_stats as qa  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def _make_sample_data(directory: Path) -> None:
    docs_vi = ["A_2024_BCTN_VI", "B_2024_BCTN_VI"]
    docs_en = ["A_2024_BCTN_EN", "B_2024_BCTN_EN"]

    with (directory / "sources.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["doc_id", "company"])
        w.writeheader()
        w.writerow({"doc_id": "A_2024_BCTN_VI", "company": "Công ty A"})
        w.writerow({"doc_id": "B_2024_BCTN_VI", "company": "Công ty B"})
        w.writerow({"doc_id": "A_2024_BCTN_EN", "company": "Công ty A"})
        w.writerow({"doc_id": "B_2024_BCTN_EN", "company": "Công ty B"})

    with (directory / "terms.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["term", "lang", "group"])
        w.writeheader()
        w.writerow({"term": "doanh thu thuần", "lang": "vi", "group": "chỉ tiêu"})
        w.writerow({"term": "net revenue", "lang": "en", "group": "chỉ tiêu"})

    manifest = []
    for lang, docs in (("vi", docs_vi), ("en", docs_en)):
        for split, per_doc in (("dev", 2), ("test", 8)):
            rows = []
            for d_idx, doc_id in enumerate(docs):
                for i in range(per_doc):
                    base = f"{lang}_{split}_{d_idx}_{i}"
                    has_num = (i % 4 == 0)
                    if lang == "vi":
                        tgt = (
                            f"Doanh thu thuần năm 2024 đạt {100 + i} tỷ đồng."
                            if has_num
                            else f"Doanh thu thuần của công ty tăng trưởng ổn định {i}."
                        )
                        src_heavy = tgt.replace("thuần", "thuan")
                    else:
                        tgt = (
                            f"Net revenue in 2024 reached {100 + i} billion VND."
                            if has_num
                            else f"Net revenue of the company grew steadily {i}."
                        )
                        src_heavy = tgt.replace("revenue", "revernue")
                    for noise, src in (("light", tgt), ("heavy", src_heavy)):
                        rid = f"{base}_{noise}"
                        rows.append(
                            {
                                "id": rid,
                                "lang": lang,
                                "split": split,
                                "noise": noise,
                                "doc_id": doc_id,
                                "page": 10 + i,
                                "has_number": has_num,
                                "source": src,
                                "target": tgt,
                                "error_types": [],
                            }
                        )
                        manifest.append(
                            {
                                "id": rid,
                                "clean_image": f"lines/r1/{base}_clean.png",
                                "ocr_image": f"lines/r1/{rid}.png",
                            }
                        )
            _write_jsonl(directory / f"{lang}_{split}.jsonl", rows)
    _write_jsonl(directory / "line_manifest.jsonl", manifest)


class TestR1QAAndStats(unittest.TestCase):
    def test_parse_error_labels_normalizes_and_rejects_unknown(self) -> None:
        self.assertEqual(qa.parse_error_labels("so, dau; KT, dau", "x"), ("DAU", "KT", "SO"))
        self.assertEqual(qa.parse_error_labels("", "x"), ())
        with self.assertRaisesRegex(ValueError, "không hợp lệ"):
            qa.parse_error_labels("DAU, INVALID", "x")

    def test_compute_stats_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _make_sample_data(data_dir)
            stats = qa.compute_dataset_stats(data_dir, data_dir / "terms.csv")
            self.assertEqual(stats["companies_count"], 2)
            self.assertEqual(stats["total_records"], 80)
            self.assertEqual(stats["total_base_lines"], 40)
            md = qa.render_stats_markdown(stats)
            self.assertIn("Công ty A", md)
            self.assertIn("CER OCR", md)

    def test_export_aggregate_and_apply_labels_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            qa_dir = data_dir / "qa"
            data_dir.mkdir()
            _make_sample_data(data_dir)

            info = qa.export_qa_package(data_dir, qa_dir, vi_count=10, en_count=10, seed=42)
            self.assertEqual(info["total_lines"], 20)
            self.assertEqual(info["by_lang"], {"vi": 10, "en": 10})
            self.assertTrue(all(v == 8 for v in info["per_annotator"].values()))
            self.assertTrue((qa_dir / "viewer.html").exists())

            # Điền phiếu giả lập cho 5 thành viên (có 1 dòng bất đồng để kiểm tra adjudication).
            master = list(csv.DictReader((qa_dir / "qa_master_100.csv").open(encoding="utf-8-sig")))
            disagree_id = master[0]["id"]
            disagree_ann_a = master[0]["annotator_a"]

            for ann in qa.ANNOTATORS:
                sheet_path = qa_dir / f"sheet_{ann}.csv"
                rows = list(csv.DictReader(sheet_path.open(encoding="utf-8-sig")))
                for r in rows:
                    r["text_matches_image"] = "1"
                    r["crop_ok"] = "1"
                    r["reject"] = "0"
                    if r["id"] == disagree_id and ann == disagree_ann_a:
                        r["error_types"] = "DAU,KT"
                    else:
                        r["error_types"] = "DAU" if r["lang"] == "vi" else "KT"
                with sheet_path.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(qa.SHEET_COLUMNS))
                    w.writeheader()
                    w.writerows(rows)

            summary = qa.aggregate_qa_sheets(qa_dir)
            self.assertEqual(summary["n_lines"], 20)
            self.assertEqual(summary["rejected_either"], 0)
            self.assertFalse(summary["exceeds_10pct_threshold"])
            self.assertEqual(summary["needs_adjudication_count"], 1)
            self.assertAlmostEqual(summary["label_exact_match_rate"], 19 / 20)

            # Chốt dòng bất đồng rồi áp vào tập test.
            adj_path = qa_dir / "adjudication.csv"
            adj_rows = list(csv.DictReader(adj_path.open(encoding="utf-8-sig")))
            for r in adj_rows:
                if r["id"] == disagree_id:
                    r["reject"] = "0"
                    r["error_types"] = "DAU,KT"
            with adj_path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(adj_rows[0].keys()))
                w.writeheader()
                w.writerows(adj_rows)

            updated = qa.apply_consensus_labels(adj_path, data_dir)
            self.assertEqual(updated, {"vi_test.jsonl": 10, "en_test.jsonl": 10})

            vi_rows = qa.read_jsonl(data_dir / "vi_test.jsonl")
            by_id = {r["id"]: r for r in vi_rows}
            if disagree_id in by_id:
                self.assertEqual(by_id[disagree_id]["error_types"], ["DAU", "KT"])


if __name__ == "__main__":
    unittest.main()
