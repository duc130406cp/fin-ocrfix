"""Unit tests cho src/grammar_data.py: tách câu, cặp tổng hợp, nguồn ngoài, lọc rò rỉ, ghép tập."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fingram_build as fb  # noqa: E402
import grammar_data as gd  # noqa: E402
import train_common as tc  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"
VI_SENTENCES = [
    "Ngân hàng đã hoàn thành các mục tiêu kinh doanh trong năm 2024 với lợi nhuận 1.234 tỷ đồng.",
    "Tuy nhiên, các khoản vay của khách hàng cá nhân vẫn tăng trưởng ổn định trong năm.",
    "Công ty tiếp tục nỗ lực mở rộng thị trường và nâng cao chất lượng dịch vụ khách hàng.",
    "Ban Tổng Giám đốc chịu trách nhiệm lập và trình bày báo cáo tài chính hợp nhất này.",
]
EN_SENTENCES = [
    "However, the Bank focused on digital transformation and improved its customer service.",
    "These companies have achieved an increase in revenue of 12% compared to the previous year.",
    "The Company is responsible for preparing the consolidated financial statements.",
    "In addition, many branch has been renovated to serve customers better in 2024.",
]


def sentence_rows(texts: list[str], lang: str, prefix: str = "D") -> list[dict]:
    return [{"id": f"{prefix}_{lang}_{i:03d}", "lang": lang, "split": "train",
             "doc_id": f"{prefix}_2024_{lang.upper()}", "company": prefix, "text": text}
            for i, text in enumerate(texts)]


class SentenceTests(unittest.TestCase):
    def test_split_keeps_abbreviations(self) -> None:
        text = ("Trụ sở tại TP. Hồ Chí Minh. Công ty có 3 chi nhánh. Mr. Nam là Chủ tịch. "
                "Doanh thu tăng mạnh.")
        self.assertEqual(gd.split_sentences(text), [
            "Trụ sở tại TP. Hồ Chí Minh.", "Công ty có 3 chi nhánh.", "Mr. Nam là Chủ tịch.",
            "Doanh thu tăng mạnh."])

    def test_split_needs_uppercase_after_stop(self) -> None:
        self.assertEqual(gd.split_sentences("Tỷ lệ 1. 5 lần và tăng. tiếp theo"),
                         ["Tỷ lệ 1. 5 lần và tăng. tiếp theo"])

    def test_paragraphs_join_fragments(self) -> None:
        lines = [
            {"page": 1, "half": None, "bbox": [50, 100, 500, 110], "target": "Doanh thu năm nay"},
            {"page": 1, "half": None, "bbox": [50, 112, 500, 122], "target": "tăng mạnh so với"},
            {"page": 2, "half": None, "bbox": [50, 100, 500, 110], "target": "năm trước."},
            {"page": 2, "half": None, "bbox": [50, 300, 500, 310], "target": "Lợi nhuận giảm."},
        ]
        self.assertEqual(gd.paragraphs(lines, "vi"),
                         ["Doanh thu năm nay tăng mạnh so với năm trước.", "Lợi nhuận giảm."])

    def test_prose_reason(self) -> None:
        self.assertIsNone(gd.prose_reason(VI_SENTENCES[2], "vi"))
        self.assertEqual(gd.prose_reason("Lợi nhuận tăng.", "vi"), "length")
        self.assertIsNotNone(gd.prose_reason("BÁO CÁO CỦA BAN TỔNG GIÁM ĐỐC CÔNG TY", "vi"))
        self.assertIsNotNone(gd.prose_reason("doanh thu thuần tăng mạnh trong năm nay.", "vi"))


class SyntheticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.terms = {lang: fb.load_terms(lang) for lang in gd.LANGS}
        many_vi = [f"{text[:-1]} của chi nhánh số {i}." for i in range(40) for text in VI_SENTENCES]
        many_en = [f"{text[:-1]} at branch {i}." for i in range(40) for text in EN_SENTENCES]
        self.rows = sentence_rows(many_vi, "vi") + sentence_rows(many_en, "en")

    def test_unchanged_share_and_single_edit(self) -> None:
        pairs = gd.synthetic_pairs(self.rows, "train", 1, per_sentence=1, terms=self.terms)
        for lang in gd.LANGS:
            mine = [p for p in pairs if p["lang"] == lang]
            copies = sum(p["source"] == p["target"] for p in mine)
            self.assertAlmostEqual(copies / len(mine), gd.UNCHANGED_SHARE, delta=0.02)
        for pair in pairs:
            self.assertEqual(pair["mode"], tc.GEC)
            self.assertEqual(fb.number_words(pair["source"]), fb.number_words(pair["target"]))
            if pair["error"] is None:
                self.assertEqual(pair["origin"], "synthetic_copy")
                continue
            start, end = pair["error"]["target_span"]
            s_start, s_end = pair["error"]["source_span"]
            self.assertEqual(pair["source"][:s_start], pair["target"][:start])
            self.assertEqual(pair["source"][s_end:], pair["target"][end:])
            self.assertNotEqual(pair["source"], pair["target"])
        self.assertEqual(len({p["id"] for p in pairs}), len(pairs))

    def test_count_and_two_edits_per_sentence(self) -> None:
        pairs = gd.synthetic_pairs(self.rows, "val", 1, count=100, terms=self.terms)
        self.assertLessEqual(Counter(p["lang"] for p in pairs)["vi"], 100)
        more = gd.synthetic_pairs(self.rows, "train", 1, per_sentence=2, terms=self.terms)
        per_target = Counter((p["target"]) for p in more if p["error"])
        self.assertLessEqual(max(per_target.values()), 2)

    def test_pairs_load_as_gec_examples(self) -> None:
        pairs = gd.synthetic_pairs(self.rows, "train", 1, terms=self.terms)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "grammar_train.jsonl"
            gd.fp.write_jsonl(path, pairs)
            examples = tc.load_examples([path])
        self.assertEqual({ex.mode for ex in examples}, {tc.GEC})
        example = next(ex for ex in examples if "1.234" in ex.source)
        formatted = tc.format_seq2seq(example)
        self.assertTrue(formatted.source.startswith("gec vi: "))
        self.assertIn("<N0>", formatted.source)
        self.assertNotIn("1.234", formatted.target)

    def test_check_pair_rejects_number_or_term_change(self) -> None:
        terms = ["doanh thu thuần"]
        self.assertFalse(gd.check_pair({"source": "Doanh thu 12 tỷ.", "target": "Doanh thu 13 tỷ."},
                                       terms))
        self.assertFalse(gd.check_pair({"source": "doanh thu thuế tăng.",
                                        "target": "doanh thu thuần tăng."}, terms))
        self.assertTrue(gd.check_pair({"source": "các những doanh thu thuần.",
                                       "target": "các doanh thu thuần."}, terms))


class ExternalTests(unittest.TestCase):
    def test_external_reason(self) -> None:
        target = "Hôm nay công ty tổ chức đại hội cổ đông thường niên."
        self.assertEqual(gd.external_reason(target.lower(), target, "vi"), "punct_case_only")
        self.assertEqual(gd.external_reason(target[:-1], target, "vi"), "punct_case_only")
        self.assertIsNone(gd.external_reason(target[:-1], target, "vi", punct_case=True))
        self.assertEqual(gd.external_reason("Năm 2023 công ty có lãi lớn.",
                                            "Năm 2024 công ty có lãi lớn.", "vi"),
                         "numbers_changed")
        self.assertEqual(gd.external_reason("Ngắn quá.", "Ngắn quá.", "vi"), "length")
        self.assertIsNone(gd.external_reason("Hôm nay cong ty tổ chức đại hội cổ đông.",
                                             "Hôm nay công ty tổ chức đại hội cổ đông.", "vi"))

    def test_bmd_candidates(self) -> None:
        targets = [f"Câu thử nghiệm số {i} có đủ năm từ trở lên." for i in range(400)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vi.train.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["input", "output"])
                for target in targets:
                    writer.writerow([target, target])
                    writer.writerow([target.replace("thử", "thữ"), target])
                    writer.writerow([target.replace("thử", "THỬ"), target])
            dropped: Counter = Counter()
            rows = gd.bmd_candidates(path, 7, dropped)
        self.assertEqual(len(rows), len(targets))
        self.assertEqual(dropped["bmd1905:punct_case_only"], len(targets))
        share = sum(r["source"] == r["target"] for r in rows) / len(rows)
        self.assertAlmostEqual(share, gd.UNCHANGED_SHARE, delta=0.06)
        self.assertTrue(all("THỬ" not in r["source"] for r in rows))

    def test_m2_to_pairs(self) -> None:
        m2 = (
            "S I do n't like this book , it 's too long .\n"
            "A 4 5|||R:DET|||that|||REQUIRED|||-NONE-|||0\n"
            "A 6 7|||R:PUNCT|||.|||REQUIRED|||-NONE-|||0\n"
            "A 6 6|||M:OTHER|||ignored|||REQUIRED|||-NONE-|||1\n"
            "\n"
            "S A well - known company .\n"
            "A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n"
            "\n"
            "S He go to school .\n"
            "A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0\n"
            "A 2 3|||U:PREP|||-NONE-|||REQUIRED|||-NONE-|||0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.m2"
            path.write_text(m2, encoding="utf-8")
            blocks = list(gd.read_m2(path))
        self.assertEqual(len(blocks), 3)
        pairs = [(gd.detokenize(t), gd.detokenize(gd.apply_m2(t, e))) for t, e in blocks]
        self.assertEqual(pairs[0], ("I don't like this book, it's too long.",
                                    "I don't like that book. it's too long."))
        self.assertEqual(pairs[1], ("A well-known company.", "A well-known company."))
        self.assertEqual(pairs[2], ("He go to school.", "He goes school."))

    def test_bea_sources_never_use_dev(self) -> None:
        for spec in gd.BEA.values():
            self.assertIn("train", spec["m2"])
            self.assertNotIn("dev", spec["m2"])


class DecontaminationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        pool = base / "fingram_pool_test_vi.jsonl"
        gd.fp.write_jsonl(pool, [{"id": "p1", "lang": "vi", "text": "Báo cáo tài chính hợp nhất "
                                  "đã phản ánh trung thực và hợp lý tình hình tài chính của Ngân "
                                  "hàng."}])
        lines = base / "val_vi.jsonl"
        gd.fp.write_jsonl(lines, [{"id": "vi_l1_light", "lang": "vi",
                                   "target": "kết quả hoạt động kinh doanh và"}])
        context = base / "val_context_targets.jsonl"
        gd.fp.write_jsonl(context, [{"id": "vi_l1_light",
                                     "prev_target": "trên các khía cạnh trọng yếu",
                                     "next_target": "lưu chuyển tiền tệ hợp nhất cho năm"}])
        english = base / "testB_en.jsonl"
        gd.fp.write_jsonl(english, [{"id": "en_t1_light", "lang": "en",
                                     "target": "results of operations for the year. The Board of "
                                               "Directors approved the"}])
        scan = base / "scan_crops.jsonl"
        gd.fp.write_jsonl(scan, [{"id": "s1", "set": "scan", "lang": "vi",
                                  "ocr_proxy": "Ban Tổng Giảm đốc Công ty chịu trách nhiệm lập "
                                               "bảo cáo tải chính hợp nhất"}])
        self.index = gd.EvalIndex.build([pool, lines, context, english, scan])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    @staticmethod
    def rows(texts: list[str], lang: str = "vi") -> list[dict]:
        return [{"lang": lang, "source": "x", "target": text} for text in texts]

    def test_target_items_kinds_and_languages(self) -> None:
        self.assertEqual(self.index.target_counts(),
                         {"vi": {"proxy": 1, "standard": 4}, "en": {"standard": 1}})

    def test_plan_rules_first(self) -> None:
        rows = self.rows([
            "Theo ý kiến chúng tôi, báo cáo tài chính hợp nhất đã phản ánh trung thực và hợp lý "
            "tình hình tài chính.",
            "Báo cáo tài chính hợp nhất đã phản ánh trung thực và hợp lý tình hình tài chính của "
            "ngân hàng",
            "Chúng tôi trình bày kết quả hoạt động kinh doanh và dòng tiền trong năm.",
            "Ban Tổng Giám đốc Công ty chịu trách nhiệm lập báo cáo tài chính hợp nhất.",
            "Doanh thu thuần tăng 12% nhờ mở rộng mạng lưới chi nhánh.",
        ])
        dropped: Counter = Counter()
        kept = self.index.filter(rows, ("target",), dropped, "t:")
        self.assertEqual([r["target"] for r in kept], [rows[4]["target"]])
        self.assertEqual(dropped, Counter({"t:window8": 1, "t:exact": 1,
                                           "t:contained_short": 1, "t:proxy_ratio": 1}))

    def test_source_field_is_checked(self) -> None:
        rows = [{"lang": "vi", "source": "Chúng tôi trình bày kết quả hoạt động kinh doanh và "
                                         "dòng tiền.",
                 "target": "Chúng tôi trình bày kết quả hoạt động sản xuất và dòng tiền."}]
        self.assertEqual(self.index.filter(rows, ("target",)), rows)
        self.assertEqual(self.index.filter(rows, ("source", "target")), [])

    def test_containment_across_sentences_of_a_paragraph(self) -> None:
        pieces = ["The statements present the financial position and the results of "
                  "operations for the year.", "The Board of Directors approved the plan in May."]
        rows = [{"lang": "en", "source": text, "target": text, "paragraph_id": "d_00001",
                 "paragraph": pieces, "position": index} for index, text in enumerate(pieces)]
        alone = [{key: row[key] for key in ("lang", "source", "target")} for row in rows]
        self.assertEqual(self.index.filter(alone, ("target",)), alone)
        dropped: Counter = Counter()
        self.assertEqual(self.index.filter(rows, ("target",), dropped), [])
        self.assertEqual(dropped, Counter({"window8": 2}))

    def test_stricter_rules_kept(self) -> None:
        dropped: Counter = Counter()
        # 8-gram vắt từ dòng đích sang dòng dưới: không luật nào của mục 4.4 bắt được.
        rows = self.rows(["Ông A cho biết hoạt động kinh doanh và lưu chuyển tiền tệ đều ổn định "
                          "trong năm."])
        self.assertEqual(self.index.filter(rows, ("target",), dropped, ""), [])
        self.assertEqual(dropped, Counter({"ngram8": 1}))

    def test_first_clean_tops_up_in_pool_order(self) -> None:
        pool = []
        for i in range(2500):
            text = (f"Chúng tôi trình bày kết quả hoạt động kinh doanh và mục {i}." if i % 3 == 0
                    else f"Dòng thử nghiệm số {i} có đủ năm từ trở lên.")
            pool.append({"id": f"r{i}", "lang": "vi", "source": text, "target": text})
        clean = [row for row in pool if "kết quả" not in row["target"]]
        dropped: Counter = Counter()
        decontaminated: Counter = Counter()
        kept, scanned = gd.first_clean(pool, 1200, self.index, dropped, decontaminated, "b:")
        self.assertEqual(kept, clean[:1200])
        self.assertGreater(scanned, 1560)
        self.assertEqual(set(decontaminated), {"b:contained_short"})
        small, _ = gd.first_clean(pool, 10, self.index, Counter(), Counter(), "b:")
        self.assertEqual(small, clean[:10])

    def test_report_lines_fold_ligatures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            extract = Path(tmp) / "extract"
            gd.fp.write_jsonl(extract / "A_2024_BCTN_EN.lines.jsonl", [
                {"page": 1, "gate": None, "target": "The \ufb01nancial e\ufb00ect of \ufb02ows"}])
            lines = gd.document_lines("A_2024_BCTN_EN", extract, Path(tmp) / "base")
        self.assertEqual([line["target"] for line in lines], ["The financial effect of flows"])

    def test_cap_clusters(self) -> None:
        texts = [f"Báo cáo tài chính hợp nhất cho năm tài chính kết thúc ngày 31 tháng {m}."
                 for m in (10, 11, 12)] * 2 + ["Một câu khác hẳn về chiến lược phát triển."]
        keep = gd.cap_clusters(texts, cap=3)
        self.assertEqual(keep, [True, True, True, False, False, False, True])

    def test_eval_files_cover_targets(self) -> None:
        names = {path.name for path in gd.eval_files()}
        for name in ("fingram_pool_test_vi.jsonl", "fingram_pool_dev_en.jsonl", "testB_vi.jsonl",
                     "val_en.jsonl", "scan_crops.jsonl", "vi_test.jsonl", "en_test.jsonl",
                     "scan_eval_vi.jsonl", "scan_app_vi.jsonl", "fingram_test_vi.jsonl"):
            if (DATA_V2 / name).exists() or (ROOT / "data" / name).exists():
                self.assertIn(name, names)
        self.assertFalse(any("manifest" in name or "ocr_features" in name for name in names))

    @unittest.skipUnless((DATA_V2 / "scan_crops.jsonl").exists(), "chưa có tập đích")
    def test_targets_cover_decontam_targets(self) -> None:
        mine = {(item["lang"], item["kind"], item["text"])
                for item in gd.target_items(gd.eval_files())}
        theirs = {(item["lang"], item["kind"], item["text"]) for item in gd.dc.target_items()}
        self.assertEqual(theirs - mine, set())


class AssemblyTests(unittest.TestCase):
    def test_allocate_language(self) -> None:
        syn = [{"id": f"s{i}"} for i in range(30)]
        ext = [{"id": f"e{i}"} for i in range(100)]
        self.assertEqual(len(gd.allocate_language(syn, ext, 50, 0.6)), 50)
        self.assertEqual(sum(r["id"][0] == "s" for r in gd.allocate_language(syn, ext, 50, 0.6)), 30)
        mix = gd.allocate_language(syn, ext, 50, 0.4, external_max=10)
        self.assertEqual(Counter(r["id"][0] for r in mix), Counter({"s": 30, "e": 10}))

    def test_ordered_synthetic_keeps_ratio_in_prefix(self) -> None:
        rows = [{"id": f"e{i}", "error": {"type": "x"}} for i in range(65)] + [
            {"id": f"c{i}", "error": None} for i in range(35)]
        ordered = gd.ordered_synthetic(rows, 1)
        self.assertEqual(sum(r["error"] is None for r in ordered[:20]), 7)

    def test_llm_subset_proportional(self) -> None:
        rows = [{"id": f"{lang}{origin}{i}", "lang": lang, "origin": origin}
                for lang, origin, n in (("vi", "a", 60), ("vi", "b", 40), ("en", "c", 100))
                for i in range(n)]
        subset = gd.llm_subset(rows, 100, 3)
        counts = Counter((r["lang"], r["origin"]) for r in subset)
        self.assertEqual(counts, Counter({("vi", "a"): 30, ("vi", "b"): 20, ("en", "c"): 50}))


@unittest.skipUnless((DATA_V2 / "grammar_meta.json").exists(), "chưa dựng dữ liệu ngữ pháp")
class BuiltDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = json.loads((DATA_V2 / "grammar_meta.json").read_text(encoding="utf-8"))

    def test_val_file_matches_meta(self) -> None:
        info = self.meta["files"]["val"]
        path = DATA_V2 / "grammar_val.jsonl"
        self.assertEqual(gd.fp.file_sha256(path), info["sha256"])
        rows = gd.fp.read_jsonl(path)
        self.assertEqual(len(rows), info["records"])
        val_docs = {row["doc_id"] for row in gd.read_sources(gd.SOURCES["val"])}
        self.assertTrue(all(row["doc_id"] in val_docs for row in rows))
        self.assertEqual({row["origin"] for row in rows}, {"synthetic_rule", "synthetic_copy"})
        self.assertEqual({row["split"] for row in rows}, {"val"})

    def test_train_kept_outside_repository(self) -> None:
        for key in ("train", "train_llm"):
            raw = self.meta["files"][key]["path"]
            self.assertTrue(PureWindowsPath(raw).is_absolute() or PurePosixPath(raw).is_absolute())
            path = Path(raw)
            if path.is_absolute():
                self.assertFalse(path.resolve().is_relative_to(ROOT.resolve()))
        self.assertFalse(self.meta["wi_dev_used"])

    def test_sizes(self) -> None:
        counts = self.meta["counts"]
        self.assertAlmostEqual(counts["train"]["total"], gd.TOTAL, delta=gd.TOTAL * 0.05)
        self.assertEqual(counts["train_llm"]["total"], gd.LLM_TOTAL)


if __name__ == "__main__":
    unittest.main()
