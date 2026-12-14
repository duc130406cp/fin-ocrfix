"""Unit tests cho src/fingram_build.py: chèn lỗi bằng luật, lấy mẫu theo tầng, ứng viên, M2, assemble."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fingram_build as fb  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"
PROSE_VI = [
    "Công ty đã triển khai các chương trình đào tạo cho toàn bộ cán bộ nhân viên trong năm.",
    "Tuy thị trường gặp nhiều khó khăn, nhưng doanh nghiệp vẫn duy trì được tăng trưởng ổn định.",
    "Báo cáo tài chính hợp nhất được kiểm toán bởi một công ty kiểm toán độc lập có uy tín.",
    "Ngoài ra, Công ty luôn tập trung vào việc nâng cao chất lượng sản phẩm và dịch vụ.",
    "Những nỗ lực này giúp doanh nghiệp giữ vững vị thế trên thị trường trong nước.",
]
PROSE_EN = [
    "The Company has achieved an increase in revenue thanks to many new customers this year.",
    "However, the Bank continued to focus on digital transformation and risk management.",
    "There are several factors that affect the business results of the Group in the period.",
    "These policies are applied consistently in accordance with the accounting standards.",
    "The Board of Directors has approved a plan to expand operations in order to grow.",
]


def pool_row(index: int, text: str, lang: str, tags: list[str] | None = None) -> dict:
    return {"id": f"fg_test_{lang}_{index:04d}", "split": "test", "lang": lang,
            "doc_id": f"D{index % 4}_2024_BCTN_{lang.upper()}", "company": f"D{index % 4}",
            "text": text, "tags": tags or []}


def synthetic_pool(lang: str, size: int = 500) -> list[dict]:
    prose = PROSE_VI if lang == "vi" else PROSE_EN
    rows = []
    for index in range(size):
        if index % 5 == 4:
            rows.append(pool_row(index, f"Thông tư số {index}/2024/TT-BTC ngày 1/1/2024", lang,
                                 ["heading", "legal"]))
        else:
            base = prose[index % len(prose)]
            rows.append(pool_row(index, base[:-1] + f" {'mới' if lang == 'vi' else 'again'} {index}.",
                                 lang))
    return rows


class TokenTests(unittest.TestCase):
    def test_tokenize_keeps_numbers_and_splits_punctuation(self) -> None:
        self.assertEqual(fb.tokenize("Revenue rose 1,234.5 billion, up 12%."),
                         ["Revenue", "rose", "1,234.5", "billion", ",", "up", "12", "%", "."])
        self.assertEqual(fb.tokenize("Lợi nhuận đạt 68.425.600 đồng."),
                         ["Lợi", "nhuận", "đạt", "68.425.600", "đồng", "."])

    def test_protected_spans_cover_numbers_terms_and_names(self) -> None:
        text = "Doanh thu thuần của Vicostone đạt 100 tỷ đồng."
        spans = fb.protected_spans(text, "vi", ["doanh thu thuần", "tỷ đồng"])
        covered = {text[a:b] for a, b in spans}
        self.assertTrue({"Doanh thu thuần", "Vicostone", "100", "tỷ đồng"} <= covered)
        self.assertTrue(fb.overlaps(2, 3, spans))
        self.assertFalse(fb.overlaps(text.index("của"), text.index("của") + 3, spans))


class RuleTests(unittest.TestCase):
    def edits(self, text: str, lang: str) -> dict[str, str]:
        return {edit.rule: fb.apply_edit(text, edit) for edit in fb.rule_edits(text, lang, [])}

    def test_vi_finance_patterns(self) -> None:
        self.assertEqual(self.edits(PROSE_VI[1], "vi")["vi_tuy_nen"],
                         "Tuy thị trường gặp nhiều khó khăn, nên doanh nghiệp vẫn duy trì được tăng "
                         "trưởng ổn định.")
        self.assertIn("đã kiểm toán bởi", self.edits(PROSE_VI[2], "vi")["vi_da_boi"])
        self.assertIn("các những chương trình", self.edits(PROSE_VI[0], "vi")["vi_cac_nhung"])
        edits = self.edits(PROSE_VI[3], "vi")
        self.assertTrue(edits["vi_marker_comma"].startswith("Ngoài ra Công ty"))
        self.assertIn("tập trung về", edits["vi_preposition"])
        self.assertIn("nổ lực", self.edits(PROSE_VI[4], "vi")["vi_spelling"])
        text = "Kết quả kiểm tra nội bộ cho thấy hệ thống kiểm soát hoạt động hiệu quả."
        self.assertTrue(self.edits(text, "vi")["vi_qua_cho_thay"].startswith("Qua kết quả"))
        text = "Lợi nhuận của Công ty năm nay tăng mạnh so với kế hoạch đề ra."
        self.assertIn("của Công ty của năm", self.edits(text, "vi")["vi_cua_cua"])

    def test_en_categories(self) -> None:
        edits = self.edits(PROSE_EN[0], "en")
        self.assertIn("The Company have achieved", edits["en_agreement"])
        self.assertIn("has achieve ", edits["en_verb_form"])
        self.assertIn("a increase", edits["en_article_an"])
        self.assertIn("increase of revenue", edits["en_preposition"])
        edits = self.edits(PROSE_EN[1], "en")
        self.assertTrue(edits["en_marker_comma"].startswith("However the Bank"))
        edits = self.edits(PROSE_EN[2], "en")
        self.assertTrue(edits["en_there_have"].startswith("Have several"))
        self.assertIn("several factor that", edits["en_noun_number"])
        self.assertIn("in order grow", self.edits(PROSE_EN[4], "en")["en_function_word"])

    def test_rules_never_touch_numbers_terms_or_names(self) -> None:
        text = "Các khoản phải thu khách hàng của Vicostone đạt 1.234 tỷ đồng trong năm 2024."
        for edit in fb.rule_edits(text, "vi", ["phải thu khách hàng", "tỷ đồng"]):
            source = fb.apply_edit(text, edit)
            self.assertEqual(fb.number_words(source), fb.number_words(text))
            self.assertIn("phải thu khách hàng", source)
            self.assertIn("Vicostone", source)
        self.assertEqual(fb.rule_edits("Revenue of VND 1,200 billion in 2024 and 2023.", "en", []), [])

    def test_en_base_forms(self) -> None:
        self.assertEqual(fb.en_base("achieved"), "achieve")
        self.assertEqual(fb.en_base("continued"), "continue")
        self.assertEqual(fb.en_base("strengthened"), "strengthen")
        self.assertEqual(fb.en_base("planned"), "plan")
        self.assertIsNone(fb.en_base("completed"))
        self.assertEqual(fb.en_singular("subsidiaries"), "subsidiary")
        self.assertIsNone(fb.en_singular("business"))


class SampleTests(unittest.TestCase):
    def test_strata_are_disjoint_sized_and_deterministic(self) -> None:
        for lang in fb.LANGS:
            pool = synthetic_pool(lang)
            first = fb.assign_strata(pool, "test", lang, 7, [])
            second = fb.assign_strata(list(reversed(pool)), "test", lang, 7, [])
            self.assertEqual([(r["id"], r["stratum"]) for r in first],
                             [(r["id"], r["stratum"]) for r in second])
            self.assertEqual(len({r["id"] for r in first}), len(pool))
            counts = Counter(r["stratum"] for r in first)
            self.assertEqual(counts["llm"], 56)
            self.assertEqual(counts["rule"], 42)
            self.assertEqual(counts["correct"], 120)
            self.assertEqual(counts["natural"], len(pool) - 218)
            correct = [r for r in first if r["stratum"] == "correct"]
            self.assertGreaterEqual(sum(bool(r["strange"]) for r in correct), 36)
            types = Counter(r["assigned_type"] for r in first if r["stratum"] == "llm")
            self.assertLessEqual(max(types.values()) - min(types.values()), 1)
            self.assertEqual(set(types), set(fb.LLM_TYPES[lang]))
            other = fb.assign_strata(pool, "test", lang, 8, [])
            self.assertNotEqual([r["id"] for r in first if r["stratum"] == "llm"],
                                [r["id"] for r in other if r["stratum"] == "llm"])

    def test_sizes(self) -> None:
        self.assertEqual(fb.sample_sizes("test"),
                         {"llm": 56, "natural": 42, "rule": 42, "correct": 120, "strange": 36})
        self.assertEqual(fb.sample_sizes("dev"),
                         {"llm": 17, "natural": 9, "rule": 17, "correct": 60, "strange": 12})

    def test_dev_quotas_and_seed(self) -> None:
        self.assertEqual(fb.QUOTAS["dev"], {"llm": 12, "natural": 6, "rule": 12, "correct": 50})
        self.assertEqual(sum(fb.QUOTAS["dev"].values()), 80)
        self.assertNotEqual(fb.SEEDS["dev"], fb.SEEDS["test"])
        self.assertEqual(fb.parse_args(["sample", "--split", "dev"]).seed, fb.SEEDS["dev"])

    def test_dev_strata(self) -> None:
        for lang in fb.LANGS:
            pool = [{**row, "id": row["id"].replace("fg_test", "fg_dev"), "split": "dev"}
                    for row in synthetic_pool(lang, 150)]
            rows = fb.assign_strata(pool, "dev", lang, fb.SEEDS["dev"], [])
            counts = Counter(r["stratum"] for r in rows)
            self.assertEqual((counts["llm"], counts["rule"], counts["correct"]), (17, 17, 60))
            self.assertEqual(counts["natural"], 150 - 94)
            correct = [r for r in rows if r["stratum"] == "correct"]
            self.assertGreaterEqual(sum(bool(r["strange"]) for r in correct), 12)


class CandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assignments = {lang: fb.assign_strata(synthetic_pool(lang), "test", lang, 7, [])
                            for lang in fb.LANGS}

    def first(self, lang: str, stratum: str) -> dict:
        return next(r for r in self.assignments[lang] if r["stratum"] == stratum)

    def test_rule_and_correct_candidates(self) -> None:
        candidates, rejected = fb.build_candidates(self.assignments, "test", 7)
        self.assertEqual(rejected, [])
        rule = next(c for c in candidates if c["stratum"] == "rule")
        edit = rule["edits"][0]
        self.assertNotEqual(rule["source"], rule["target"])
        start, end = edit["source_span"]
        self.assertEqual(rule["source"][start:end], edit["source_text"])
        start, end = edit["target_span"]
        self.assertEqual(rule["target"][start:end], edit["target_text"])
        keys = {"id", "split", "lang", "doc_id", "company", "stratum", "source", "target", "types",
                "origin", "seed"}
        self.assertTrue(all(keys <= set(c) for c in candidates))

    def test_manual_items_are_checked(self) -> None:
        llm = self.first("en", "llm")
        natural = self.first("vi", "natural")
        good = {"id": llm["id"], "origin": "llm", "types": [llm["assigned_type"]],
                "source": llm["text"].replace("The ", "A ", 1), "target": llm["text"]}
        wrong_number = {**good, "source": good["source"].replace("again", "again 9")}
        fill = {"id": natural["id"], "origin": "llm_fill", "types": ["spelling"],
                "source": natural["text"].replace("nỗ lực", "nổ lực"), "target": natural["text"]}
        unchanged = {"id": natural["id"], "origin": "natural", "types": ["spelling"],
                     "source": natural["text"], "target": natural["text"]}
        candidates, rejected = fb.build_candidates(self.assignments, "test", 7, [good])
        self.assertEqual(rejected, [])
        self.assertTrue(any(c["origin"] == "llm" for c in candidates))
        _, rejected = fb.build_candidates(self.assignments, "test", 7, [wrong_number])
        self.assertIn("numbers", rejected[0]["problems"])
        _, rejected = fb.build_candidates(self.assignments, "test", 7, [unchanged])
        self.assertIn("no_change", rejected[0]["problems"])
        wrong_type = {**good, "types": ["spelling" if llm["assigned_type"] != "spelling" else "article"]}
        _, rejected = fb.build_candidates(self.assignments, "test", 7, [wrong_type])
        self.assertIn("assigned_type", rejected[0]["problems"])
        if "nổ lực" in fill["source"]:
            _, rejected = fb.build_candidates(self.assignments, "test", 7, [fill])
            self.assertEqual(rejected, [])


class AssembleTests(unittest.TestCase):
    def test_m2_block(self) -> None:
        self.assertEqual(fb.m2_block("It is fine .", ["It is fine ."], []),
                         "S It is fine .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n")
        block = fb.m2_block("He go home.", ["He goes home.", "He went home."], ["verb_tense"])
        self.assertEqual(block.splitlines(), [
            "S He go home .",
            "A 1 2|||verb_tense|||goes|||REQUIRED|||-NONE-|||0",
            "A 1 2|||verb_tense|||went|||REQUIRED|||-NONE-|||1",
        ])
        self.assertEqual(fb.m2_block("It it works.", ["It works."], ["sentence_structure"]).splitlines()[1],
                         "A 1 2|||sentence_structure|||-NONE-|||REQUIRED|||-NONE-|||0")

    def test_assemble_keeps_quotas_in_rank_order(self) -> None:
        assignments = {lang: fb.assign_strata(synthetic_pool(lang), "test", lang, 7, [])
                       for lang in fb.LANGS}
        manual = []
        for lang in fb.LANGS:
            for row in assignments[lang]:
                if row["stratum"] == "llm":
                    manual.append({"id": row["id"], "origin": "llm", "types": [row["assigned_type"]],
                                   "source": row["text"][:-1] + " .", "target": row["text"]})
                elif row["stratum"] == "natural" and row["rank"] < 42:
                    natural = row["rank"] % 2 == 1
                    manual.append({"id": row["id"], "origin": "natural" if natural else "llm_fill",
                                   "types": ["punctuation"],
                                   "source": row["text"] if natural else row["text"] + " ,",
                                   "target": row["text"] + "." if natural else row["text"]})
        candidates, rejected = fb.build_candidates(assignments, "test", 7, manual)
        self.assertEqual(rejected, [])
        decisions = {c["id"]: {"id": c["id"], "accepted": c["rank"] % 7 != 3} for c in candidates}
        with tempfile.TemporaryDirectory() as directory:
            meta = fb.assemble(candidates, decisions, "test", 7, Path(directory))
            for lang in fb.LANGS:
                rows = [json.loads(line) for line in
                        (Path(directory) / f"fingram_test_{lang}.jsonl").open(encoding="utf-8")]
                self.assertEqual(len(rows), 200)
                self.assertEqual(set(rows[0]), {"id", "lang", "doc_id", "source", "references",
                                                "types", "origin"})
                self.assertEqual(meta["counts"][lang]["strata"],
                                 {"llm": 40, "natural": 30, "rule": 30, "correct": 100})
                self.assertGreaterEqual(meta["counts"][lang]["strange"], 30)
                natural = [r for r in rows if r["origin"] in ("natural", "llm_fill")]
                self.assertEqual(Counter(r["origin"] for r in natural)["natural"],
                                 sum(1 for rank in range(1, 42, 2) if rank % 7 != 3))
                m2 = (Path(directory) / f"fingram_test_{lang}.m2").read_text(encoding="utf-8")
                self.assertEqual(m2.count("\nS ") + m2.startswith("S "), 200)
                self.assertEqual(meta["files"][f"fingram_test_{lang}.m2"],
                                 fb.file_sha256(Path(directory) / f"fingram_test_{lang}.m2"))
            self.assertTrue((Path(directory) / "fingram_test_meta.json").exists())

    def test_assemble_dev_keeps_dev_quotas(self) -> None:
        pools = {lang: [{**row, "id": row["id"].replace("fg_test", "fg_dev"), "split": "dev"}
                        for row in synthetic_pool(lang, 150)] for lang in fb.LANGS}
        seed = fb.SEEDS["dev"]
        assignments = {lang: fb.assign_strata(pools[lang], "dev", lang, seed, [])
                       for lang in fb.LANGS}
        manual = []
        for lang in fb.LANGS:
            for row in assignments[lang]:
                if row["stratum"] == "llm":
                    manual.append({"id": row["id"], "origin": "llm", "types": [row["assigned_type"]],
                                   "source": row["text"][:-1] + " .", "target": row["text"]})
                elif row["stratum"] == "natural" and row["rank"] < 9:
                    manual.append({"id": row["id"], "origin": "llm_fill", "types": ["punctuation"],
                                   "source": row["text"] + " ,", "target": row["text"]})
        candidates, rejected = fb.build_candidates(assignments, "dev", seed, manual)
        self.assertEqual(rejected, [])
        self.assertTrue(all(c["split"] == "dev" and c["seed"] == seed for c in candidates))
        decisions = {c["id"]: {"id": c["id"], "accepted": True} for c in candidates}
        with tempfile.TemporaryDirectory() as directory:
            meta = fb.assemble(candidates, decisions, "dev", seed, Path(directory))
            for lang in fb.LANGS:
                self.assertEqual(meta["counts"][lang]["strata"],
                                 {"llm": 12, "natural": 6, "rule": 12, "correct": 50})
                self.assertEqual(meta["counts"][lang]["total"], 80)
                self.assertEqual(meta["shortfall"][lang], {})
            self.assertTrue((Path(directory) / "fingram_dev_meta.json").exists())


class NumberCheckTests(unittest.TestCase):
    def test_signed_numbers_keep_order_and_sign(self) -> None:
        self.assertEqual(fb.signed_numbers("Lỗ (1.250) và -5, năm 2023-2024, còn - 7"),
                         ["-1.250", "-5", "2023", "2024", "-7"])
        self.assertEqual(fb.signed_numbers("từ 2023 - 2024"), ["2023", "2024"])
        # Sắp xếp không dấu (number_words) bỏ sót cả hai lỗi dưới đây.
        self.assertEqual(fb.number_words("A 5 B 10"), fb.number_words("A 10 B 5"))
        self.assertNotEqual(fb.signed_numbers("A 5 B 10"), fb.signed_numbers("A 10 B 5"))
        self.assertEqual(fb.number_words("lỗ (5)"), fb.number_words("lỗ 5"))
        self.assertTrue(fb.reference_problems("lỗ (5) tỷ", ["lỗ 5 tỷ"]))
        self.assertFalse(fb.reference_problems("lỗ (5) tỷ", ["khoản lỗ (5) tỷ"]))

    def test_assemble_revalidates_arbiter_references(self) -> None:
        assignments = {lang: fb.assign_strata(synthetic_pool(lang), "test", lang, 7, [])
                       for lang in fb.LANGS}
        candidates, _ = fb.build_candidates(assignments, "test", 7)
        decisions = {c["id"]: {"id": c["id"], "accepted": True} for c in candidates}
        rule = [c for c in candidates if c["lang"] == "vi" and c["stratum"] == "rule"]
        rule.sort(key=lambda c: c["rank"])
        bad, reversed_ = rule[0], rule[1]
        decisions[bad["id"]]["references"] = [bad["target"] + " (12)"]
        excluded = {reversed_["id"]: ["exact"]}
        with tempfile.TemporaryDirectory() as directory:
            meta = fb.assemble(candidates, decisions, "test", 7, Path(directory),
                               excluded=excluded)
            rows = [json.loads(line) for line in
                    (Path(directory) / "fingram_test_vi.jsonl").open(encoding="utf-8")]
        ids = {r["id"] for r in rows}
        self.assertNotIn(bad["id"], ids)
        self.assertNotIn(reversed_["id"], ids)
        self.assertEqual(meta["dropped_after_validation"]["vi"],
                         {"numbers": 1, "reverse_decontam": 1})
        self.assertEqual(meta["counts"]["vi"]["strata"]["rule"], 30)
        self.assertTrue(all(not fb.reference_problems(r["source"], r["references"])
                            for r in rows))


def verdict(item_id: str, decision: str, type_: str) -> dict:
    return {"id": item_id, "verdict": decision, "type": type_, "reason": ""}


class ValidateTests(unittest.TestCase):
    def candidates(self) -> list[dict]:
        rows = []
        for index, types in enumerate([["article"], ["spelling"], [], ["noun_number"], [],
                                       ["verb_tense"], ["phrase_structure"]]):
            rows.append({"id": f"c{index}", "lang": "en" if index % 2 else "vi",
                         "stratum": "rule" if types else "correct", "types": types,
                         "source": f"source {index}", "target": f"target {index}"})
        return rows

    def test_type_agrees(self) -> None:
        self.assertTrue(fb.type_agrees([], "none"))
        self.assertFalse(fb.type_agrees([], "phrase"))
        self.assertTrue(fb.type_agrees(["sentence_structure"], "run_on"))
        self.assertTrue(fb.type_agrees(["noun_number"], "number_form"))
        self.assertFalse(fb.type_agrees(["noun_number"], "agreement"))
        self.assertEqual(set(fb.TYPE_MATCH), set(fb.TYPES))
        self.assertTrue(all(set(v) <= set(fb.VALIDATOR_TYPES) for v in fb.TYPE_MATCH.values()))

    def test_cohen_kappa(self) -> None:
        self.assertEqual(fb.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]), 1.0)
        self.assertEqual(fb.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)
        self.assertEqual(fb.cohen_kappa(list("aaab"), list("aaba")), round((0.5 - 0.625) / 0.375, 4))
        self.assertIsNone(fb.cohen_kappa(["a", "a"], ["a", "a"]))
        with self.assertRaises(ValueError):
            fb.cohen_kappa(["a"], [])

    def test_routes_and_reasons(self) -> None:
        candidates = self.candidates()
        val_a = {r["id"]: r for r in [
            verdict("c0", "accept", "article"), verdict("c1", "accept", "function_word"),
            verdict("c2", "accept", "none"), verdict("c3", "reject", "number_form"),
            verdict("c4", "accept", "none"), verdict("c5", "accept", "tense_aspect"),
            verdict("c6", "accept", "function_word")]}
        val_b = {r["id"]: r for r in [
            verdict("c0", "accept", "article"), verdict("c1", "accept", "spelling"),
            verdict("c2", "reject", "phrase"), verdict("c3", "reject", "number_form"),
            verdict("c4", "accept", "none"), verdict("c5", "reject", "tense_aspect"),
            verdict("c6", "accept", "function_word")]}
        arbitration = {
            "c1": {"id": "c1", "decision": "accept", "references": ["target 1", "other 1"],
                   "types": ["spelling"]},
            "c2": {"id": "c2", "decision": "reject", "reason": "correct_has_error"},
        }
        decisions, report = fb.validate(candidates, val_a, val_b, arbitration)
        rows = {row["id"]: row for row in decisions}
        self.assertEqual({k for k, v in rows.items() if v["accepted"]}, {"c0", "c1", "c4"})
        self.assertEqual(rows["c1"]["references"], ["target 1", "other 1"])
        self.assertEqual(rows["c3"]["reason"], "both_rejected")
        self.assertEqual(rows["c5"]["reason"], "not_arbitrated")
        self.assertEqual(rows["c6"]["reason"], "not_arbitrated")
        self.assertEqual(report["rejects"], {"both_rejected": 1, "not_arbitrated": 2,
                                             "correct_has_error": 1})
        self.assertEqual(report["arbitrated"], 4)
        self.assertEqual(report["routes"], {"accepted_arbiter": 1, "accepted_validators": 2,
                                            "rejected_arbiter": 3, "rejected_validators": 1})
        self.assertEqual(report["kappa_before_arbitration"]["all"]["n"], 7)
        with self.assertRaises(ValueError):
            fb.validate(candidates, val_a, val_b, {**arbitration, "c0": {"decision": "accept"}})
        with self.assertRaises(ValueError):
            fb.validate(candidates, val_a, val_b,
                        {"c1": {"decision": "reject", "reason": "dislike"}})
        with self.assertRaises(ValueError):
            fb.validate(candidates, {k: v for k, v in val_a.items() if k != "c0"}, val_b, {})

    def test_instruction_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index in range(2):
                path = Path(directory) / f"prompt_{index}.txt"
                path.write_text(f"Validate items.\n\nCandidates (2, one per line):\n{index}\n",
                                encoding="utf-8")
                paths.append(path)
            header = fb.instruction_header(paths)
            self.assertEqual(header["text"], "Validate items.")
            self.assertEqual(header["files"], 2)
            paths[1].write_text("Other.\n\nCandidates (1):\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                fb.instruction_header(paths)
        self.assertIsNone(fb.instruction_header([]))

    def test_assemble_writes_spotcheck_and_validation(self) -> None:
        assignments = {lang: fb.assign_strata(synthetic_pool(lang), "test", lang, 7, [])
                       for lang in fb.LANGS}
        candidates, _ = fb.build_candidates(assignments, "test", 7)
        decisions = {c["id"]: {"id": c["id"], "accepted": True} for c in candidates}
        with tempfile.TemporaryDirectory() as directory:
            sheet_dir = Path(directory) / "spotcheck"
            meta = fb.assemble(candidates, decisions, "test", 7, Path(directory),
                               validation={"rejects": {}}, spotcheck_dir=sheet_dir)
            again = fb.spotcheck_rows(
                {lang: [json.loads(line) for line in
                        (Path(directory) / f"fingram_test_{lang}.jsonl").open(encoding="utf-8")]
                 for lang in fb.LANGS}, "test", 7)
            sheet = sheet_dir / "fingram_test.csv"
            with sheet.open(encoding="utf-8", newline="") as stream:
                rows = list(fb.csv.DictReader(stream))
            self.assertEqual(tuple(rows[0]), fb.SPOTCHECK_FIELDS)
            self.assertEqual([r["id"] for r in rows], [r["id"] for r in again])
            for lang in fb.LANGS:
                total = meta["counts"][lang]["total"]
                self.assertEqual(sum(r["lang"] == lang for r in rows), -(-total // 10))
            self.assertEqual(meta["validation"], {"rejects": {}})
            self.assertEqual(meta["files"]["spotcheck/fingram_test.csv"], fb.file_sha256(sheet))


@unittest.skipUnless((DATA_V2 / "fingram_pool_test_vi.jsonl").exists(), "pool chưa có")
class PoolTests(unittest.TestCase):
    def test_real_pool_assignments(self) -> None:
        for lang in fb.LANGS:
            rows = fb.assign_strata(fb.read_jsonl(fb.pool_path("test", lang)), "test", lang,
                                    fb.SEEDS["test"])
            counts = Counter(r["stratum"] for r in rows)
            self.assertEqual((counts["llm"], counts["rule"], counts["correct"]), (56, 42, 120))
            for row in rows:
                if row["stratum"] == "rule":
                    source = fb.apply_edit(row["text"], row["edit"])
                    self.assertEqual(fb.number_words(source), fb.number_words(row["text"]))

    @unittest.skipUnless((DATA_V2 / "fingram_pool_dev_vi.jsonl").exists(), "pool dev chưa có")
    def test_real_dev_pool_assignments(self) -> None:
        for lang in fb.LANGS:
            pool = fb.read_jsonl(fb.pool_path("dev", lang))
            rows = fb.assign_strata(pool, "dev", lang, fb.SEEDS["dev"])
            counts = Counter(r["stratum"] for r in rows)
            self.assertEqual((counts["llm"], counts["rule"], counts["correct"]), (17, 17, 60))
            self.assertGreaterEqual(counts["natural"], 9)
            self.assertTrue(all(r["id"].startswith(f"fg_dev_{lang}_") for r in rows))


if __name__ == "__main__":
    unittest.main()
