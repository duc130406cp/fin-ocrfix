"""Unit tests cho src/decontam.py: chuẩn hóa, luật theo dòng, luật nội dung chứa, gom cụm, cỡ RQ3b."""

from __future__ import annotations

import json
import math
import random
import sys
import unittest
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import decontam as dc  # noqa: E402

DATA_V2 = ROOT / "data" / "v2"


def group(gid: int, text: str, kind: str = "standard", lang: str = "vi") -> dc.TargetGroup:
    norm = dc.normalize(text)
    return dc.TargetGroup(gid, lang, kind, dc.normalize(text, digits=False), norm,
                          tuple(norm.split()), [("test_v1", f"t{gid}")])


def page(lines: list[str], doc_id: str = "X_2024_BCTN_VI") -> dc.PageText:
    row = {"page": 1, "half": None,
           "lines": [{"bbox": [0.0, float(i), 1.0, float(i + 1)], "text": text}
                     for i, text in enumerate(lines)]}
    return dc.page_text(doc_id, "vi", "train", row)


def regions_for(page_text: dc.PageText, groups: list[dc.TargetGroup]) -> list[tuple]:
    specs, index, full = dc.window_specs(groups)
    return dc.containment_regions(page_text, specs, index, full)


class NormalizeTest(unittest.TestCase):
    def test_punctuation_digits_case(self) -> None:
        self.assertEqual(dc.normalize("Doanh thu: 1.234,5 tỷ đồng (2024)."),
                         "doanh thu 0 000 0 tỷ đồng 0000")
        self.assertEqual(dc.normalize("Doanh thu: 1.234 tỷ", digits=False), "doanh thu 1 234 tỷ")

    def test_nfc_and_curly_apostrophe(self) -> None:
        decomposed = "Báo cáo"
        self.assertEqual(dc.normalize(decomposed), "báo cáo")
        self.assertEqual(dc.normalize("Company’s"), dc.normalize("Company's"))

    def test_ratio_bound_is_tight(self) -> None:
        bound = dc.ratio_bound(85)
        a = "a" * 100
        self.assertGreaterEqual(fuzz.ratio(a, "a" * math.ceil(100 * bound)), 85)
        self.assertLess(fuzz.ratio(a, "a" * math.floor(100 * bound)), 85)


class LigatureTest(unittest.TestCase):
    def test_fold_exact_code_points(self) -> None:
        self.assertEqual(dc.fold_ligatures("\ufb00\ufb01\ufb02\ufb03\ufb04\ufb05\ufb06"),
                         "fffiflffifflstst")
        self.assertEqual(dc.fold_ligatures("The \ufb01nancial e\ufb00ect"), "The financial effect")
        # Ký tự gần dải (U+FAFF, U+FB07, U+FB13) và chữ tiếng Việt giữ nguyên.
        untouched = "\ufaff\ufb07\ufb13 Lợi nhuận đạt 1.050 tỷ đồng"
        self.assertEqual(dc.fold_ligatures(untouched), untouched)

    def test_fold_keeps_normalized_form(self) -> None:
        text = "Re\ufb02ecting the \ufb01nancial e\ufb00ects"
        self.assertEqual(dc.normalize(dc.fold_ligatures(text)), dc.normalize(text))


class PairwiseTest(unittest.TestCase):
    def test_length_pruning_matches_brute_force(self) -> None:
        rng = random.Random(7)
        words = ["báo", "cáo", "tài", "chính", "năm", "công", "ty", "vốn", "lợi", "nhuận"]
        queries = [" ".join(rng.choices(words, k=rng.randint(3, 12))) for _ in range(150)]
        choices = [" ".join(rng.choices(words, k=rng.randint(3, 12))) for _ in range(60)]
        choices += queries[:10]
        bound = dc.ratio_bound(85)
        found = {(i, j) for i, j, _ in dc.pairwise_hits(queries, choices, fuzz.ratio, 85, bound,
                                                         chunk=17)}
        brute = {(i, j) for i, q in enumerate(queries) for j, c in enumerate(choices)
                 if fuzz.ratio(q, c) >= 85}
        self.assertEqual(found, brute)

    def test_explicit_length_ratio(self) -> None:
        queries = ["a b c d e f g h i j", "a b c d e"]
        choices = ["a b c d e f g h i j k l m"]
        hits = list(dc.pairwise_hits(queries, choices, fuzz.token_set_ratio, 95, 0.8))
        self.assertEqual(hits, [])
        hits = list(dc.pairwise_hits(queries, choices, fuzz.token_set_ratio, 95, 0.0))
        self.assertEqual({i for i, _, _ in hits}, {0, 1})


class LineRuleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.target = ("Báo cáo tài chính hợp nhất đã được kiểm toán bởi công ty kiểm toán độc "
                       "lập vào ngày 31 tháng 12 năm 2024")
        self.groups = [group(0, self.target),
                       group(1, "trong quả trình lập báo cáo tải chỉnh hợp nhất nảy ban tổng",
                             kind="proxy")]

    def hits(self, text: str) -> dict[str, int]:
        return dc.line_rule_hits([text], self.groups)[0]

    def test_exact_and_digits(self) -> None:
        self.assertIn("exact", self.hits(self.target.upper() + "."))
        rules = self.hits(self.target.replace("2024", "2023"))
        self.assertNotIn("exact", rules)
        self.assertIn("digits", rules)

    def test_ratio_and_partial(self) -> None:
        self.assertIn("ratio", self.hits(self.target.replace("độc lập", "độc lâp")))
        fragment = "đã được kiểm toán bởi công ty kiểm toán độc lập"
        rules = self.hits(fragment)
        self.assertIn("partial", rules)
        self.assertNotIn("ratio", rules)
        self.assertEqual(self.hits("kiểm toán độc lập"), {})

    def test_token_set_needs_length_ratio(self) -> None:
        shuffled = " ".join(reversed(self.target.split()))
        self.assertIn("token_set", self.hits(shuffled))

    def test_proxy_threshold(self) -> None:
        rules = self.hits("Trong quá trình lập báo cáo tài chính hợp nhất này, Ban Tổng")
        self.assertIn("proxy_ratio", rules)
        self.assertNotIn("ratio", rules)

    def test_unrelated_line(self) -> None:
        self.assertEqual(self.hits("Lợi nhuận sau thuế tăng mạnh nhờ mảng bán lẻ"), {})

    def test_first_rule_order(self) -> None:
        self.assertEqual(dc.first_rule({"partial": 3, "ratio": 4}), ("ratio", 4))
        self.assertIsNone(dc.first_rule({}))


class ContainmentTest(unittest.TestCase):
    target = ("Ban Tổng Giám đốc chịu trách nhiệm lập và trình bày trung thực và hợp lý báo cáo "
              "tài chính theo các chuẩn mực kế toán Việt Nam")

    def test_wrapped_target_flags_lines_inside(self) -> None:
        text = page([
            "Thông tin chung về doanh nghiệp năm nay",
            "Ban Tổng Giám đốc chịu trách nhiệm lập và trình bày",
            "trung thực và hợp lý báo cáo tài chính theo các chuẩn mực",
            "kế toán Việt Nam, Chế độ kế toán doanh nghiệp Việt Nam",
            "Rủi ro thanh khoản được quản lý chặt chẽ",
        ])
        flags = dc.flag_page_lines(text, regions_for(text, [group(0, self.target)]))
        self.assertEqual(set(flags), {1, 2})
        self.assertEqual(flags[1], ("window8", 0))

    def test_half_coverage_not_enough(self) -> None:
        words = self.target.split()
        text = page([" ".join(words[:7]) + " nhưng sau đó nội dung hoàn toàn khác hẳn",
                     "các khoản phải thu khách hàng ngắn hạn tăng"])
        self.assertEqual(regions_for(text, [group(0, self.target)]), [])

    def test_short_target_needs_full_containment(self) -> None:
        short = group(0, "Tiền và các khoản tương đương tiền")
        inside = page(["Số dư tiền và các khoản", "tương đương tiền cuối năm tăng nhẹ so với"])
        flags = dc.flag_page_lines(inside, regions_for(inside, [short]))
        self.assertEqual({rule for rule, _ in flags.values()}, {"contained_short"})
        partial = page(["Số dư tiền và các khoản tương đương cuối năm tăng nhẹ"])
        self.assertEqual(regions_for(partial, [short]), [])

    def test_tiny_target_ignored(self) -> None:
        tiny = group(0, "báo cáo tài chính")
        text = page(["báo cáo tài chính hợp nhất của công ty"])
        self.assertEqual(regions_for(text, [tiny]), [])

    def test_proxy_window_share(self) -> None:
        proxy = group(0, "thúc cùng ngày trong quả trình lập báo cáo tải chỉnh hợp nhất nảy",
                      kind="proxy")
        text = page(["kết thúc cùng ngày trong quả trình lập báo cáo tài chính năm nay"])
        flags = dc.flag_page_lines(text, regions_for(text, [proxy]))
        self.assertEqual(flags, {0: ("proxy_window5", 0)})

    def test_line_in_region(self) -> None:
        self.assertTrue(dc.line_in_region((0, 10), (5, 30, "window8", 0)))
        self.assertFalse(dc.line_in_region((0, 10), (8, 30, "window8", 0)))
        self.assertTrue(dc.line_in_region((0, 20), (5, 9, "contained_short", 0)))
        self.assertFalse(dc.line_in_region((3, 3), (0, 10, "window8", 0)))

    def test_merge_regions(self) -> None:
        merged = dc.merge_regions([(0, 5, "window8", 1), (3, 9, "window8", 1),
                                   (20, 25, "window8", 1), (0, 4, "window8", 2)])
        self.assertEqual(merged, [(0, 4, "window8", 2), (0, 9, "window8", 1),
                                  (20, 25, "window8", 1)])


class ClusterTest(unittest.TestCase):
    def test_keep_three_by_priority(self) -> None:
        base = "Công ty đã thực hiện đầy đủ các nghĩa vụ thuế với ngân sách nhà nước năm"
        texts = [f"{base} {year}" for year in range(2018, 2024)] + ["Một câu hoàn toàn khác"]
        priority = [(i, str(i)) for i in range(len(texts))]
        leaders, kept = dc.cluster_cap(texts, priority)
        self.assertEqual(kept, [True, True, True, False, False, False, True])
        self.assertEqual(set(leaders[:6]), {0})
        self.assertEqual(leaders[6], 6)

    def test_priority_decides_survivors(self) -> None:
        texts = ["Lãi cơ bản trên cổ phiếu được tính bằng lợi nhuận chia cho số cổ phiếu"] * 5
        priority = [(5 - i, str(i)) for i in range(5)]
        _, kept = dc.cluster_cap(texts, priority)
        self.assertEqual(kept, [False, False, True, True, True])


class SizeTest(unittest.TestCase):
    def test_syllables(self) -> None:
        self.assertEqual(dc.syllables("Doanh thu 1.234 tỷ đồng (tăng 5%)"), 5)

    def test_nested_prefixes(self) -> None:
        counts = [10, 10, 10, 10]
        self.assertEqual(dc.nested_prefixes((5, 20, 25, 40, 41), counts),
                         {"5": 1, "20": 2, "25": 3, "40": 4, "41": None})

    def test_overlap_score(self) -> None:
        tokens = tuple("a b c d e f g h i".split())
        present = {tokens[0:8]}
        self.assertEqual(dc.overlap_score(tokens, present.__contains__), (1, 2))
        self.assertEqual(dc.overlap_score(tokens[:6], lambda gram: True), (2, 2))
        self.assertEqual(dc.overlap_bucket(0.0), "0")
        self.assertEqual(dc.overlap_bucket(0.49), "(0,0.5)")
        self.assertEqual(dc.overlap_bucket(0.5), ">=0.5")


class TargetTest(unittest.TestCase):
    def test_group_targets_merges_members(self) -> None:
        items = [{"set": "test_v1", "id": "a_light", "lang": "vi", "text": "Báo cáo năm 2024 tốt",
                  "kind": "standard"},
                 {"set": "test_v1", "id": "a_heavy", "lang": "vi", "text": "báo cáo năm 2024 tốt.",
                  "kind": "standard"},
                 {"set": "scan_proxy", "id": "s", "lang": "vi", "text": "báo cáo năm 2024 tốt",
                  "kind": "proxy"},
                 {"set": "val", "id": "v", "lang": "vi", "text": "...", "kind": "standard"}]
        groups = dc.group_targets(items)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0].members, [("test_v1", "a_light"), ("test_v1", "a_heavy")])

    @unittest.skipUnless((DATA_V2 / "scan_crops.jsonl").exists(), "thiếu tập đích")
    def test_real_target_sets(self) -> None:
        items = dc.target_items()
        sets = {item["set"] for item in items}
        self.assertTrue({"test_v1", "dev_v1", "val", "testB", "fingram_test", "fingram_dev",
                         "scan_proxy", "scan_gold", "scan_app_proxy"} <= sets)
        self.assertTrue(all(item["text"] for item in items))


@unittest.skipUnless((DATA_V2 / "decontam_report.json").exists(), "chưa chạy apply")
class ReportTest(unittest.TestCase):
    def test_post_filter_and_floor(self) -> None:
        report = json.loads((DATA_V2 / "decontam_report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["floor"]["passed"])
        for lang in ("vi", "en"):
            post = report["post_filter"][lang]
            self.assertLess(post["max_ratio_standard_value"], dc.RATIO)
            self.assertLess(post["max_ratio_proxy_value"], dc.PROXY_RATIO)
            self.assertEqual(post["containment_hits"], 0)
        raw = (DATA_V2 / "decontam_report.json").read_bytes()
        self.assertNotIn(b"\r\n", raw)


if __name__ == "__main__":
    unittest.main()
