"""Unit tests cho src/metrics_v2.py: chỉ số v2 (đặc tả đánh giá 2.2–2.6), kỳ vọng tính tay."""

from __future__ import annotations

import math
import sys
import unicodedata
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import metrics  # noqa: E402
import metrics_v2 as m2  # noqa: E402
from metrics import Term  # noqa: E402
from metrics_v2 import Edit  # noqa: E402

TERMS_PATH = ROOT / "data" / "terms.csv"

T_LNST_FULL = Term("lợi nhuận sau thuế", "vi", "chỉ tiêu")
T_LNST = Term("LNST", "vi", "viết tắt")
VI_TERMS = [T_LNST_FULL, T_LNST]


def nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


# 1. CER biên và CER% có cắt (2.2)
class Test01EdgeView(unittest.TestCase):
    def test_quotes_final_period_and_first_letter(self) -> None:
        self.assertEqual(m2.edge_view("Doanh thu “thuần”."), 'doanh thu "thuần"')

    def test_dashes_and_final_semicolon(self) -> None:
        self.assertEqual(m2.edge_view("A – B — C;"), "a - B - C")

    def test_final_punct_after_digit_is_kept(self) -> None:
        self.assertEqual(m2.edge_view("Năm 2024."), "năm 2024.")
        self.assertEqual(m2.edge_view("Giá 1.234,5,"), "giá 1.234,5,")

    def test_only_one_final_char_removed(self) -> None:
        self.assertEqual(m2.edge_view("v.v.."), "v.v.")

    def test_numbers_untouched(self) -> None:
        self.assertEqual(m2.edge_view("(−1.234) và –5"), "(−1.234) và -5")
        self.assertEqual(m2.edge_view("1.250.000"), "1.250.000")

    def test_first_alpha_after_punctuation(self) -> None:
        self.assertEqual(m2.edge_view("(Đơn vị: VND)"), "(đơn vị: VND)")
        self.assertEqual(m2.edge_view("2024 Doanh thu"), "2024 doanh thu")

    def test_empty(self) -> None:
        self.assertEqual(m2.edge_view(""), "")
        self.assertEqual(m2.edge_view("."), "")

    def test_cer_edge_ignores_edge_artifacts(self) -> None:
        self.assertEqual(m2.cer_edge(["Doanh thu."], ["doanh thu"]), 0.0)
        self.assertAlmostEqual(m2.cer_edge(["abd"], ["abc"]), 1 / 3)

    def test_cer_edge_empty_target_total(self) -> None:
        self.assertTrue(math.isnan(m2.cer_edge([""], [""])))


class Test02Kanerva(unittest.TestCase):
    def test_weighted_clipped_mean(self) -> None:
        # Hai dòng lỗi có mức giảm CER +1 và -1 sau cắt, trọng số 4 và 2; dòng sạch không xác định.
        res = m2.kanerva_cer_reduction(
            ["abce", "qqqq", "ko"], ["abcd", "xy", "ok"], ["abce", "xz", "ok"]
        )
        self.assertAlmostEqual(res["rate"], (4 * 1 + 2 * -1) / 6)
        self.assertEqual(res["n_defined"], 2)
        self.assertEqual(res["n_undefined"], 1)

    def test_empty_target_is_undefined(self) -> None:
        res = m2.kanerva_cer_reduction(["", "abc"], ["xyz", "abd"], ["", "abc"])
        self.assertEqual((res["n_defined"], res["n_undefined"]), (1, 1))
        self.assertAlmostEqual(res["rate"], 1.0)

    def test_all_clean_is_nan(self) -> None:
        res = m2.kanerva_cer_reduction(["x"], ["a"], ["a"])
        self.assertTrue(math.isnan(res["rate"]))
        self.assertEqual(res["n_undefined"], 1)


# 2. Kết quả theo dòng (2.3)
class Test03LineOutcomes(unittest.TestCase):
    def setUp(self) -> None:
        self.res = m2.line_outcomes(
            ["abc", "abc", "xyy", "e"], ["abc", "abd", "xyz", "q"], ["abc", "abc", "xyz", "w"]
        )

    def test_counts(self) -> None:
        r = self.res
        self.assertEqual((r["lines_better"], r["lines_tied"], r["lines_worse"]), (1, 2, 1))
        self.assertAlmostEqual(r["worse_rate"], 0.25)

    def test_clean_and_dirty(self) -> None:
        r = self.res
        self.assertEqual(r["n_clean"], 2)
        self.assertEqual(r["clean_corrupted"], 1)
        self.assertAlmostEqual(r["clean_corrupted_rate"], 0.5)
        self.assertEqual(r["dirty_fixed"], 1)
        self.assertAlmostEqual(r["dirty_fix_rate"], 0.5)

    def test_exact_and_net(self) -> None:
        r = self.res
        self.assertAlmostEqual(r["exact_line_rate"], 0.5)
        self.assertAlmostEqual(r["exact_line_rate_src"], 0.5)
        self.assertAlmostEqual(r["net_exact"], 0.0)

    def test_error_mass(self) -> None:
        r = self.res
        self.assertAlmostEqual(r["cer"], 0.2)
        self.assertAlmostEqual(r["cer_src"], 0.2)
        self.assertAlmostEqual(r["added_error_rate"], 0.1)
        self.assertAlmostEqual(r["removed_error_rate"], 0.1)
        self.assertAlmostEqual(r["delta_cer"], r["added_error_rate"] - r["removed_error_rate"])

    def test_cer_matches_v1(self) -> None:
        preds, targets = ["Giá bán tăng", "abc"], ["Giá bán giảm", "abd"]
        res = m2.line_outcomes(preds, preds, targets)
        self.assertAlmostEqual(res["cer"], metrics.corpus_cer(preds, targets))

    def test_line_arrays(self) -> None:
        r = self.res
        self.assertEqual(r["line_e_h"], [0, 0, 1, 1])
        self.assertEqual(r["line_e_s"], [0, 1, 0, 1])
        self.assertEqual(r["line_target_len"], [3, 3, 3, 1])
        self.assertEqual(r["line_clean"], [True, False, True, False])

    def test_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            m2.line_outcomes(["a"], ["a", "b"], ["a"])


# 3. Chỉnh sửa và P/R/F0.5 (2.4)
class Test04ExtractEdits(unittest.TestCase):
    def test_word_level_edits(self) -> None:
        self.assertEqual(m2.extract_edits("rnay", "may"), [Edit(0, 4, "may")])
        self.assertEqual(
            m2.extract_edits("giam doanh thu thuan", "giảm doanh thu thuần"),
            [Edit(0, 4, "giảm"), Edit(15, 20, "thuần")],
        )

    def test_adjacent_word_edits_merge(self) -> None:
        self.assertEqual(m2.extract_edits("doanh thu thuan nam", "doanh thu thuần năm"),
                         [Edit(10, 19, "thuần năm")])

    def test_char_edits_for_labels(self) -> None:
        self.assertEqual(m2.extract_char_edits("rnay", "may"), [Edit(0, 2, "m")])
        edits = m2.extract_char_edits("aab", "ab")
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0].replacement, "")
        self.assertEqual(edits[0].end - edits[0].start, 1)

    def test_digit_fixes(self) -> None:
        self.assertEqual(m2.extract_edits("l5", "15"), [Edit(0, 2, "15")])
        self.assertEqual(m2.extract_edits("Tổng 1.25O.000", "Tổng 1.250.000"),
                         [Edit(5, 14, "1.250.000")])

    def test_insert_at_line_end(self) -> None:
        self.assertEqual(m2.extract_edits("abc", "abc."), [Edit(0, 3, "abc.")])
        self.assertEqual(m2.extract_edits("abc", "abc d"), [Edit(3, 3, " d")])

    def test_identity(self) -> None:
        self.assertEqual(m2.extract_edits("Lợi nhuận", "Lợi nhuận"), [])

    def test_nfc_and_whitespace_normalized(self) -> None:
        self.assertEqual(
            m2.extract_edits(nfd("giam  manh"), "giảm mạnh"),
            m2.extract_edits("giam manh", nfd("giảm mạnh")),
        )

    def test_weight(self) -> None:
        self.assertEqual(Edit(0, 2, "m").weight, 2)
        self.assertEqual(Edit(3, 3, "xyz").weight, 3)

    def test_shares_edits_module(self) -> None:
        import edits

        self.assertIs(Edit, edits.Edit)
        source, other = nfd("Lợi  nhuận sau thuê "), "Lợi nhuận sau thuế"
        self.assertEqual(
            m2.extract_char_edits(source, other),
            edits.char_edits(metrics.normalize_text(source), metrics.normalize_text(other)),
        )
        self.assertEqual(
            m2.extract_edits(source, other),
            [Edit(e.src_start, e.src_end, e.new_text) for e in edits.word_edits(
                metrics.normalize_text(source), metrics.normalize_text(other))],
        )


class Test05EditScores(unittest.TestCase):
    def test_identity_baseline(self) -> None:
        res = m2.edit_scores(["xbc"], ["xbc"], ["abc"])
        self.assertEqual(res["edit_n_hyp"], 0)
        self.assertEqual(res["edit_corr_p"], 1.0)
        self.assertEqual(res["edit_corr_r"], 0.0)
        self.assertEqual(res["edit_corr_f05"], 0.0)

    def test_perfect(self) -> None:
        res = m2.edit_scores(["abcdef"], ["xbcxef"], ["abcdef"])
        for key in ("p", "r", "f05", "p_w", "r_w", "f05_w"):
            self.assertEqual(res[f"edit_corr_{key}"], 1.0, key)
            self.assertEqual(res[f"edit_det_{key}"], 1.0, key)

    def test_partial_fix(self) -> None:
        res = m2.edit_scores(["a b c x e f"], ["x b c x e f"], ["a b c d e f"])
        self.assertEqual(res["edit_n_gold"], 2)
        self.assertAlmostEqual(res["edit_corr_p"], 1.0)
        self.assertAlmostEqual(res["edit_corr_r"], 0.5)
        self.assertAlmostEqual(res["edit_corr_f05"], 1.25 * 0.5 / (0.25 + 0.5))

    def test_right_span_wrong_replacement(self) -> None:
        res = m2.edit_scores(["zbc"], ["xbc"], ["abc"])
        self.assertEqual((res["edit_corr_p"], res["edit_corr_r"]), (0.0, 0.0))
        self.assertEqual(res["edit_corr_f05"], 0.0)
        self.assertEqual((res["edit_det_p"], res["edit_det_r"]), (1.0, 1.0))
        self.assertEqual(res["edit_n_spurious"], 0)

    def test_edit_on_clean_line(self) -> None:
        res = m2.edit_scores(["abd"], ["abc"], ["abc"])
        self.assertEqual(res["edit_n_gold"], 0)
        self.assertEqual(res["edit_corr_r"], 1.0)
        self.assertEqual(res["edit_corr_p"], 0.0)
        self.assertEqual(res["edit_corr_f05"], 0.0)
        self.assertEqual(res["edit_det_p"], 0.0)
        self.assertEqual(res["edit_n_spurious"], 1)

    def test_two_gold_edits_merged_by_one_system_edit(self) -> None:
        # Gold: X->1 và Y->2; hệ thống sửa liền một khối "X b Y" -> "1 q 2".
        res = m2.edit_scores(["a 1 q 2 c"], ["a X b Y c"], ["a 1 b 2 c"])
        self.assertEqual((res["edit_n_gold"], res["edit_n_hyp"]), (2, 1))
        self.assertEqual((res["edit_corr_p"], res["edit_corr_r"]), (0.0, 0.0))
        self.assertEqual((res["edit_det_p"], res["edit_det_r"]), (1.0, 1.0))

    def test_char_weighted_penalises_long_hallucination(self) -> None:
        res = m2.edit_scores(["abc", "abc " + "X" * 9], ["xbc", "abc"], ["abc", "abc"])
        self.assertAlmostEqual(res["edit_corr_p"], 0.5)
        self.assertAlmostEqual(res["edit_corr_r"], 1.0)
        self.assertAlmostEqual(res["edit_corr_p_w"], 3 / 13)
        self.assertAlmostEqual(res["edit_corr_r_w"], 1.0)
        self.assertEqual(res["edit_hyp_chars"], 13)

    def test_insertion_detected_at_boundary(self) -> None:
        gold = [Edit(3, 3, ".")]
        match = m2.match_edits(gold, [Edit(2, 3, "d.")])
        self.assertEqual(match.gold_detected, (True,))
        self.assertEqual(match.gold_corrected, (False,))

    def test_overlap_rules(self) -> None:
        self.assertFalse(m2.edits_overlap(Edit(0, 2, "a"), Edit(2, 4, "b")))
        self.assertTrue(m2.edits_overlap(Edit(0, 3, "a"), Edit(2, 4, "b")))
        self.assertTrue(m2.edits_overlap(Edit(2, 2, "a"), Edit(2, 2, "b")))
        self.assertTrue(m2.edits_overlap(Edit(4, 4, "a"), Edit(2, 4, "")))
        self.assertFalse(m2.edits_overlap(Edit(5, 5, "a"), Edit(2, 4, "")))

    def test_nfd_input_same_result(self) -> None:
        a = m2.edit_scores(["giảm mạnh"], ["giam manh"], ["giảm mạnh"])
        b = m2.edit_scores([nfd("giảm mạnh")], ["giam manh"], [nfd("giảm mạnh")])
        self.assertEqual(a["edit_corr_f05"], b["edit_corr_f05"])
        self.assertEqual(a["edit_corr_f05"], 1.0)

    def test_per_line_arrays(self) -> None:
        res = m2.edit_scores(["a b c x e f", "abd"], ["x b c x e f", "abc"], ["a b c d e f", "abc"])
        self.assertEqual(res["line_edit_n_gold"], [2, 0])
        self.assertEqual(res["line_edit_n_hyp"], [1, 1])
        self.assertEqual(res["line_edit_gold_corrected"], [1, 0])
        self.assertEqual(res["line_edit_hyp_correct"], [1, 0])
        self.assertEqual(res["line_edit_gold_detected"], [1, 0])
        self.assertEqual(res["line_edit_hyp_on_gold"], [1, 0])

    def test_empty_strings(self) -> None:
        res = m2.edit_scores([""], [""], [""])
        self.assertEqual((res["edit_corr_p"], res["edit_corr_r"], res["edit_corr_f05"]), (1, 1, 1))


class Test06FBeta(unittest.TestCase):
    def test_values(self) -> None:
        self.assertEqual(m2.f_beta(1.0, 0.0), 0.0)
        self.assertEqual(m2.f_beta(0.0, 0.0), 0.0)
        self.assertAlmostEqual(m2.f_beta(0.5, 0.5), 0.5)
        self.assertAlmostEqual(m2.f_beta(1.0, 0.5), 1.25 * 0.5 / 0.75)
        self.assertAlmostEqual(m2.f_beta(1.0, 0.5, beta=1.0), 2 / 3)
        self.assertTrue(math.isnan(m2.f_beta(math.nan, 1.0)))


# 4. Nhãn loại lỗi tự động
class Test07ErrorTypes(unittest.TestCase):
    def labels(self, source: str, target: str) -> list[tuple[str, ...]]:
        source = metrics.normalize_text(source)
        return [m2.edit_labels(source, e) for e in m2.extract_char_edits(source, target)]

    def test_dau(self) -> None:
        self.assertEqual(self.labels("giam", "giảm"), [("DAU",)])
        self.assertEqual(self.labels("dồng", "đồng"), [("DAU",)])

    def test_tach(self) -> None:
        self.assertEqual(self.labels("doanhthu", "doanh thu"), [("TACH",)])
        self.assertEqual(self.labels("doanh  thu", "doanh thu"), [])

    def test_kt_and_mat(self) -> None:
        self.assertEqual(self.labels("hgày", "ngày"), [("KT",)])
        self.assertEqual(self.labels("rnay", "may"), [("KT", "MAT")])
        self.assertEqual(self.labels("financia", "financial"), [("MAT",)])
        self.assertEqual(self.labels("Abc", "abc"), [("KT",)])

    def test_so(self) -> None:
        self.assertEqual(self.labels("l5", "15"), [("SO",)])
        self.assertEqual(self.labels("2O24", "2024"), [("SO",)])
        self.assertEqual(self.labels("1 234", "1234"), [("SO", "TACH")])
        self.assertEqual(self.labels("5O tỷ", "5 tỷ"), [("SO",)])
        self.assertEqual(self.labels("1.234", "1,234"), [("SO",)])

    def test_line_tags(self) -> None:
        self.assertEqual(m2.error_type_tags("hgáy 3l", "ngày 31"), ["DAU", "KT", "SO"])
        self.assertEqual(m2.error_type_tags("Lợi nhuận", "Lợi nhuận"), [])

    def test_per_type_rates(self) -> None:
        res = m2.edit_scores(["giảm lợi doanhthu"], ["giam lợi doanhthu"], ["giảm lợi doanh thu"])
        self.assertEqual(res["type_DAU_n_gold"], 1)
        self.assertEqual(res["type_DAU_fix_rate"], 1.0)
        self.assertEqual(res["type_DAU_precision"], 1.0)
        self.assertEqual(res["type_TACH_fix_rate"], 0.0)
        self.assertTrue(math.isnan(res["type_KT_fix_rate"]))
        self.assertEqual(res["line_error_types"], [["DAU", "TACH"]])

    def test_introduced_by_type(self) -> None:
        res = m2.edit_scores(["Doanh thú"], ["Doanh thu"], ["Doanh thu"])
        self.assertEqual(res["type_DAU_introduced"], 1)
        self.assertEqual(res["line_introduced_types"], [["DAU"]])


# 5. Số liệu (2.5a)
class Test08NumberTokens(unittest.TestCase):
    def texts(self, text: str) -> list[str]:
        return [t.text for t in m2.number_tokens(text)]

    def test_parentheses_dates_codes(self) -> None:
        toks = m2.number_tokens("Lỗ (1.234) năm 31/12/2024")
        self.assertEqual([t.text for t in toks], ["(1.234)", "31", "12", "2024"])
        self.assertEqual([t.negative for t in toks], [True, False, False, False])
        self.assertEqual(self.texts("Thông tư 48/2019/TT-BTC"), [])

    def test_codes_and_apostrophe_groups(self) -> None:
        # Giao thức mục 5: mã không chứa token số; 1'000 là một token.
        self.assertEqual(self.texts("Mẫu B09-DN 1'000"), ["1'000"])
        self.assertEqual(self.texts("Mẫu B09-DN"), [])
        self.assertEqual(self.cls_("Mẫu B09-DN 1'000", "Mẫu B09-DN 1000"), ["FORMAT"])

    def test_shares_guard_tokenizer(self) -> None:
        import guardrails

        text = "Lỗ (1.250) triệu, -5% và 2023-2024 paid:70% VND1.250 91B - 7 2O24"
        self.assertEqual([t.body for t in m2.number_tokens(text)],
                         [t.body for t in guardrails.number_tokens(text)[0]])

    def test_separated_minus(self) -> None:
        self.assertEqual([(t.text, t.negative) for t in m2.number_tokens("- 100")],
                         [("- 100", True)])
        self.assertEqual([t.negative for t in m2.number_tokens("2023 - 2024")], [False, False])

    @staticmethod
    def cls_(target: str, other: str, lang: str = "vi") -> list[str]:
        return m2.classify_numbers(target, other, lang)

    def test_unpaired_parenthesis_not_negative(self) -> None:
        for text in ("(tại ngày 31", "31).", "(31", "31)"):
            toks = m2.number_tokens(text)
            self.assertEqual([t.text for t in toks], ["31"], text)
            self.assertFalse(toks[0].negative, text)

    def test_minus(self) -> None:
        self.assertTrue(m2.number_tokens("lỗ -5")[0].negative)
        self.assertTrue(m2.number_tokens("lỗ −5")[0].negative)
        self.assertEqual(m2.number_tokens("COVID-19"), [])
        self.assertEqual(self.texts("2023-2024"), ["2023", "2024"])
        self.assertEqual([t.negative for t in m2.number_tokens("5%-10%")], [False, False])
        self.assertEqual([t.text for t in m2.number_tokens("(5)-(10)")], ["(5)", "(10)"])

    def test_range_spacing_is_not_sign_change(self) -> None:
        self.assertEqual(m2.classify_numbers("tăng 5%-10%", "tăng 5% - 10%", "vi"), ["OK", "OK"])

    def test_percent_and_groups(self) -> None:
        tok = m2.number_tokens("tăng 15 %")[0]
        self.assertEqual((tok.text, tok.percent), ("15 %", True))
        self.assertEqual(self.texts("1.250.000,5 đồng"), ["1.250.000,5"])
        self.assertEqual(m2.number_tokens("1.250.000")[0].digits, "1250000")

    def test_trailing_period_not_in_token(self) -> None:
        self.assertEqual(self.texts("năm 2024."), ["2024"])


class Test09ParseNumber(unittest.TestCase):
    def test_vi(self) -> None:
        self.assertEqual(m2.parse_number("1.250", "vi"), Decimal(1250))
        self.assertEqual(m2.parse_number("1,250", "vi"), Decimal("1.25"))
        self.assertEqual(m2.parse_number("1.250.000,5", "vi"), Decimal("1250000.5"))
        self.assertEqual(m2.parse_number("3,11", "vi"), Decimal("3.11"))
        self.assertEqual(m2.parse_number("3.11", "vi"), Decimal("3.11"))

    def test_en(self) -> None:
        self.assertEqual(m2.parse_number("1,250", "en"), Decimal(1250))
        self.assertEqual(m2.parse_number("1.250", "en"), Decimal("1.25"))
        self.assertEqual(m2.parse_number("1,250,000.5", "en"), Decimal("1250000.5"))

    def test_repeated_separator_is_thousands(self) -> None:
        self.assertEqual(m2.parse_number("1,250,000", "vi"), Decimal(1250000))
        self.assertEqual(m2.parse_number("1.234.5", "vi"), Decimal("1234.5"))

    def test_bad_lang(self) -> None:
        with self.assertRaises(ValueError):
            m2.parse_number("1", "fr")


class Test10ClassifyNumbers(unittest.TestCase):
    def cls(self, target: str, other: str, lang: str = "vi") -> list[str]:
        return m2.classify_numbers(target, other, lang)

    def test_ok_and_format(self) -> None:
        self.assertEqual(self.cls("Tổng 1.250.000 đồng", "Tổng 1.250.000 đồng"), ["OK"])
        self.assertEqual(self.cls("Tổng 1.000 đồng", "Tổng 1000 đồng"), ["FORMAT"])
        self.assertEqual(self.cls("tăng 15 %", "tăng 15%"), ["FORMAT"])
        self.assertEqual(self.cls("Revenue 1,250", "Revenue 1250", "en"), ["FORMAT"])

    def test_sep_change(self) -> None:
        self.assertEqual(self.cls("giá 1.250", "giá 1,250"), ["SEP_CHANGE"])
        self.assertEqual(self.cls("price 1,250", "price 1.250", "en"), ["SEP_CHANGE"])

    def test_separator_swap_is_sep_change_not_format(self) -> None:
        # Đổi giữa dấu chấm và dấu phẩy là SEP_CHANGE, không suy luận tương đương giá trị.
        self.assertEqual(self.cls("giá 1.250,00", "giá 1,250.00"), ["SEP_CHANGE"])
        self.assertEqual(self.cls("price 1,250.00", "price 1.250,00", "en"), ["SEP_CHANGE"])
        self.assertEqual(self.cls("giá 1.250.000", "giá 1250.000"), ["FORMAT"])

    def test_digit_classes(self) -> None:
        self.assertEqual(self.cls("năm 2024", "năm 2025"), ["DIGIT_SUB"])
        self.assertEqual(self.cls("Tổng 15.230.118.442", "Tổng l5.230.118.442"), ["DIGIT_SUB"])
        self.assertEqual(self.cls("Tổng 1.250.000", "Tổng 1.25O.000"), ["DIGIT_SUB"])
        self.assertEqual(self.cls("Tổng 1.000,0", "Tổng 1.000"), ["DIGIT_DEL"])
        self.assertEqual(self.cls("Tổng 1.250 tỷ", "Tổng 11.250 tỷ"), ["DIGIT_INS"])

    def test_sign_and_pct(self) -> None:
        self.assertEqual(self.cls("Lỗ (1.234)", "Lỗ 1.234"), ["SIGN"])
        self.assertEqual(self.cls("Loss (1,234)", "Loss 1,234", "en"), ["SIGN"])
        self.assertEqual(self.cls("lỗ -5", "lỗ 5"), ["SIGN"])
        self.assertEqual(self.cls("tăng 15%", "tăng 15"), ["PCT"])

    def test_split_merge_deleted(self) -> None:
        self.assertEqual(self.cls("Tổng 1.250.000", "Tổng 1.250 000"), ["SPLIT"])
        self.assertEqual(self.cls("ngày 31 12", "ngày 3112"), ["MERGE", "MERGE"])
        self.assertEqual(self.cls("Tổng 500 tỷ", "Tổng tỷ"), ["DELETED"])
        self.assertEqual(self.cls("Tổng 500 tỷ", ""), ["DELETED"])

    def test_split_digits_are_not_spurious(self) -> None:
        self.assertEqual(self.cls("x 25 y", "x 2 5 y"), ["SPLIT"])
        self.assertEqual(m2.spurious_numbers("x 25 y", "x 2 5 y"), 0)

    def test_repeated_number_is_spurious_not_broken(self) -> None:
        self.assertEqual(self.cls("ngày 12", "ngày 12 12"), ["OK"])
        self.assertEqual(m2.spurious_numbers("ngày 12", "ngày 12 12"), 1)

    def test_false_sign_regression(self) -> None:
        self.assertEqual(self.cls("Số dư (tại ngày 31", "Số dư tại ngày 31)."), ["OK"])
        self.assertEqual(self.cls("tại ngày 31).", "(tại ngày 31"), ["OK"])

    def test_trailing_period_projection(self) -> None:
        self.assertEqual(self.cls("Tổng cộng 1.250.000", "Tổng cộng 1.250.000."), ["OK"])
        self.assertEqual(self.cls("năm 2024", "năm 2024."), ["OK"])

    def test_nfd_input(self) -> None:
        self.assertEqual(self.cls(nfd("Lỗ (1.234)"), "Lỗ (1.234)"), ["OK"])

    def test_spurious(self) -> None:
        self.assertEqual(m2.spurious_numbers("Doanh thu tăng", "Doanh thu tăng 15%"), 1)
        self.assertEqual(m2.spurious_numbers("Doanh thu 15%", "Doanh thu 15%"), 0)
        self.assertEqual(m2.spurious_numbers("", "12"), 1)


class Test11Units(unittest.TestCase):
    def test_statuses(self) -> None:
        self.assertEqual(m2.unit_statuses("500 triệu đồng", "500 tỷ đồng"), ["changed", "ok"])
        self.assertEqual(m2.unit_statuses("500 triệu đồng", "500 đồng"), ["deleted", "ok"])
        self.assertEqual(m2.unit_statuses("USD 5 million", "VND 5 million"), ["changed", "ok"])

    def test_changed_to_non_unit_word(self) -> None:
        self.assertEqual(m2.unit_statuses("5 triệu", "5 trieu"), ["changed"])
        self.assertEqual(m2.unit_statuses("tăng 15%", "tăng 15"), ["deleted"])

    def test_variants_are_equal(self) -> None:
        self.assertEqual(m2.unit_statuses("5 tỷ", "5 tỉ"), ["ok"])
        self.assertEqual(m2.unit_statuses("5 VNĐ", "5 VND"), ["ok"])

    def test_non_units_ignored(self) -> None:
        self.assertEqual(m2.unit_statuses("tỷ lệ 5%", "tỷ lệ 5%"), ["ok"])
        self.assertEqual(m2.unit_statuses("hợp đồng", "hợp đồng"), [])


class Test12NumberFidelity(unittest.TestCase):
    def setUp(self) -> None:
        targets = ["Tổng 1.250 đồng", "Lỗ (500)", "năm 2024", "Doanh thu tăng"]
        sources = ["Tổng 1.25O đồng", "Lỗ (500)", "năm 2024", "Doanh thu tăng"]
        preds = ["Tổng 1.250 đồng", "Lỗ 500", "năm 2024.", "Doanh thu tăng 15%"]
        self.res = m2.number_fidelity(preds, sources, targets, "vi")

    def test_accuracy_and_transitions(self) -> None:
        r = self.res
        self.assertEqual(r["num_n"], 3)
        self.assertAlmostEqual(r["num_acc"], 2 / 3)
        self.assertAlmostEqual(r["num_acc_src"], 2 / 3)
        self.assertEqual((r["num_broken"], r["num_src_ok"]), (1, 2))
        self.assertAlmostEqual(r["num_broken_rate"], 0.5)
        self.assertEqual(r["num_repaired"], 1)
        self.assertAlmostEqual(r["num_repaired_rate"], 1.0)

    def test_severe_and_spurious(self) -> None:
        r = self.res
        self.assertEqual(r["num_spurious_introduced"], 1)
        self.assertEqual(r["num_value_change_introduced"], 2)
        self.assertEqual(r["num_class_SIGN"], 1)
        self.assertEqual(r["num_class_DIGIT_SUB_src"], 1)

    def test_units(self) -> None:
        self.assertEqual(self.res["unit_n"], 1)
        self.assertEqual(self.res["unit_ok"], 1)
        self.assertEqual(self.res["unit_broken"], 0)

    def test_format_is_broken_but_not_value_change(self) -> None:
        targets = ["năm 2024", "tăng 15%"]
        res = m2.number_fidelity(["năm 2025", "tăng 15 %"], targets, targets, "vi")
        self.assertEqual(res["num_broken"], 2)
        self.assertEqual(res["num_value_change_introduced"], 1)
        self.assertEqual((res["num_class_DIGIT_SUB"], res["num_class_FORMAT"]), (1, 1))

    def test_digit_sub_is_value_change(self) -> None:
        # Giao thức mục 5: mọi lớp đổi giá trị, kể cả DIGIT_SUB, đều tính.
        res = m2.number_fidelity(["Revenue 900"], ["Revenue 100"], ["Revenue 100"], "en")
        self.assertEqual(res["num_class_DIGIT_SUB"], 1)
        self.assertEqual(res["num_value_change_introduced"], 1)

    def test_spurious_not_netted_against_source(self) -> None:
        # Số ảo của nguồn (7) bị bỏ không bù cho số ảo mới (8) của đầu ra.
        res = m2.number_fidelity(["cash 100 8"], ["7 cash 100"], ["cash 100"], "en")
        self.assertEqual((res["num_spurious_src"], res["num_spurious"]), (1, 1))
        self.assertEqual(res["num_spurious_introduced"], 1)
        self.assertEqual(res["num_value_change_introduced"], 1)

    def test_spurious_kept_from_source_not_introduced(self) -> None:
        res = m2.number_fidelity(["7 cash 100"], ["7 cash 100"], ["cash 100"], "en")
        self.assertEqual(res["num_spurious_introduced"], 0)
        self.assertEqual(res["num_value_change_introduced"], 0)

    def test_line_arrays(self) -> None:
        r = self.res
        self.assertEqual(r["line_num_n"], [1, 1, 1, 0])
        self.assertEqual(r["line_num_src_ok"], [0, 1, 1, 0])
        self.assertEqual(r["line_num_broken"], [0, 1, 0, 0])
        self.assertEqual(r["line_num_repaired"], [1, 0, 0, 0])

    def test_spurious_net_of_source_per_line(self) -> None:
        res = m2.number_fidelity(["Doanh thu"], ["Doanh thu 12"], ["Doanh thu"], "vi")
        self.assertEqual(res["num_spurious_src"], 1)
        self.assertEqual(res["num_spurious_introduced"], 0)
        self.assertEqual(res["num_n"], 0)
        self.assertTrue(math.isnan(res["num_acc"]))

    def test_en_locale(self) -> None:
        res = m2.number_fidelity(["Revenue 1.250"], ["Revenue 1,250"], ["Revenue 1,250"], "en")
        self.assertEqual(res["num_broken"], 1)
        self.assertEqual(res["num_class_SEP_CHANGE"], 1)
        self.assertEqual(res["num_value_change_introduced"], 1)


# 6. Thuật ngữ và viết tắt (2.5b, 2.5c)
class Test13Terms(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = ["Lợi nhuận sau thuế tăng", "LNST năm nay"]
        self.sources = ["Lợi nhuận sau thuế tăng", "LNSI năm nay"]
        self.preds = ["Lợi nhuận sau thue tăng", "LNST năm nay"]
        self.res = m2.term_scores(self.preds, self.sources, self.targets, VI_TERMS)

    def test_fixed_denominators(self) -> None:
        r = self.res
        self.assertEqual(r["term_n"], 2)
        self.assertAlmostEqual(r["term_recall"], 0.5)
        self.assertAlmostEqual(r["term_recall_src"], 0.5)
        self.assertEqual((r["term_broken"], r["term_src_ok"]), (1, 1))
        self.assertAlmostEqual(r["term_broken_rate"], 1.0)
        self.assertEqual((r["term_restored"], r["term_src_missing"]), (1, 1))
        self.assertAlmostEqual(r["term_restored_rate"], 1.0)

    def test_recall_equals_v1(self) -> None:
        v1 = metrics.term_preservation(self.preds, self.targets, VI_TERMS)
        self.assertAlmostEqual(self.res["term_recall"], v1["rate"])

    def test_diacritic_insensitive_diagnostic(self) -> None:
        self.assertAlmostEqual(self.res["term_recall_nodiac"], 1.0)
        self.assertAlmostEqual(self.res["term_recall_nodiac_src"], 0.5)


class Test14Abbreviations(unittest.TestCase):
    def test_broken(self) -> None:
        res = m2.abbreviation_scores(
            ["Báo cáo của HDQT và BCTC", "ROE tăng"],
            ["Báo cáo của HĐQT và BCTC", "R0E tăng"],
            ["Báo cáo của HĐQT và BCTC", "ROE tăng"],
        )
        self.assertEqual(res["abbr_eligible"], 2)
        self.assertEqual(res["abbr_broken"], 1)
        self.assertAlmostEqual(res["abbr_broken_rate"], 0.5)

    def test_whole_token_only(self) -> None:
        found = m2.ABBREVIATION_RE.findall("EBITDA, VNĐ và ABCDEFGH, Tổng, ROEx")
        self.assertEqual(found, ["EBITDA", "VNĐ"])


# 7. Dấu với mẫu số cố định (2.6)
class Test15SyllableStatuses(unittest.TestCase):
    def test_tonepos(self) -> None:
        self.assertEqual(m2.syllable_statuses("hòa giải", "hoà giai"), ["TONEPOS", "DIAC"])
        self.assertEqual(m2.syllable_statuses("ủy ban", "uỷ ban"), ["TONEPOS", "OK"])

    def test_case_insensitive_ok_and_diac(self) -> None:
        self.assertEqual(
            m2.syllable_statuses("Doanh thu thuần", "doanh thu thuan"), ["OK", "OK", "DIAC"]
        )
        self.assertEqual(m2.syllable_statuses("đồng", "dong"), ["DIAC"])

    def test_base_and_deleted(self) -> None:
        self.assertEqual(m2.syllable_statuses("giảm mạnh", "giớm"), ["BASE", "BASE"])
        self.assertEqual(m2.syllable_statuses("tiền mặt", ""), ["BASE", "BASE"])

    def test_insertions_do_not_change_n(self) -> None:
        self.assertEqual(m2.syllable_statuses("tiền mặt", "tiền mặt tiền mặt"), ["OK", "OK"])

    def test_deterministic_backtrace(self) -> None:
        self.assertEqual(m2.syllable_statuses("a a a", "a a"), ["BASE", "OK", "OK"])

    def test_nfd_input(self) -> None:
        self.assertEqual(m2.syllable_statuses(nfd("hòa"), "hòa"), ["OK"])

    def test_tonepos_ignores_case_and_tone_change_is_diac(self) -> None:
        self.assertEqual(m2.syllable_statuses("Hòa Ủy", "hoà uỷ"), ["TONEPOS", "TONEPOS"])
        self.assertEqual(m2.syllable_statuses("hoà", "hóa"), ["DIAC"])


class Test16DiacriticScores(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = ["hòa giải thành công", "Doanh thu"]
        self.sources = ["hoa giai thanh cong", "Doanh thu"]
        self.preds = ["hoà giải thành công", "Doanh thú"]

    def test_family(self) -> None:
        r = m2.diacritic_scores(self.preds, self.sources, self.targets)
        self.assertEqual(r["syl_n"], 6)
        self.assertAlmostEqual(r["der_fixed"], 1 / 6)
        self.assertAlmostEqual(r["der_fixed_src"], 4 / 6)
        self.assertAlmostEqual(r["syl_er"], 2 / 6)
        self.assertEqual(r["tonepos"], 1)
        self.assertEqual((r["diac_restored"], r["diac_src_errors"]), (3, 4))
        self.assertAlmostEqual(r["diac_restoration_recall"], 0.75)
        self.assertEqual((r["diac_harmed"], r["diac_src_ok"]), (1, 2))
        self.assertAlmostEqual(r["diac_harm_rate"], 0.5)
        self.assertAlmostEqual(r["diac_harm_rate_diac_only"], 0.5)

    def test_denominator_fixed_across_systems(self) -> None:
        empty = m2.diacritic_scores(["", ""], self.sources, self.targets)
        self.assertEqual(empty["syl_n"], 6)
        self.assertEqual(empty["der_fixed"], 0.0)
        self.assertEqual(empty["syl_er"], 1.0)
        verbose = m2.diacritic_scores(
            [t + " thêm chữ" for t in self.targets], self.sources, self.targets
        )
        self.assertEqual(verbose["syl_n"], 6)
        self.assertEqual(verbose["syl_er"], 0.0)


# 8. compute_v2
VI_TARGETS = [
    "Lợi nhuận sau thuế năm 2024 đạt 1.250 tỷ đồng.",
    "Lỗ (1.234) của HĐQT",
    "hòa giải thành công",
    "Doanh thu thuần",
]
VI_SOURCES = [
    "Lợi nhuận sau thue năm 2O24 đạt 1.250 tỷ dồng.",
    "Lỗ (1.234) của HĐQT",
    "hoa giai thanh cong",
    "Doanh thu thuần",
]
VI_PREDS = [
    "Lợi nhuận sau thuế năm 2024 đạt 1.250 tỷ đồng.",
    "Lỗ 1.234 của HĐQT",
    "hòa giải thành công.",
    "Doanh thu thuần",
]


class Test17ComputeV2(unittest.TestCase):
    def test_sources_as_preds_is_neutral(self) -> None:
        r = m2.compute_v2(VI_SOURCES, VI_SOURCES, VI_TARGETS, "vi", VI_TERMS)
        for key in (
            "delta_cer",
            "delta_cer_edge",
            "kanerva_cer_red",
            "net_exact",
            "added_error_rate",
            "removed_error_rate",
        ):
            self.assertEqual(r[key], 0.0, key)
        for key in (
            "lines_better",
            "lines_worse",
            "clean_corrupted",
            "num_broken",
            "num_repaired",
            "num_value_change_introduced",
            "num_spurious_introduced",
            "unit_broken",
            "term_broken",
            "term_restored",
            "abbr_broken",
            "diac_restored",
            "diac_harmed",
            "edit_n_hyp",
        ):
            self.assertEqual(r[key], 0, key)
        self.assertEqual(r["edit_corr_p"], 1.0)
        self.assertEqual(r["edit_corr_r"], 0.0)
        self.assertEqual(r["num_broken_rate"], 0.0)
        self.assertEqual(r["der_fixed"], r["der_fixed_src"])

    def test_mixed_system(self) -> None:
        r = m2.compute_v2(VI_PREDS, VI_SOURCES, VI_TARGETS, "vi", VI_TERMS)
        self.assertEqual(r["n_lines"], 4)
        self.assertEqual(r["num_broken"], 1)
        self.assertEqual(r["num_repaired"], 1)
        self.assertEqual(r["num_value_change_introduced"], 1)
        self.assertEqual(r["term_restored"], 1)
        self.assertEqual(r["der_fixed"], 0.0)
        self.assertAlmostEqual(r["diac_restoration_recall"], 1.0)
        self.assertLess(r["delta_cer"], 0)
        self.assertAlmostEqual(r["delta_cer_edge"], r["cer_edge"] - r["cer_edge_src"])
        self.assertLess(r["cer_edge"], r["cer"])

    def test_line_arrays(self) -> None:
        r = m2.compute_v2(VI_PREDS, VI_SOURCES, VI_TARGETS, "vi", VI_TERMS)
        for key in (
            "line_e_h",
            "line_e_s",
            "line_target_len",
            "line_clean",
            "line_edit_n_gold",
            "line_edit_gold_detected",
            "line_error_types",
            "line_num_broken",
        ):
            self.assertEqual(len(r[key]), 4, key)
        self.assertEqual(r["line_clean"], [False, True, False, True])
        self.assertEqual(r["line_e_s"][1], 0)
        self.assertEqual(r["line_target_len"][3], len("Doanh thu thuần"))
        scalars = [k for k in r if not k.startswith("line_")]
        self.assertTrue(all(not isinstance(r[k], list) for k in scalars))

    def test_terms_mapping_from_load_terms(self) -> None:
        loaded = metrics.load_terms(TERMS_PATH)
        a = m2.compute_v2(VI_PREDS, VI_SOURCES, VI_TARGETS, "vi", loaded)
        b = m2.compute_v2(VI_PREDS, VI_SOURCES, VI_TARGETS, "vi", loaded["vi"])
        self.assertEqual(a["term_n"], b["term_n"])
        self.assertGreater(a["term_n"], 0)

    def test_without_terms_and_english(self) -> None:
        r = m2.compute_v2(["Revenue 1,250"], ["Revenue 1.250"], ["Revenue 1,250"], "en")
        self.assertTrue(math.isnan(r["term_recall"]))
        self.assertTrue(math.isnan(r["der_fixed"]))
        self.assertEqual(r["num_repaired"], 1)

    def test_empty_strings(self) -> None:
        r = m2.compute_v2(["", "abc"], ["", ""], ["", ""], "vi", VI_TERMS)
        self.assertTrue(math.isnan(r["cer"]))
        self.assertEqual(r["n_clean"], 2)
        self.assertEqual(r["clean_corrupted"], 1)
        self.assertEqual(r["kanerva_n_undefined"], 2)
        self.assertEqual(r["syl_n"], 0)
        self.assertTrue(math.isnan(r["der_fixed"]))

    def test_validation(self) -> None:
        with self.assertRaises(ValueError):
            m2.compute_v2(["a"], ["a", "b"], ["a"], "vi")
        with self.assertRaises(ValueError):
            m2.compute_v2(["a"], ["a"], ["a"], "fr")


if __name__ == "__main__":
    unittest.main()
