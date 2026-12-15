"""Unit tests cho bộ bảo vệ guard-v2 trong src/guardrails.py."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import guardrails  # noqa: E402
from guardrails import (  # noqa: E402
    POLICY_VERSION,
    GuardConfig,
    apply_guard,
    apply_guard_batch,
    fired_counts,
    is_code,
    is_exempt_substitution,
    is_well_formed,
    map_confusables,
    number_change_allowed,
    number_tokens,
    passes_edit_gate,
    passes_line_gate,
)
from postprocess import clean_output  # noqa: E402

PRED_DIR = ROOT / "results" / "predictions"
LEXICON_ON = GuardConfig(lexicon_gate=True)
EN_LEXICON = frozenset({"the", "net", "income", "of", "group", "rose", "fell", "sharply"})
EN_SOURCE = "the net income of the group rose sharply"
EN_OUTPUT = "the net income of the group fell sharply"
EN_CONF_LOW = [95, 95, 95, 95, 95, 95, 30, 95]
EN_CONF_HIGH = [95] * 8
VI_LEXICON = frozenset({"doanh", "thu", "thuần", "thuan"})


def guard(source: str, output: str, lang: str = "vi", **kwargs) -> str:
    return apply_guard(source, output, lang, **kwargs).text


def digit_strings(text: str, mapped: bool = False) -> set[str]:
    tokens, _ = number_tokens(text)
    return {re.sub(r"\D", "", map_confusables(t.body) if mapped else t.body) for t in tokens}


class TestInvariants(unittest.TestCase):
    def test_policy_version(self) -> None:
        self.assertEqual(POLICY_VERSION, "guard-v2")

    def test_config_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            GuardConfig().theta_sim = 0.1  # type: ignore[misc]

    def test_postprocess_steps_not_in_guard(self) -> None:
        fields = {f.name for f in dataclasses.fields(GuardConfig)}
        for moved in ("trim_overgeneration", "check_sanity", "repeat_ngram", "max_length_ratio"):
            self.assertNotIn(moved, fields)
        self.assertFalse(hasattr(guardrails, "trim_overgeneration"))

    def test_identity_returns_source_unchanged(self) -> None:
        for source in ("Tổng tài sản l5.230.118.442 đồng", "  hai đầu  ", "“net income” rose 12%.", ""):
            result = apply_guard(source, source, "vi")
            self.assertEqual((result.text, result.fired, result.reverted_spans), (source, (), ()))

    def test_identity_after_strip_and_nfc(self) -> None:
        source = "Doanh thu thuần"
        result = apply_guard(source, "  " + unicodedata.normalize("NFD", source) + " ", "vi")
        self.assertEqual((result.text, result.fired), (source, ()))

    def test_invalid_lang_raises(self) -> None:
        with self.assertRaises(ValueError):
            apply_guard("a", "b", "fr")

    def test_output_is_nfc(self) -> None:
        text = guard(unicodedata.normalize("NFD", "doanh thu thuan"),
                     unicodedata.normalize("NFD", "doanh thu thuần"))
        self.assertEqual(text, "doanh thu thuần")
        self.assertTrue(unicodedata.is_normalized("NFC", text))

    def test_diacritic_fixes_kept(self) -> None:
        for source, output in (
            ("doanh thu thuan", "doanh thu thuần"),
            ("Lợi nhuận sau thuê thu nhập", "Lợi nhuận sau thuế thu nhập"),
            ("vôi", "với"),
        ):
            self.assertEqual(apply_guard(source, output, "vi").fired, (), source)
            self.assertEqual(guard(source, output), output)

    def test_idempotent_on_examples(self) -> None:
        pairs = [
            ("Tổng 15.230.118.442 đồng", "tổng 5.230.118.442 đồng."),
            ("Lỗ (1.250) triệu", "Lỗ 1.250 triệu"),
            ("the CFO said", "The CEO said;"),
            ("“net income”", '"net income"'),
            ("Đo tz84 wìhtoán số: 24-01-00593-25-1", "Đoạt 84 thì toán số: 24-01-005-25-1"),
        ]
        for source, output in pairs:
            once = guard(source, output)
            self.assertEqual(guard(source, once), once, (source, output))

    def test_empty_source(self) -> None:
        self.assertEqual(apply_guard("", "x", "vi").text, "")


class TestEdgeRules(unittest.TestCase):
    def test_inserted_final_punct_reverted(self) -> None:
        for source in ("Revenue in year", "Revenue in 2024"):
            for mark in ".;:":
                result = apply_guard(source, source + mark, "en")
                self.assertEqual((result.text, result.fired), (source, ("final_punct",)))

    def test_final_punct_replace_or_delete_allowed(self) -> None:
        self.assertEqual(guard("Revenue in year,", "Revenue in year.", "en"), "Revenue in year.")
        self.assertEqual(guard("Revenue in year;", "Revenue in year", "en"), "Revenue in year")
        source = "Vietcornbadk không ngừng phát triển; an toàn và bền vững:"
        output = "Vietcombank không ngừng phát triển, an toàn và bền vững."
        self.assertEqual(apply_guard(source, output, "vi").text, output)

    def test_first_case_reverted(self) -> None:
        result = apply_guard("revenue of the group", "Revenue of the group.", "en")
        self.assertEqual((result.text, result.fired), ("revenue of the group", ("final_punct", "first_case")))
        self.assertEqual(guard("Đầu tư tài chính", "đầu tư tài chính"), "Đầu tư tài chính")

    def test_first_case_shape_confusable_allowed(self) -> None:
        for source, output in (
            ("công ty mẹ", "Công ty mẹ"),
            ("Sau khi", "sau khi"),
            ("ordinary shares", "Ordinary shares"),
            ("Investment", "investment"),
            ("land use", "Land use"),
        ):
            self.assertEqual(guard(source, output, "en"), output, source)

    def test_quote_style_reverted_stray_quote_deleted(self) -> None:
        self.assertEqual(guard("employees’ years", "employees' years", "en"), "employees’ years")
        self.assertEqual(guard("employees' years", "employees’ years", "en"), "employees' years")
        result = apply_guard("“net income”", '"net income"', "en")
        self.assertEqual((result.text, result.fired), ("“net income”", ("quote_style",)))
        source = "of Shareholders,’in the second phase"
        output = "of Shareholders, in the second phase"
        self.assertEqual(apply_guard(source, output, "en"), apply_guard(output, output, "en"))
        self.assertEqual(guard(source, output, "en"), output)

    def test_quote_style_next_to_space_change_reverted(self) -> None:
        self.assertEqual(guard("employees’years", "employees' years", "en"), "employees’ years")
        result = apply_guard("“ net income”", '"net income"', "en")
        self.assertEqual((result.text, result.fired), ("“net income”", ("quote_style",)))

    def test_dash_style_not_a_quote(self) -> None:
        self.assertEqual(guard("Revenue - net", "Revenue – net", "en"), "Revenue – net")

    def test_edge_switches(self) -> None:
        config = GuardConfig(revert_final_punct=False, revert_first_case=False)
        self.assertEqual(guard("revenue of the group", "Revenue of the group.", "en", config=config),
                         "Revenue of the group.")
        config = GuardConfig(revert_quote_style=False)
        self.assertEqual(guard("employees’ years", "employees' years", "en", config=config),
                         "employees' years")


class TestNumberRuleTable(unittest.TestCase):
    """Bảng kiểm thử cố định cho các điều kiện bảo vệ đầu ra."""

    def assert_kept(self, source: str, output: str, lang: str = "vi") -> None:
        for prefix, suffix in (("", ""), ("Tổng số ", " đồng")):
            result = apply_guard(prefix + source + suffix, prefix + output + suffix, lang)
            self.assertEqual(result.text, prefix + source + suffix, (source, output, lang))
            self.assertIn("number", result.fired)

    def assert_accepted(self, source: str, output: str, lang: str = "vi") -> None:
        for prefix, suffix in (("", ""), ("Tổng số ", " đồng")):
            result = apply_guard(prefix + source + suffix, prefix + output + suffix, lang)
            self.assertEqual(result.text, prefix + output + suffix, (source, output, lang))
            self.assertEqual(result.fired, ())

    def test_codes_kept(self) -> None:
        self.assert_kept("91B", "918")
        self.assert_kept("B09-DN", "809-DN")
        self.assert_kept("B09-DN", "B09-ON")

    def test_confusables_accepted(self) -> None:
        self.assert_accepted("2O24", "2024")
        self.assert_accepted("1.25O", "1.250")
        self.assert_accepted("l5", "15")
        self.assert_accepted("15OOO", "15000")

    def test_malformed_separator_fixed(self) -> None:
        self.assert_accepted("10:000", "10.000", "vi")

    def test_well_formed_separator_blocked(self) -> None:
        for lang in ("vi", "en"):
            self.assert_kept("1,250", "1.250", lang)
            self.assert_kept("1.250", "1,250", lang)


class TestNumberRule(unittest.TestCase):
    def test_is_code(self) -> None:
        for code in ("91B", "B09-DN", "P73", "73/NQ-CP", "tz84", "Q1.2024", "r0se"):
            self.assertTrue(is_code(code), code)
        for number in ("2O24", "1.25O", "l5", "1S0", "1.2B0", "(1.250)", "VND1.250", "$1.250", "12%", "lOO"):
            self.assertFalse(is_code(number), number)

    def test_number_tokens(self) -> None:
        tokens, codes = number_tokens("Lỗ (1.250) triệu, -5% và 2023-2024 paid:70% VND1.250 91B")
        self.assertEqual([t.body for t in tokens], ["1.250", "5", "2023", "2024", "70", "1.250"])
        self.assertEqual(codes, ["91B"])
        marks = [t.marks for t in tokens]
        self.assertEqual(marks[0], (True, False, False, True))
        self.assertEqual(marks[1], (False, True, True, False))
        self.assertEqual(marks[3], (False, False, False, False))
        self.assertEqual(number_tokens("12 %")[0][0].pct, True)
        self.assertEqual([t.body for t in number_tokens("năm 2024.")[0]], ["2024"])

    def test_map_confusables(self) -> None:
        self.assertEqual(map_confusables("2O24"), "2024")
        self.assertEqual(map_confusables("l|I5"), "1115")
        self.assertEqual(map_confusables("1S0"), "150")
        self.assertEqual(map_confusables("1.B00"), "1.800")
        self.assertEqual(map_confusables("15S"), "15S")

    def test_is_well_formed(self) -> None:
        for body in ("1.250.000", "1.250,5", "1250", "40.3", "3.17", "31.12.2024", "10:30", "1,25"):
            self.assertTrue(is_well_formed(body, "vi"), body)
        for body in ("1,250,000", "1.250000", "10:000", "1;250", "1'250"):
            self.assertFalse(is_well_formed(body, "vi"), body)
        self.assertTrue(is_well_formed("1,250,000.5", "en"))
        self.assertFalse(is_well_formed("1.250.000,5", "en"))

    def test_number_change_allowed(self) -> None:
        self.assertTrue(number_change_allowed("l5.230", "15.230", "vi"))
        self.assertTrue(number_change_allowed("1;250", "1.250", "vi"))
        self.assertTrue(number_change_allowed("1;250", "1250", "vi"))
        self.assertTrue(number_change_allowed("1.250.OOO", "1,250,000", "en"))
        self.assertFalse(number_change_allowed("1.250", "1.2500", "vi"))
        self.assertFalse(number_change_allowed("150", "15O", "vi"))
        self.assertFalse(number_change_allowed("1250", "1.250", "vi"))
        self.assertFalse(number_change_allowed("10:30", "10.30", "en"))
        self.assertFalse(number_change_allowed("10:000", "10:000.5", "vi"))

    def test_value_changes_reverted(self) -> None:
        for source, output in (
            ("Tổng 15.230.118.442 đồng", "Tổng 5.230.118.442 đồng"),
            ("Tổng 5.230.118.442 đồng", "Tổng 5.23O.118.442 đồng"),
            ("Lỗ (1.250) triệu", "Lỗ 1.250 triệu"),
            ("Tăng 12% so với", "Tăng 12 so với"),
            ("Tổng -1.250 đồng", "Tổng 1.250 đồng"),
            ("NĂM 2024 tăng", "NĂM 2O24 tăng"),
            ("Vốn lOO đồng", "Vốn 100 đồng"),
            ("Doanh thu thuần năm nay tăng mạnh", "Doanh thu thuần năm nay 2024 tăng mạnh"),
            ("Doanh thu thuần năm 2024 tăng mạnh", "Doanh thu thuần năm tăng mạnh"),
            ("Tổng 1 250 000 đồng", "Tổng 1.250.000 đồng"),
        ):
            result = apply_guard(source, output, "vi")
            self.assertEqual(result.text, source, output)
            self.assertIn("number", result.fired)
            self.assertTrue(result.reverted_spans)

    def test_digit_inside_word_reverted(self) -> None:
        result = apply_guard("Revenue rose", "Revenue r0se", "en")
        self.assertEqual((result.text, result.fired), ("Revenue rose", ("number",)))

    def test_word_fix_next_to_number_kept(self) -> None:
        self.assertEqual(guard("Tổng tài sản l5.230 tỷ dòng", "Tổng tài sản 15.230 tỷ đồng"),
                         "Tổng tài sản 15.230 tỷ đồng")
        source = "the Compaty paid:70% of tHe vatlable honus"
        output = "the Company paid 70% of the variable bonus"
        self.assertEqual(guard(source, output, "en"), output)

    def test_locale_specific(self) -> None:
        self.assertEqual(guard("Revenue 1,25O million", "Revenue 1,250 million", "en"),
                         "Revenue 1,250 million")
        self.assertEqual(guard("Lãi 1;250 triệu", "Lãi 1.250 triệu", "vi"), "Lãi 1.250 triệu")
        self.assertEqual(guard("Profit 1;250 million", "Profit 1.250 million", "en"),
                         "Profit 1.250 million")
        self.assertEqual(guard("Lãi 1;250.000 triệu", "Lãi 1,250,000 triệu", "vi"), "Lãi 1;250.000 triệu")

    def test_reverted_span_content(self) -> None:
        result = apply_guard("Lãi 1.250 triệu", "Lãi 1,250 triệu", "vi")
        (span,) = result.reverted_spans
        self.assertEqual((span.rule, span.source, span.output), ("number", "1.250", "1,250"))
        self.assertEqual("Lãi 1.250 triệu"[span.start : span.end], "1.250")

    def test_other_edits_kept_when_number_reverted(self) -> None:
        result = apply_guard("Doanh thu thuan đạt 1.250 tỷ", "Doanh thu thuần đạt 1,250 tỷ", "vi")
        self.assertEqual(result.text, "Doanh thu thuần đạt 1.250 tỷ")

    def test_adjacent_edits_reverted_together(self) -> None:
        result = apply_guard("Doanh thu thuan 1.250 tỷ", "Doanh thu thuần 1,250 tỷ", "vi")
        self.assertEqual(result.text, "Doanh thu thuan 1.250 tỷ")
        self.assertEqual([span.source for span in result.reverted_spans], ["thuan 1.250"])

    def test_separate_mark_token_reverted(self) -> None:
        for source, output in (
            ("Tăng 70 so với", "Tăng 70 % so với"),
            ("Tăng 70 % so với", "Tăng 70 so với"),
            ("Lỗ ( 1.250 ) triệu", "Lỗ 1.250 triệu"),
            ("Lỗ 1.250 triệu", "Lỗ ( 1.250 ) triệu"),
        ):
            result = apply_guard(source, output, "vi")
            self.assertEqual((result.text, result.fired), (source, ("number",)), output)

    def test_separated_minus_and_roman_numerals_kept(self) -> None:
        for source, output, lang in (
            ("- 100", "100", "vi"),
            ("Lợi nhuận - 1.250 triệu", "Lợi nhuận 1.250 triệu", "vi"),
            ("Section III", "Section IV", "en"),
            ("Mục II. Tài sản", "Mục III. Tài sản", "vi"),
            ("clause (ii) applies", "clause (iii) applies", "en"),
        ):
            result = apply_guard(source, output, lang)
            self.assertEqual((result.text, result.fired), (source, ("number",)), output)

    def test_minus_spacing_and_ranges(self) -> None:
        self.assertEqual(guard("- 100", "-100"), "-100")
        self.assertEqual(guard("năm 2023 - 2024", "năm 2023-2024"), "năm 2023-2024")
        self.assertEqual(guard("Section Ill", "Section III", "en"), "Section III")
        tokens, _ = number_tokens("a - 5 và 2023 - 2024")
        self.assertEqual([t.minus for t in tokens], [True, False, False])

    def test_mark_spacing_fix_kept(self) -> None:
        for source, output in (
            ("Tăng 70 % so với", "Tăng 70% so với"),
            ("Lỗ ( 1.250 ) triệu", "Lỗ (1.250) triệu"),
            ("Ghi chú (a) đạt 5", "Ghi chú a đạt 5"),
        ):
            self.assertEqual(guard(source, output), output, source)

    def test_more_codes_kept(self) -> None:
        for source, output in (
            ("Mẫu số B05/TCTD", "Mẫu số 805/TCTD"),
            ("Mẫu số B05/TCTD", "Mẫu số B05/TCTO"),
            ("Nghị quyết 73/NQ-CP", "Nghị quyết 73/NQ-CF"),
            ("Ô P73 bảng", "Ô 973 bảng"),
            ("Giá 1.000đ", "Giá 1.000 đ"),
            ("Mục II", "Mục 11"),
            ("lOO cổ phiếu", "100 cổ phiếu"),
        ):
            result = apply_guard(source, output, "vi")
            self.assertEqual((result.text, result.fired), (source, ("number",)), output)

    def test_sandwiched_letters(self) -> None:
        self.assertEqual(guard("Đạt 1S0 tỷ", "Đạt 150 tỷ"), "Đạt 150 tỷ")
        self.assertEqual(guard("Đạt 1.2B0 tỷ", "Đạt 1.280 tỷ"), "Đạt 1.280 tỷ")
        self.assertEqual(guard("Đạt 15S tỷ", "Đạt 155 tỷ"), "Đạt 15S tỷ")
        self.assertEqual(guard("ngày 31/12/2O24", "ngày 31/12/2024"), "ngày 31/12/2024")
        self.assertEqual(guard("VND1.25O", "VND1.250"), "VND1.250")

    def test_number_rule_switch(self) -> None:
        config = GuardConfig(number_rule=False)
        self.assertEqual(guard("Lãi 1.250 triệu", "Lãi 1,250 triệu", config=config), "Lãi 1,250 triệu")


class TestAcceptanceGate(unittest.TestCase):
    def test_line_gate_blocks_rewrite(self) -> None:
        source = "net income rose sharply this year"
        result = apply_guard(source, "profits went up a lot in the period", "en")
        self.assertEqual((result.text, result.fired), (source, ("line_gate",)))
        self.assertFalse(passes_line_gate("net income", "net income rose sharply"))
        self.assertTrue(passes_line_gate("net incone rose", "net income rose"))

    def test_line_gate_on_stripped_strings(self) -> None:
        config = GuardConfig(theta_sim=1.0, theta_len=0.0)
        for source, output in (
            ("doanh thu thuần của côngty mẹ", "doanh thu thuần của công ty mẹ"),
            ("doanh thu thuần của công  ty mẹ", "doanh thu thuần của công ty mẹ"),
            ("l5", "15"),
            ("vôi", "với"),
        ):
            self.assertTrue(passes_line_gate(source, output, config), source)

    def test_line_gate_length(self) -> None:
        config = GuardConfig(theta_len=0.1, edit_gate=False)
        result = apply_guard("Revenue", "Revenue of the year", "en", config)
        self.assertEqual((result.text, result.fired), ("Revenue", ("line_gate",)))

    def test_structural_fix_passes(self) -> None:
        source, output = "for the.sarvie'reporting", "for the same reporting"
        result = apply_guard(source, output, "en")
        self.assertEqual((result.text, result.fired), (output, ()))

    def test_edit_gate_absolute_distance(self) -> None:
        config = GuardConfig(k_abs=2, k_rel=0.0)
        self.assertTrue(passes_edit_gate("incone", "income", config))
        self.assertTrue(passes_edit_gate("rn", "m", config))
        self.assertFalse(passes_edit_gate("rose", "fell", config))
        self.assertTrue(passes_edit_gate("côngty", "công ty", GuardConfig(k_abs=0, k_rel=0.0)))
        self.assertTrue(passes_edit_gate("l5", "15", GuardConfig(k_abs=0, k_rel=0.0)))

    def test_exempt_substitutions(self) -> None:
        self.assertTrue(is_exempt_substitution("vôi", "với"))
        self.assertTrue(is_exempt_substitution("l5", "15"))
        self.assertTrue(is_exempt_substitution("2O24", "2024"))
        self.assertTrue(is_exempt_substitution("cÔng", "công"))
        self.assertFalse(is_exempt_substitution("rose", "rise"))
        self.assertFalse(is_exempt_substitution("thuan", "thuận."))

    def test_edit_gate_reverts_only_far_edit(self) -> None:
        source = "doanh thu thuan ccủa côngty"
        output = "doanh thu thuần ccủa công ty mẹ và các công ty con"
        config = GuardConfig(line_gate=False)
        result = apply_guard(source, output, "vi", config)
        self.assertEqual(result.text, "doanh thu thuần ccủa côngty")
        self.assertEqual(result.fired, ("edit_gate",))
        (span,) = result.reverted_spans
        self.assertEqual(span.source, "côngty")

    def test_gate_switches(self) -> None:
        config = GuardConfig(line_gate=False, edit_gate=False)
        source = "net income rose sharply this year"
        output = "profits went up a lot in the period"
        self.assertEqual(guard(source, output, "en", config=config), output)


class TestLexiconGate(unittest.TestCase):
    def test_off_by_default(self) -> None:
        self.assertEqual(guard(EN_SOURCE, EN_OUTPUT, "en", lexicon=EN_LEXICON), EN_OUTPUT)

    def test_in_lexicon_edit_reverted(self) -> None:
        result = apply_guard(EN_SOURCE, EN_OUTPUT, "en", LEXICON_ON, lexicon=EN_LEXICON)
        self.assertEqual((result.text, result.fired), (EN_SOURCE, ("lexicon",)))

    def test_out_of_lexicon_edit_kept(self) -> None:
        source = EN_SOURCE.replace("income", "incone")
        self.assertEqual(guard(source, EN_SOURCE, "en", config=LEXICON_ON, lexicon=EN_LEXICON),
                         EN_SOURCE)

    def test_low_confidence_edit_kept(self) -> None:
        text = guard(EN_SOURCE, EN_OUTPUT, "en", config=LEXICON_ON, lexicon=EN_LEXICON,
                     confidences=EN_CONF_LOW)
        self.assertEqual(text, EN_OUTPUT)

    def test_confidence_only(self) -> None:
        for conf in (EN_CONF_HIGH, [*EN_CONF_HIGH[:6], None, 95]):
            self.assertEqual(guard(EN_SOURCE, EN_OUTPUT, "en", config=LEXICON_ON, confidences=conf),
                             EN_SOURCE)

    def test_diacritic_substitution_uses_evidence(self) -> None:
        source, output = "doanh thu thuan", "doanh thu thuần"
        self.assertEqual(guard(source, output, config=LEXICON_ON, lexicon=VI_LEXICON), output)
        strict = GuardConfig(lexicon_gate=True, accept_exempt_without_evidence=False)
        self.assertEqual(guard(source, output, config=strict, lexicon=VI_LEXICON), source)
        self.assertEqual(
            guard(source, output, config=strict, lexicon=VI_LEXICON, confidences=[90, 90, 40]), output
        )
        self.assertEqual(
            guard(source, output, config=strict, lexicon=VI_LEXICON, confidences=[90, 90, 90]), source
        )

    def test_diacritic_substitution_with_language_model(self) -> None:
        def lm(text: str) -> float:
            return -1.0 if "thuần" in text else -3.0

        source, output = "doanh thu thuan", "doanh thu thuần"
        self.assertEqual(guard(source, output, config=LEXICON_ON, lexicon=VI_LEXICON, lm_score=lm),
                         output)
        margin = GuardConfig(lexicon_gate=True, lm_margin=5.0)
        self.assertEqual(guard(source, output, config=margin, lexicon=VI_LEXICON, lm_score=lm),
                         source)

    def test_confidence_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            apply_guard(EN_SOURCE, EN_OUTPUT, "en", LEXICON_ON, confidences=[90])

    @unittest.skipUnless(importlib.util.find_spec("kenlm"), "thiếu kenlm")
    def test_kenlm_loader_missing_file(self) -> None:
        with self.assertRaises(OSError):
            guardrails.load_kenlm_scorer(str(ROOT / "khong_co.arpa"))


class TestBatch(unittest.TestCase):
    def test_batch_matches_single(self) -> None:
        sources = ["Lãi 1.250 triệu", "NĂM 2O24", ""]
        outputs = ["Lãi 1,250 triệu", "NĂM 2024", "x"]
        results = apply_guard_batch(sources, outputs, "vi")
        self.assertEqual([r.text for r in results], ["Lãi 1.250 triệu", "NĂM 2024", ""])
        self.assertEqual(results, [apply_guard(s, o, "vi") for s, o in zip(sources, outputs)])
        self.assertEqual(fired_counts(results), {"number": 1})

    def test_batch_confidences(self) -> None:
        results = apply_guard_batch(
            [EN_SOURCE], [EN_OUTPUT], "en", LEXICON_ON, confidences=[EN_CONF_LOW], lexicon=EN_LEXICON
        )
        self.assertEqual(results[0].text, EN_OUTPUT)

    def test_batch_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            apply_guard_batch(["a"], ["a", "b"], "vi")
        with self.assertRaises(ValueError):
            apply_guard_batch(["a"], ["a"], "vi", confidences=[])


@unittest.skipUnless(PRED_DIR.is_dir(), "thiếu results/predictions")
class TestFrozenPredictions(unittest.TestCase):
    cases: list[tuple[str, str, str, str]] = []

    @classmethod
    def setUpClass(cls) -> None:
        sources: dict[str, str] = {}
        for lang in guardrails.LANGS:
            with open(ROOT / "data" / f"{lang}_test.jsonl", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    sources[row["id"]] = row["source"]
        cls.cases = []
        for path in sorted(PRED_DIR.glob("*.jsonl")):
            lang = "vi" if "_vi_" in path.name else "en"
            with open(path, encoding="utf-8") as f:
                for line in f:
                    pred = json.loads(line)
                    source = sources[pred["id"]]
                    cleaned = clean_output(source, pred["prediction"], lang).text
                    guarded = guard(source, cleaned, lang)
                    cls.cases.append((path.name, lang, source, guarded))

    def test_loaded(self) -> None:
        self.assertGreater(len(self.cases), 10_000)

    def test_no_underivable_digit_string(self) -> None:
        for name, _, source, guarded in self.cases:
            allowed = digit_strings(source) | digit_strings(source, mapped=True)
            self.assertFalse(digit_strings(guarded) - allowed, (name, source, guarded))

    def test_idempotent(self) -> None:
        for name, lang, source, guarded in self.cases:
            self.assertEqual(guard(source, guarded, lang), guarded, (name, source))


if __name__ == "__main__":
    unittest.main()
