import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin2.rule_postocr import Lexicon, RuleConfig, correct_line, fix_digits, fold  # noqa: E402

TRAIN = [
    "Báo cáo kết quả hoạt động kinh doanh",
    "Tổng tài sản ngắn hạn tăng",
    "Doanh thu thuần về bán hàng và cung cấp dịch vụ",
    "thanh toán cho nhà cung cấp",
] * 5 + ["thành phố"] * 20


def lexicon():
    return Lexicon(TRAIN, "vi")


def test_fold_and_digit_confusables():
    assert fold("Đồng Tài Sản") == "dong tai san"
    assert fix_digits("1.82O.000") == "1.820.000"
    assert fix_digits("lO") == "lO"
    assert fix_digits("Ola") == "Ola"


def test_restores_marks_from_train_phrases_and_keeps_numbers():
    cfg = RuleConfig(min_count=2, min_len_edit=3)
    assert correct_line("Tong tai san ngan han 1.82O.000", lexicon(), cfg) == "Tổng tài sản ngắn hạn 1.820.000"
    assert correct_line("báo céo kết quả", lexicon(), cfg) == "báo cáo kết quả"


def test_phrase_context_beats_single_word_frequency():
    cfg = RuleConfig(min_count=2, min_len_edit=3)
    assert correct_line("thanh toán cho nhà cung cấp", lexicon(), cfg) == "thanh toán cho nhà cung cấp"
    assert correct_line("thanh pho", lexicon(), cfg) == "thành phố"


def test_unknown_text_is_left_alone():
    cfg = RuleConfig(min_count=2, min_len_edit=3)
    assert correct_line("  xyzzy   quux ", lexicon(), cfg) == "xyzzy quux"
