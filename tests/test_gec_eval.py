"""Unit tests cho src/gec_eval.py: M2 (MaxMatch), ERRANT, phát hiện, GLEU, báo động sai, L3, L4."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gec_eval as ge  # noqa: E402


def item(source: str, refs: list[str], prediction: str, origin: str = "rule",
         lang: str = "vi") -> ge.Item:
    return ge.Item(id=source, lang=lang, source=source, references=refs, prediction=prediction,
                   origin=origin)


def has_errant() -> bool:
    if importlib.util.find_spec("errant") is None:
        return False
    return importlib.util.find_spec("en_core_web_sm") is not None


class M2Tests(unittest.TestCase):
    def test_gold_edits(self) -> None:
        self.assertEqual(ge.gold_edits(["a", "b", "c"], ["a", "x", "c", "d"]),
                         [(1, 2, "b", ["x"]), (3, 3, "", ["d"])])

    def test_perfect_wrong_and_copy(self) -> None:
        source, ref = "các những khoản vay tăng .", "các khoản vay tăng ."
        perfect = ge.m2_score([item(source, [ref], ref)])
        self.assertEqual((perfect["correct"], perfect["proposed"], perfect["gold"]), (1, 1, 1))
        self.assertEqual(perfect["f0.5"], 1.0)
        wrong = ge.m2_score([item(source, [ref], "các những khoản vay giảm .")])
        self.assertEqual((wrong["correct"], wrong["proposed"], wrong["gold"]), (0, 1, 1))
        self.assertEqual(wrong["f0.5"], 0.0)
        copy = ge.m2_score([item(source, [ref], source)])
        self.assertEqual((copy["p"], copy["r"], copy["f0.5"]), (1.0, 0.0, 0.0))

    def test_correct_sentence_with_no_edits(self) -> None:
        score = ge.m2_score([item("Doanh thu tăng .", ["Doanh thu tăng ."], "Doanh thu tăng .")])
        self.assertEqual((score["proposed"], score["gold"], score["f0.5"]), (0, 0, 1.0))

    def test_maxmatch_merges_adjacent_edits(self) -> None:
        score = ge.m2_score([item("a b c d", ["x y c d"], "x y c d")])
        self.assertEqual((score["correct"], score["proposed"], score["gold"]), (1, 1, 1))

    def test_maxmatch_uses_unchanged_word_up_to_limit(self) -> None:
        score = ge.m2_score([item("a b c d", ["x b y d"], "x b y d")])
        self.assertEqual((score["correct"], score["proposed"], score["gold"]), (2, 2, 2))
        gold_merged = [(0, 3, "a b c", ["x b y"])]
        result = ge.m2_sentence(["a", "b", "c", "d"], ["x", "b", "y", "d"], [gold_merged])
        self.assertEqual(result, [(1, 1, 1)])

    def test_best_reference_per_sentence(self) -> None:
        source = "Kết quả cho thấy tăng ."
        refs = ["Kết quả này cho thấy tăng .", "Kết quả cho thấy có tăng ."]
        score = ge.m2_score([item(source, refs, refs[1])])
        self.assertEqual(score["f0.5"], 1.0)
        corpus = ge.m2_score([item(source, refs, refs[1]), item(source, refs, refs[0])])
        self.assertEqual((corpus["correct"], corpus["proposed"], corpus["gold"]), (2, 2, 2))

    def test_insertions_at_same_position(self) -> None:
        score = ge.m2_score([item("a b", ["a x y b"], "a x y b")])
        self.assertEqual((score["correct"], score["proposed"], score["gold"]), (1, 1, 1))

    def test_multiple_leading_insertions_span_zero(self) -> None:
        # Hai token chèn trước token nguồn đầu tiên có vùng nguồn (0, 0), không phải (1, 1).
        src = ["lợi", "nhuận", "tăng"]
        hyp = ["Tuy", "nhiên", *src]
        self.assertEqual(ge.m2_sentence(src, hyp, [ge.gold_edits(src, hyp)]), [(1, 1, 1)])
        score = ge.m2_score([item("lợi nhuận tăng", ["Tuy nhiên lợi nhuận tăng"],
                                  "Tuy nhiên lợi nhuận tăng")])
        self.assertEqual(score["f0.5"], 1.0)


@unittest.skipUnless(has_errant(), "errant 3.0.2 hoặc en_core_web_sm chưa cài")
class ErrantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.annotator = ge.load_errant()

    def test_hand_example(self) -> None:
        items = [item("This are a apple.", ["This is an apple."], "This is a apple.", lang="en")]
        result = ge.errant_score(items, self.annotator)
        correction = result["correction"]
        self.assertEqual((correction["tp"], correction["fp"], correction["fn"]), (1, 0, 1))
        self.assertEqual((correction["p"], correction["r"]), (1.0, 0.5))
        self.assertAlmostEqual(correction["f0.5"], 0.833333, places=5)

    def test_wrong_correction_counts_for_detection_only(self) -> None:
        items = [item("He go to school.", ["He goes to school."], "He went to school.", lang="en")]
        result = ge.errant_score(items, self.annotator)
        self.assertEqual(result["correction"]["tp"], 0)
        self.assertEqual(result["detection"]["tp"], 1)

    def test_evaluate_english(self) -> None:
        items = [item("This are a apple.", ["This is an apple."], "This is an apple.", lang="en"),
                 item("Revenue rose.", ["Revenue rose."], "Revenue rose.", "correct", "en")]
        report = ge.evaluate(items, "en", self.annotator, gleu_iterations=1)
        self.assertEqual(report["primary"], {"metric": "errant_f0.5", "value": 1.0})
        self.assertEqual(report["false_alarm"]["rate"], 0.0)


class DetectionAndAlarmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            item("các những khoản vay .", ["các khoản vay ."], "các khoản vay ."),
            item("lợi nhuận tăng mạnh .", ["lợi nhuận tăng mạnh ."], "Lợi nhuận tăng mạnh .",
                 "correct"),
            item("doanh thu giảm .", ["doanh thu giảm ."], "doanh thu giảm .", "correct"),
            item("vốn của của công ty .", ["vốn của công ty ."], "vốn của của công ty ."),
        ]

    def test_sentence_detection_and_false_alarm(self) -> None:
        detection = ge.sentence_detection(self.items)
        self.assertEqual((detection["tp"], detection["fp"], detection["fn"]), (1, 1, 1))
        self.assertEqual(ge.false_alarm(self.items),
                         {"correct_sentences": 2, "alarms": 1, "rate": 0.5})

    def test_span_detection(self) -> None:
        score = ge.span_detection(self.items)
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (1, 1, 1))

    def test_whitespace_only_change_is_not_alarm(self) -> None:
        self.assertFalse(item("a  b .", ["a  b ."], " a b .").changed)


class GleuTests(unittest.TestCase):
    def test_perfect_and_copy(self) -> None:
        source, ref = "các những khoản vay của ngân hàng tăng .", "các khoản vay của ngân hàng tăng ."
        perfect = ge.gleu([item(source, [ref], ref)])
        copy = ge.gleu([item(source, [ref], source)])
        self.assertEqual(perfect["gleu"], 1.0)
        self.assertLess(copy["gleu"], perfect["gleu"])
        self.assertEqual(perfect["iterations"], 1)

    def test_identity_on_correct_sentence(self) -> None:
        text = "Doanh thu thuần của Công ty tăng mạnh trong năm ."
        self.assertEqual(ge.gleu([item(text, [text], text)])["gleu"], 1.0)

    def test_multi_reference_is_seeded(self) -> None:
        items = [item("a b c d e", ["a b c d f", "a x c d e"], "a b c d f")] * 3
        first, second = ge.gleu(items, iterations=50), ge.gleu(items, iterations=50)
        self.assertEqual(first, second)
        self.assertEqual(first["iterations"], 50)

    def test_stats_penalise_kept_source_ngrams(self) -> None:
        stats = ge.gleu_stats(["a", "b"], ["a", "b"], ["a", "c"], order=1)
        self.assertEqual(stats, [2, 2, 0, 2])


class LeakageTests(unittest.TestCase):
    def test_l3_counters(self) -> None:
        items = [
            item("doanh thu tăng", ["doanh thu tăng"], "Doanh thu tăng."),
            item("doanh thu tăng", ["Doanh thu tăng."], "Doanh thu tăng."),
            item("thu nhập lãi thuần của ngân hàng", ["thu nhập lãi thuần của ngân hàng"],
                 "lãi thuần của ngân"),
        ]
        report = ge.leakage_l3(items)
        self.assertEqual(report["added_capitalisation"]["count"], 1)
        self.assertEqual(report["added_final_punctuation"]["count"], 1)
        self.assertEqual(report["truncated_head"]["count"], 1)
        self.assertEqual(report["truncated_tail"]["count"], 1)
        self.assertEqual(report["items_with_any"]["count"], 2)

    def test_l4_placeholders(self) -> None:
        items = [
            item("Lãi 1.234 tỷ và 56 tỷ.", ["Lãi 1.234 tỷ và 56 tỷ."], "Lãi <N0> tỷ và <N1> tỷ."),
            item("Lãi 1.234 tỷ và 56 tỷ.", ["Lãi 1.234 tỷ và 56 tỷ."], "Lãi 1.234 tỷ."),
            item("Lãi 1.234 tỷ.", ["Lãi 1.234 tỷ."], "Lãi 1.234 tỷ, 1.234 tỷ <N3>."),
            item("Không có số.", ["Không có số."], "Không có số 5."),
        ]
        report = ge.leakage_l4(items)
        self.assertEqual(report["items_with_numbers"], 3)
        self.assertEqual(report["lost"]["count"], 1)
        self.assertEqual(report["duplicated"]["count"], 1)
        self.assertEqual(report["unknown_placeholder"]["count"], 1)
        self.assertEqual(report["spurious_number"]["count"], 0)


class CliTests(unittest.TestCase):
    def test_main_scores_vi_file(self) -> None:
        gold = [
            {"id": "g1", "lang": "vi", "doc_id": "D", "source": "Các những khoản vay tăng.",
             "references": ["Các khoản vay tăng."], "types": ["phrase_structure"],
             "origin": "rule"},
            {"id": "g2", "lang": "vi", "doc_id": "D", "source": "Doanh thu tăng.",
             "references": ["Doanh thu tăng."], "types": [], "origin": "correct"},
        ]
        preds = [{"id": "g1", "prediction": "Các khoản vay tăng."},
                 {"id": "g2", "prediction": "Doanh thu tăng mạnh."}]
        with tempfile.TemporaryDirectory() as tmp:
            gold_path, pred_path = Path(tmp) / "fingram_dev_vi.jsonl", Path(tmp) / "pred.jsonl"
            out = Path(tmp) / "score.json"
            for path, rows in ((gold_path, gold), (pred_path, preds)):
                path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                ge.main(["--pred", str(pred_path), "--lang", "vi", "--gold", str(gold_path),
                         "--out", str(out)])
            report = json.loads(out.read_text(encoding="utf-8"))
        overall = report["overall"]
        self.assertEqual(overall["m2"]["correct"], 1)
        self.assertEqual(overall["m2"]["proposed"], 2)
        self.assertEqual(overall["false_alarm"]["rate"], 1.0)
        self.assertEqual(set(report["by_origin"]), {"rule", "correct"})
        self.assertEqual(report["by_origin"]["rule"]["m2"]["f0.5"], 1.0)

    def write_case(self, tmp: str, gold_rows: list[dict]) -> tuple[Path, Path]:
        gold_path, pred_path = Path(tmp) / "gold_vi.jsonl", Path(tmp) / "pred.jsonl"
        gold_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gold_rows),
                             encoding="utf-8")
        pred_path.write_text("".join(json.dumps({"id": r["id"], "prediction": r["source"]}) + "\n"
                                     for r in gold_rows), encoding="utf-8")
        return gold_path, pred_path

    def run_quiet(self, args: list[str]) -> int:
        with redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return ge.main(args)

    def test_test_gold_requires_official_flag(self) -> None:
        test_gold = ROOT / "data" / "v2" / "fingram_test_vi.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            pred = Path(tmp) / "pred.jsonl"
            pred.write_text("", encoding="utf-8")
            log = Path(tmp) / "test_access.log"
            # --split test với gold mặc định, và gold test trỏ qua --split dev.
            for args in (["--split", "test"], ["--split", "dev", "--gold", str(test_gold)]):
                code = self.run_quiet(["--pred", str(pred), "--lang", "vi", *args,
                                       "--access_log", str(log)])
                self.assertEqual(code, 1, args)
            self.assertFalse(log.exists())

    def test_copied_test_gold_detected(self) -> None:
        test_gold = ROOT / "data" / "v2" / "fingram_test_vi.jsonl"
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "fingram_dev_vi.jsonl"
            copy.write_bytes(test_gold.read_bytes())
            pred = Path(tmp) / "pred.jsonl"
            pred.write_text("", encoding="utf-8")
            code = self.run_quiet(["--pred", str(pred), "--lang", "vi", "--gold", str(copy)])
            self.assertEqual(code, 1)

    def test_official_flag_on_dev_refused(self) -> None:
        rows = [{"id": "a", "lang": "vi", "source": "x y z", "references": ["x y z"]}]
        with tempfile.TemporaryDirectory() as tmp:
            gold, pred = self.write_case(tmp, rows)
            code = self.run_quiet(["--pred", str(pred), "--lang", "vi", "--gold", str(gold),
                                   "--official_test"])
            self.assertEqual(code, 1)

    def test_official_test_verifies_protocol_and_logs(self) -> None:
        rows = [{"id": "a", "lang": "vi", "source": "x y z", "references": ["x y z"]}]
        protocol = {"protocol_sha256": "a" * 64, "protocol_commit": "b" * 40, "git_head": "c" * 40}
        with tempfile.TemporaryDirectory() as tmp:
            gold, pred = self.write_case(tmp, rows)
            log, out = Path(tmp) / "test_access.log", Path(tmp) / "score.json"
            with mock.patch.object(ge.ev, "check_protocol", return_value=protocol) as check, \
                    mock.patch.object(ge, "assert_v2_path"):
                code = self.run_quiet(["--pred", str(pred), "--lang", "vi", "--split", "test",
                                       "--gold", str(gold), "--official_test",
                                       "--access_log", str(log), "--out", str(out)])
            self.assertEqual(code, 0)
            check.assert_called_once()
            (entry,) = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual((entry["tool"], entry["split"]), ("gec_eval", "fingram_test"))
            self.assertEqual(entry["protocol_sha256"], "a" * 64)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["official_test"])

    def test_missing_prediction_is_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gold_path, pred_path = Path(tmp) / "g.jsonl", Path(tmp) / "p.jsonl"
            gold_path.write_text(json.dumps({"id": "a", "lang": "vi", "source": "x y z",
                                             "references": ["x y z"]}) + "\n", encoding="utf-8")
            pred_path.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                ge.load_items(gold_path, pred_path, "vi")


if __name__ == "__main__":
    unittest.main()
