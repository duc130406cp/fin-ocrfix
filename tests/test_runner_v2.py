"""Unit tests cho src/runner_v2.py: tập, cổng test, độ dài, dtype, điểm giải mã (CPU)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import provenance  # noqa: E402
import runner_v2  # noqa: E402


def tiny_t5():
    import torch
    from transformers import T5Config, T5ForConditionalGeneration

    torch.manual_seed(0)
    config = T5Config(
        vocab_size=384, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_decoder_layers=1,
        num_heads=2, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )
    model = T5ForConditionalGeneration(config).eval()
    # Trọng số khởi tạo mặc định cho phân phối gần đều; làm lệch để đầu ra có nội dung.
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    return model


def byte_tokenizer():
    from transformers import ByT5Tokenizer

    return ByT5Tokenizer()


class TestDatasets(unittest.TestCase):
    def test_tag_strips_language_prefix(self) -> None:
        self.assertEqual(runner_v2.dataset_tag(Path("data/v2/vi_val.jsonl")), "val")
        self.assertEqual(runner_v2.dataset_tag(Path("data/en_test.jsonl")), "test")
        self.assertEqual(runner_v2.dataset_tag(Path("data/v2/vi_test_b.jsonl")), "test-b")
        self.assertEqual(runner_v2.dataset_tag(Path("x/val_train.jsonl")), "val-train")

    def test_everything_but_train_val_dev_is_test(self) -> None:
        for tag in ("train", "val", "dev", "val-train", "fingram-dev"):
            self.assertFalse(runner_v2.is_test_tag(tag), tag)
        for tag in ("test", "test-b", "scan", "l1", "fingram-test", "data", "validation"):
            self.assertTrue(runner_v2.is_test_tag(tag), tag)

    def test_grouping_reads_only_language(self) -> None:
        records = [
            {"id": "a", "lang": "vi", "noise": "light", "source": "x"},
            {"id": "b", "lang": "vi", "noise": "heavy", "source": "y"},
            {"id": "c", "source": "z"},
        ]
        grouped = runner_v2.group_by_lang(records, "en", "val")
        self.assertEqual(sorted(grouped), [("en", "val"), ("vi", "val")])
        self.assertEqual([r["id"] for r in grouped[("vi", "val")]], ["a", "b"])

    def test_cell_views_copy_rows_by_noise(self) -> None:
        rows = [{"id": i, "source": i, "prediction": i.upper()} for i in ("a", "b", "c")]
        records = [
            {"id": "a", "noise": "heavy"}, {"id": "b", "noise": "light"}, {"id": "c", "noise": "heavy"}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            paths = runner_v2.write_cell_views(rows, records, Path(tmp), "s2s-b-val", "vi")
            self.assertEqual([p.name for p in paths], ["s2s-b-val_vi_heavy.jsonl", "s2s-b-val_vi_light.jsonl"])
            heavy = paths[0].read_bytes()
        self.assertEqual(heavy.count(b"\n"), 2)
        self.assertNotIn(b"\r", heavy)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            runner_v2.write_cell_views(rows[:1], [{"id": "a", "noise": "a/b"}], Path(tmp), "s", "vi")

    def test_reorder_keeps_last_row_per_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.jsonl"
            path.write_text('{"id": "b", "v": 1}\n{"id": "a", "v": 1}\n{"id": "b", "v": 2}\n', "utf-8")
            runner_v2.reorder_jsonl(path, ["a", "b"])
            rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
            self.assertEqual(rows, [{"id": "a", "v": 1}, {"id": "b", "v": 2}])
            with self.assertRaises(RuntimeError):
                runner_v2.reorder_jsonl(path, ["a", "b", "c"])


class TestFamilies(unittest.TestCase):
    def test_detect_family(self) -> None:
        def config(**kwargs):
            return SimpleNamespace(**kwargs)

        self.assertEqual(runner_v2.detect_family(config(model_type="t5", vocab_size=384)), "byt5")
        self.assertEqual(
            runner_v2.detect_family(config(model_type="t5", tokenizer_class="ByT5Tokenizer")), "byt5"
        )
        self.assertEqual(runner_v2.detect_family(config(model_type="t5", vocab_size=32128)), "t5")
        self.assertEqual(runner_v2.detect_family(config(model_type="mbart")), "mbart")
        self.assertEqual(
            runner_v2.detect_family(config(model_type="mbart", tokenizer_class="MBart50Tokenizer")),
            "mbart",
        )
        # vn-spell-correction-small: lớp MBart, tokenizer BARTpho, không có mã vi_VN.
        self.assertEqual(
            runner_v2.detect_family(config(model_type="mbart", tokenizer_class="BartphoTokenizer")),
            "bart",
        )
        self.assertEqual(runner_v2.detect_family(config(model_type="qwen3_5_text")), "qwen")
        self.assertEqual(runner_v2.detect_family(config(model_type="bart")), "bart")

    def test_dtype_never_fp16_by_default_and_never_for_t5(self) -> None:
        import torch

        for family in ("byt5", "t5"):
            with self.assertRaises(ValueError):
                runner_v2.family_dtype(family, "fp16")
        self.assertEqual(runner_v2.family_dtype("mbart", "fp16"), torch.float16)
        self.assertEqual(runner_v2.family_dtype("byt5", "fp32"), torch.float32)
        for capability, bf16, expected in (((7, 5), False, torch.float32), ((8, 9), True, torch.bfloat16)):
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "is_bf16_supported", return_value=bf16),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=capability),
            ):
                for family in runner_v2.FAMILIES:
                    self.assertEqual(runner_v2.family_dtype(family, "auto"), expected)

    def test_length_rules(self) -> None:
        self.assertEqual(runner_v2.byt5_budget(""), 32)
        self.assertEqual(runner_v2.byt5_budget("abcd"), 37)
        self.assertEqual(runner_v2.byt5_budget("ệ"), 36)
        self.assertEqual(runner_v2.byt5_budget("x" * 400), 384)
        self.assertEqual(runner_v2.token_budget(10), 36)
        tokenizer = byte_tokenizer()
        self.assertEqual(runner_v2.row_budgets("byt5", tokenizer, ["ab"]), [35])
        self.assertEqual(runner_v2.row_budgets("mbart", tokenizer, ["ab"]), [20])
        self.assertEqual(runner_v2.family_max_source("byt5", None, 512), 320)
        self.assertEqual(runner_v2.family_max_source("byt5", 640, 512), 640)
        self.assertEqual(runner_v2.family_max_source("t5", None, 512), 512)

    def test_prefix_and_mbart_codes(self) -> None:
        self.assertEqual(runner_v2.resolve_prefix("ocr {lang}: ", "vi"), "ocr vi: ")
        self.assertEqual(len(runner_v2.resolve_prefix("ocr {lang}: ", "en").encode()), 8)
        tokenizer = SimpleNamespace(convert_tokens_to_ids={"vi_VN": 7, "en_XX": 9}.__getitem__)
        self.assertEqual(runner_v2.mbart_generation_kwargs(tokenizer, "vi"), {"forced_bos_token_id": 7})
        self.assertEqual((tokenizer.src_lang, tokenizer.tgt_lang), ("vi_VN", "vi_VN"))
        bartpho = SimpleNamespace(convert_tokens_to_ids=lambda token: 3, unk_token_id=3)
        with self.assertRaisesRegex(ValueError, "vi_VN"):
            runner_v2.mbart_generation_kwargs(bartpho, "vi")
        self.assertFalse(hasattr(bartpho, "src_lang"))

    def test_option_constraints(self) -> None:
        def args(**kwargs):
            base = {"v2": False, "official_test": False, "save_scores": False, "num_beams": 1, "noise": "all"}
            return argparse.Namespace(**{**base, **kwargs})

        runner_v2.check_v2_options(args(v2=True, official_test=True, save_scores=True))
        runner_v2.check_v2_options(args(v2=True, mode="gec"))
        for bad in (args(official_test=True), args(save_scores=True, num_beams=2),
                    args(v2=True, noise="heavy"), args(mode="gec"),
                    args(v2=True, mode="gec", context=True)):
            with self.assertRaises(ValueError):
                runner_v2.check_v2_options(bad)

    def test_grammar_source_round_trip(self) -> None:
        import train_common as tc

        line, mapping = runner_v2.gec_source("  Lợi nhuận 1.250 tỷ, tăng 15% so với 1.250  ")
        self.assertEqual(line, "Lợi nhuận <N0> tỷ, tăng <N1>% so với <N0>")
        example = tc.Example("x", "vi", tc.GEC, "Lợi nhuận 1.250 tỷ, tăng 15% so với 1.250",
                             "Lợi nhuận 1.250 tỷ, tăng 15% so với 1.250")
        self.assertEqual(tc.format_seq2seq(example).source.split(": ", 1)[1], line)
        self.assertEqual(runner_v2.restore_placeholders("Lãi <N1>%, <N0> tỷ <N7>", mapping),
                         "Lãi 15%, 1.250 tỷ <N7>")
        self.assertEqual(runner_v2.restore_placeholders("<N0>", {}), "<N0>")


class TestStopLengths(unittest.TestCase):
    def test_valid_length_stops_at_eos_or_budget(self) -> None:
        self.assertEqual(runner_v2.valid_length([5, 6, 1, 0, 0], {1}), 3)
        self.assertEqual(runner_v2.valid_length([5, 6, 7, 1, 1], {1}, budget=2), 2)
        self.assertEqual(runner_v2.valid_length([0, 0, 0], {1}), 3)

    def test_line_stop_length(self) -> None:
        tokenizer = byte_tokenizer()
        ids = tokenizer("ab\ncd", add_special_tokens=False)["input_ids"]
        length = runner_v2.line_stop_length(tokenizer, ids, lambda text: "\n" in text)
        self.assertEqual(length, 3)

    def test_char_ends_handle_multibyte_characters(self) -> None:
        tokenizer = byte_tokenizer()
        text = "aệb"
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        self.assertEqual(runner_v2.char_ends(tokenizer, ids, text), [1, 1, 1, 2, 3])


class TestScores(unittest.TestCase):
    def test_recorded_logprobs_equal_transition_scores(self) -> None:
        import torch

        model, tokenizer = tiny_t5(), byte_tokenizer()
        encoded = tokenizer(["ocr vi: Doanh thu 1.25O", "ocr vi: x"], return_tensors="pt", padding=True)
        recorder = runner_v2.score_recorder()
        from transformers import LogitsProcessorList

        with torch.inference_mode():
            plain = model.generate(**encoded, max_new_tokens=8, do_sample=False)
            scored = model.generate(
                **encoded, max_new_tokens=8, do_sample=False,
                logits_processor=LogitsProcessorList([recorder]),
                output_scores=True, return_dict_in_generate=True,
            )
        self.assertTrue(torch.equal(plain, scored.sequences))
        expected = model.compute_transition_scores(
            scored.sequences, scored.scores, normalize_logits=True
        )
        recorded = torch.tensor(recorder.matrix())
        self.assertTrue(torch.allclose(recorded, expected, atol=1e-5))

    def test_score_row_summary(self) -> None:
        tokenizer = byte_tokenizer()
        ids = tokenizer("ab", add_special_tokens=False)["input_ids"] + [1]
        row = runner_v2.score_row(tokenizer, ids, [-0.1, -0.3, -0.0], "ab")
        self.assertEqual(row["char_end"], [1, 2, 2])
        self.assertEqual(row["num_tokens"], 3)
        self.assertAlmostEqual(row["sum_logprob"], -0.4)
        self.assertAlmostEqual(row["min_logprob"], -0.3)
        self.assertIsNone(runner_v2.empty_score_row("empty_source")["mean_logprob"])


class TestTestGate(unittest.TestCase):
    def test_refuses_test_split_without_flag(self) -> None:
        with self.assertRaisesRegex(PermissionError, "official_test"):
            runner_v2.gate_test_access([Path("data/vi_test.jsonl")], False, "r", {})
        self.assertIsNone(runner_v2.gate_test_access([Path("data/v2/vi_val.jsonl")], False, "r", {}))

    def test_official_run_checks_protocol_and_logs(self) -> None:
        protocol = {"protocol_sha256": "a" * 64, "protocol_commit": "c", "git_head": "h"}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "vi_test.jsonl"
            data.write_text('{"id": "x"}\n', encoding="utf-8")
            log = Path(tmp) / "test_access.log"
            with (
                mock.patch.object(provenance, "verify_protocol", return_value=protocol) as verify,
                mock.patch.object(provenance, "TEST_ACCESS_LOG", log),
            ):
                got = runner_v2.gate_test_access([data], True, "run_x", {"run_name": "r"})
                runner_v2.log_test_outputs(got, "run_x", [data, Path(tmp) / "missing.jsonl"])
            verify.assert_called_once()
            entries = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
            data_hash = provenance.file_hash(data)
        self.assertEqual(got, protocol)
        self.assertEqual([e["event"] for e in entries], ["start", "done"])
        self.assertEqual(entries[0]["tool"], "run_x")
        self.assertEqual(entries[0]["protocol_sha256"], "a" * 64)
        self.assertEqual(list(entries[0]["data_files"].values()), [data_hash])
        self.assertEqual(list(entries[1]["output_files"].values()), [data_hash])

    def test_display_path_is_repo_relative_posix(self) -> None:
        self.assertEqual(
            runner_v2.display_path(runner_v2.V2_PREDICTIONS / "by_lang" / "a_vi.jsonl"),
            "results/v2/predictions/by_lang/a_vi.jsonl",
        )

    def test_refuses_v1_output_dirs(self) -> None:
        from v2paths import V1PathError

        with self.assertRaises(V1PathError):
            runner_v2.resolve_v2_dirs(ROOT / "results/predictions", None)
        out, log = runner_v2.resolve_v2_dirs(None, None)
        self.assertEqual(out, runner_v2.V2_PREDICTIONS)
        self.assertEqual(log, runner_v2.V2_LOGS)


if __name__ == "__main__":
    unittest.main()
