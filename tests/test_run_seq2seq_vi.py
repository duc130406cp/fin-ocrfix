"""Unit tests (CPU) cho src/run_seq2seq_vi.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import run_seq2seq_vi  # noqa: E402


class TestRunSeq2SeqVI(unittest.TestCase):
    def test_resolve_model_shorthands(self) -> None:
        self.assertEqual(
            run_seq2seq_vi.resolve_model_id("bmd1905"),
            "bmd1905/vietnamese-correction-v2",
        )
        self.assertEqual(
            run_seq2seq_vi.resolve_model_id("nrl-small"),
            "nrl-ai/vn-spell-correction-small",
        )
        self.assertEqual(
            run_seq2seq_vi.resolve_model_id("bmd1905/vietnamese-correction-v2"),
            "bmd1905/vietnamese-correction-v2",
        )

    def test_output_stem_naming(self) -> None:
        self.assertEqual(
            run_seq2seq_vi.build_output_stem("bmd1905/vietnamese-correction-v2", "vi", "light"),
            "vietnamese-correction-v2_vi_light",
        )
        self.assertEqual(
            run_seq2seq_vi.build_output_stem("nrl-ai/vn-spell-correction-small", "vi", "heavy"),
            "vn-spell-correction-small_vi_heavy",
        )

    def test_default_max_input_length_per_model_card(self) -> None:
        self.assertEqual(
            run_seq2seq_vi.default_max_input_length("bmd1905/vietnamese-correction-v2"), 512
        )
        self.assertEqual(
            run_seq2seq_vi.default_max_input_length("nrl-ai/vn-spell-correction-small"), 256
        )

    def test_tokenizer_diagnostics_counts_unk_and_truncation(self) -> None:
        class FakeTok:
            unk_token_id = 3
            vocab = {c: i + 10 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz0123456789.,% ")}

            def __call__(self, text, truncation=False, add_special_tokens=True):
                ids = [self.vocab.get(ch, self.unk_token_id) for ch in text]
                return {"input_ids": ([0] + ids + [2]) if add_special_tokens else ids}

        diag = run_seq2seq_vi.tokenizer_diagnostics(
            FakeTok(), ["abc 1.250", "abc ✓ 15%", "a" * 20], max_input_length=15
        )
        self.assertEqual(diag["unk_line_count"], 1)
        self.assertEqual(diag["unk_examples"][0]["unk_chars"], ["✓"])
        self.assertEqual(diag["truncated_input_count"], 1)

    def test_postprocess_nfc_and_whitespace(self) -> None:
        nfd = "  Doanh   thu\nthua\u0302\u0300n  "
        self.assertEqual(run_seq2seq_vi.postprocess_output(nfd), "Doanh thu thuần")

    def test_dry_run_end_to_end_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data_file = tmp_dir / "vi_test.jsonl"
            out_dir = tmp_dir / "predictions"
            log_dir = tmp_dir / "logs"

            rows = [
                {
                    "id": "vi_0001_light",
                    "lang": "vi",
                    "split": "test",
                    "noise": "light",
                    "doc_id": "HPG_2024",
                    "page": 1,
                    "has_number": True,
                    "source": "Doanh thu 1.250 ty",
                    "target": "Doanh thu 1.250 tỷ",
                    "error_types": [],
                },
                {
                    "id": "vi_0001_heavy",
                    "lang": "vi",
                    "split": "test",
                    "noise": "heavy",
                    "doc_id": "HPG_2024",
                    "page": 1,
                    "has_number": True,
                    "source": "Doanh thu 1.25O ty",
                    "target": "Doanh thu 1.250 tỷ",
                    "error_types": [],
                },
            ]
            data_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            argv = [
                "--model",
                "bmd1905/vietnamese-correction-v2",
                "--data",
                str(data_file),
                "--out_dir",
                str(out_dir),
                "--log_dir",
                str(log_dir),
                "--batch_size",
                "2",
                "--dry_run",
            ]
            run_seq2seq_vi.main(argv)

            light_out = out_dir / "vietnamese-correction-v2_vi_light.jsonl"
            heavy_out = out_dir / "vietnamese-correction-v2_vi_heavy.jsonl"
            self.assertTrue(light_out.exists())
            self.assertTrue(heavy_out.exists())

            pred_rows = run_seq2seq_vi.read_jsonl(light_out)
            self.assertEqual(len(pred_rows), 1)
            self.assertEqual(set(pred_rows[0].keys()), {"id", "source", "prediction"})
            self.assertEqual(pred_rows[0]["id"], "vi_0001_light")

            run_seq2seq_vi.main(argv)
            meta = json.loads(
                (log_dir / "vietnamese-correction-v2_vi_light.meta.json").read_text(encoding="utf-8")
            )
            self.assertEqual(meta["processed_this_run"], 0)
            self.assertEqual(meta["resumed_lines"], 1)


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeSeq2SeqTokenizer:
    eos_token_id = 2

    def __init__(self) -> None:
        self.inputs: list[str] = []

    def __call__(self, texts, **kwargs):
        self.inputs.extend(texts)
        return FakeBatch(input_ids=None)

    def batch_decode(self, outputs, skip_special_tokens=True):
        return [f"  out {i}  " for i in range(len(outputs))]


class TestRunSeq2SeqVIv2(unittest.TestCase):
    def test_run_name_and_prefix(self) -> None:
        self.assertEqual(
            run_seq2seq_vi.build_output_stem("F:/ckpt/byt5-ft", "vi", "light", run_name="byt5-ft"),
            "byt5-ft_vi_light",
        )
        self.assertEqual(run_seq2seq_vi.format_input("  thua\u0302\u0300n "), "thuần")
        self.assertEqual(run_seq2seq_vi.format_input(" thuan ", "sửa: "), "sửa: thuan")

    def test_dtype_rule_by_family(self) -> None:
        import torch

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
        ):
            self.assertEqual(run_seq2seq_vi.resolve_dtype("auto"), torch.float16)
            self.assertEqual(run_seq2seq_vi.resolve_dtype("auto", "mbart"), torch.float16)
            self.assertEqual(run_seq2seq_vi.resolve_dtype("auto", "t5"), torch.float32)
            self.assertEqual(run_seq2seq_vi.resolve_dtype("fp16", "mbart"), torch.float16)
            with self.assertRaises(ValueError):
                run_seq2seq_vi.resolve_dtype("fp16", "t5")
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)),
        ):
            self.assertEqual(run_seq2seq_vi.resolve_dtype("auto", "t5"), torch.bfloat16)

    def test_generate_batch_applies_prefix_beams_and_limit_flags(self) -> None:
        import torch

        tokenizer = FakeSeq2SeqTokenizer()
        model = mock.Mock(generation_config=mock.Mock(eos_token_id=2))
        model.generate.return_value = torch.tensor([[0, 5, 6], [0, 5, 2]])
        flags: list[bool] = []
        preds = run_seq2seq_vi.generate_batch(
            model, tokenizer, [" a ", "b"], device="cpu", max_input_length=16,
            max_new_tokens=2, prefix="vi: ", num_beams=3, limit_flags=flags,
        )
        self.assertEqual(tokenizer.inputs, ["vi: a", "vi: b"])
        self.assertEqual(model.generate.call_args.kwargs["num_beams"], 3)
        self.assertEqual(flags, [True, False])
        self.assertEqual(preds, ["out 0", "out 1"])

    def test_generate_batch_mbart_mapping_round_trip(self) -> None:
        import torch

        import train_common as tc

        source = "Lãi… ròng  12 tỷ"

        class EchoTokenizer(FakeSeq2SeqTokenizer):
            def batch_decode(self, outputs, skip_special_tokens=True):
                return list(self.inputs)

        tokenizer = EchoTokenizer()
        model = mock.Mock(generation_config=mock.Mock(eos_token_id=2))
        model.generate.return_value = torch.tensor([[0, 5, 2]])
        preds = run_seq2seq_vi.generate_batch(
            model, tokenizer, [source], device="cpu", max_input_length=64, max_new_tokens=8,
            prefix="ocr vi: ", mbart_mapping=True,
        )
        self.assertEqual(tokenizer.inputs, [tc.mbart_protect(f"ocr vi: {source}")])
        self.assertEqual(preds, [run_seq2seq_vi.postprocess_output(f"ocr vi: {source}")])
        self.assertIn("…", preds[0])

    def test_dry_run_with_v2_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data = tmp_dir / "vi_test.jsonl"
            rows = [
                {"id": f"vi_{i}_heavy", "lang": "vi", "split": "test", "noise": "heavy",
                 "source": source, "target": source}
                for i, source in enumerate(["Doanh thu", "", "Lợi nhuận"])
            ]
            data.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
            )
            argv = [
                "--model", "bmd1905/vietnamese-correction-v2", "--data", str(data),
                "--out_dir", str(tmp_dir / "pred"), "--log_dir", str(tmp_dir / "logs"),
                "--dry_run", "--run_name", "bartpho-syllable-ft", "--skip_empty_sources",
                "--prefix", "vi: ", "--revision", "abc123",
            ]
            run_seq2seq_vi.main(argv)
            preds = run_seq2seq_vi.read_jsonl(tmp_dir / "pred" / "bartpho-syllable-ft_vi_heavy.jsonl")
            self.assertEqual([row["prediction"] for row in preds], ["Doanh thu", "", "Lợi nhuận"])
            meta = json.loads(
                (tmp_dir / "logs" / "bartpho-syllable-ft_vi_heavy.meta.json").read_text("utf-8")
            )
            self.assertEqual(meta["empty_source_count"], 1)
            self.assertEqual(meta["empty_prediction_count"], 1)
            self.assertEqual(meta["max_new_tokens_hit_count"], 0)
            self.assertEqual(meta["prefix"], "vi: ")
            self.assertEqual(meta["revision"], "abc123")
            self.assertEqual(meta["run_config"]["num_beams"], 1)
            with self.assertRaises(ValueError):
                run_seq2seq_vi.main([*argv, "--num_beams", "2"])


class TestRunSeq2SeqVIv2Flag(unittest.TestCase):
    def test_v2_byt5_run_writes_by_lang_cells_and_scores(self) -> None:
        import torch
        from transformers import ByT5Tokenizer, T5Config, T5ForConditionalGeneration

        config = T5Config(
            vocab_size=384, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_decoder_layers=1,
            num_heads=2, decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
        )
        torch.manual_seed(0)
        model = T5ForConditionalGeneration(config).eval()
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.5)
        tokenizer = ByT5Tokenizer()
        rows = [
            {"id": "vi_1_light", "lang": "vi", "noise": "light", "source": "Doanh thu 1.25O"},
            {"id": "vi_2_heavy", "lang": "vi", "noise": "heavy", "source": "Lợi nhuạn"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data = tmp_dir / "vi_val.jsonl"
            data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
            load = mock.Mock(return_value=(model, tokenizer, torch.float32, torch.device("cpu")))
            outputs = {}
            for name, extra in (("plain", []), ("scored", ["--save_scores"])):
                with mock.patch.object(run_seq2seq_vi, "load_model_and_tokenizer", load):
                    run_seq2seq_vi.main([
                        "--v2", "--model", "google/byt5-small", "--family", "byt5",
                        "--run_name", "a0-s1", "--prefix", "ocr {lang}: ", "--data", str(data),
                        "--out_dir", str(tmp_dir / name / "pred"),
                        "--log_dir", str(tmp_dir / name / "logs"), *extra,
                    ])
                outputs[name] = (tmp_dir / name / "pred/by_lang/a0-s1-val_vi.jsonl").read_bytes()
            self.assertEqual(load.call_args.kwargs["family"], "byt5")
            self.assertEqual(outputs["plain"], outputs["scored"])
            cells = sorted(p.name for p in (tmp_dir / "scored/pred").glob("*.jsonl"))
            self.assertEqual(cells, ["a0-s1-val_vi_heavy.jsonl", "a0-s1-val_vi_light.jsonl"])
            meta = json.loads((tmp_dir / "scored/logs/a0-s1-val_vi.meta.json").read_text("utf-8"))
            scores = run_seq2seq_vi.read_jsonl(tmp_dir / "scored/logs/a0-s1-val_vi.scores.jsonl")
        self.assertEqual(meta["max_input_length"], 320)
        self.assertIsNone(meta["max_new_tokens"])
        self.assertEqual(meta["prefix_resolved"], "ocr vi: ")
        self.assertEqual([row["id"] for row in scores], ["vi_1_light", "vi_2_heavy"])

    def test_v2_detects_bartpho_as_bart_not_mbart50(self) -> None:
        import run_seq2seq_en

        config = SimpleNamespace(model_type="mbart", tokenizer_class="BartphoTokenizer")
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "vi_val.jsonl"
            data.write_text('{"id": "a", "lang": "vi", "source": "x"}\n', encoding="utf-8")
            with mock.patch.object(run_seq2seq_en, "read_model_config", return_value=config):
                run_seq2seq_vi.main([
                    "--v2", "--model", "nrl-ai/vn-spell-correction-small", "--run_name", "vn-s1",
                    "--data", str(data), "--dry_run",
                    "--out_dir", str(Path(tmp) / "p"), "--log_dir", str(Path(tmp) / "l"),
                ])
            meta = json.loads((Path(tmp) / "l/vn-s1-val_vi.meta.json").read_text("utf-8"))
        self.assertEqual(meta["family"], "bart")
        self.assertEqual(meta["max_input_length"], 256)

    def test_v2_option_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "vi_test.jsonl"
            data.write_text('{"id": "a", "source": "x"}\n', encoding="utf-8")
            base = ["--v2", "--family", "byt5", "--data", str(data),
                    "--out_dir", str(Path(tmp) / "p"), "--log_dir", str(Path(tmp) / "l")]
            with self.assertRaises(PermissionError):
                run_seq2seq_vi.main(base)
            with self.assertRaises(ValueError):
                run_seq2seq_vi.main([*base, "--max_new_tokens", "10", "--dry_run"])
            with self.assertRaises(ValueError):
                run_seq2seq_vi.main([*base, "--dtype", "fp16", "--dry_run", "--save_scores",
                                     "--num_beams", "2"])


if __name__ == "__main__":
    unittest.main()
