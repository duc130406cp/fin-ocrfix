"""Unit tests chạy trên CPU cho src/run_seq2seq_en.py."""

from __future__ import annotations

import contextlib
import io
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
import run_seq2seq_en  # noqa: E402


class TestRunSeq2SeqEn(unittest.TestCase):
    def test_model_resolution_and_stem_naming(self) -> None:
        self.assertEqual(
            run_seq2seq_en.resolve_model_id("coedit-large"),
            "grammarly/coedit-large",
        )
        self.assertEqual(
            run_seq2seq_en.resolve_model_id("grammarly/coedit-large"),
            "grammarly/coedit-large",
        )
        self.assertEqual(
            run_seq2seq_en.build_output_stem("grammarly/coedit-large", "en", "light"),
            "coedit-large_en_light",
        )
        self.assertEqual(
            run_seq2seq_en.build_output_stem("baseline", "vi", "heavy", baseline=True),
            "baseline_vi_heavy",
        )

    def test_format_input_and_postprocess(self) -> None:
        prefix = "Fix grammatical errors in this sentence: "
        inp = run_seq2seq_en.format_seq2seq_input("  Net revenue increased l5%  ", prefix)
        self.assertEqual(
            inp,
            "Fix grammatical errors in this sentence: Net revenue increased l5%",
        )

        pred, echoed = run_seq2seq_en.postprocess_seq2seq_output(
            "Net revenue increased 15%", prefix=prefix
        )
        self.assertEqual(pred, "Net revenue increased 15%")
        self.assertFalse(echoed)

        pred_echo, echoed_flag = run_seq2seq_en.postprocess_seq2seq_output(
            "Fix grammatical errors in this sentence:   Net revenue\n  increased 15% ",
            prefix=prefix,
        )
        self.assertEqual(pred_echo, "Net revenue increased 15%")
        self.assertTrue(echoed_flag)

    def test_baseline_generation_vi_and_en(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vi_file = tmp_dir / "vi_test.jsonl"
            en_file = tmp_dir / "en_test.jsonl"
            out_dir = tmp_dir / "predictions"
            log_dir = tmp_dir / "logs"

            # Gồm cả ký tự NFD để kiểm tra chuẩn hoá NFC trong baseline
            vi_rows = [
                {
                    "id": "vi_0001_light",
                    "lang": "vi",
                    "split": "test",
                    "noise": "light",
                    "source": "Doanh thu thua\u0302\u0300n nam 2025",
                    "target": "Doanh thu thuần năm 2025",
                },
                {
                    "id": "vi_0001_heavy",
                    "lang": "vi",
                    "split": "test",
                    "noise": "heavy",
                    "source": "Doanh thu thuan nam 2O25",
                    "target": "Doanh thu thuần năm 2025",
                },
            ]
            en_rows = [
                {
                    "id": "en_0001_light",
                    "lang": "en",
                    "split": "test",
                    "noise": "light",
                    "source": "Profit after tax reached l5%",
                    "target": "Profit after tax reached 15%",
                },
                {
                    "id": "en_0001_heavy",
                    "lang": "en",
                    "split": "test",
                    "noise": "heavy",
                    "source": "Proflt after tax reached l5%",
                    "target": "Profit after tax reached 15%",
                },
            ]
            vi_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in vi_rows) + "\n",
                encoding="utf-8",
            )
            en_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in en_rows) + "\n",
                encoding="utf-8",
            )

            written = run_seq2seq_en.main(
                [
                    "--baseline",
                    "--data",
                    str(vi_file),
                    str(en_file),
                    "--out_dir",
                    str(out_dir),
                    "--log_dir",
                    str(log_dir),
                ]
            )
            self.assertEqual(len(written), 4)

            expected_files = [
                "baseline_vi_light.jsonl",
                "baseline_vi_heavy.jsonl",
                "baseline_en_light.jsonl",
                "baseline_en_heavy.jsonl",
            ]
            for fname in expected_files:
                self.assertTrue((out_dir / fname).exists(), f"Thiếu {fname}")

            vi_light_preds = run_seq2seq_en.read_jsonl(out_dir / "baseline_vi_light.jsonl")
            self.assertEqual(len(vi_light_preds), 1)
            self.assertEqual(set(vi_light_preds[0].keys()), {"id", "source", "prediction"})
            self.assertEqual(vi_light_preds[0]["prediction"], "Doanh thu thuần nam 2025")

    def test_coedit_dry_run_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            en_file = tmp_dir / "en_test.jsonl"
            out_dir = tmp_dir / "predictions"
            log_dir = tmp_dir / "logs"

            en_rows = [
                {
                    "id": "en_0001_light",
                    "lang": "en",
                    "split": "test",
                    "noise": "light",
                    "doc_id": "VNM_2025_EN",
                    "page": 5,
                    "has_number": True,
                    "source": "Net revenue reached VND 1,25O billion",
                    "target": "Net revenue reached VND 1,250 billion",
                    "error_types": ["SO"],
                },
                {
                    "id": "en_0002_light",
                    "lang": "en",
                    "split": "test",
                    "noise": "light",
                    "doc_id": "VNM_2025_EN",
                    "page": 6,
                    "has_number": False,
                    "source": "The Cornpany maintained stable operations",
                    "target": "The Company maintained stable operations",
                    "error_types": ["KT"],
                },
                {
                    "id": "en_0001_heavy",
                    "lang": "en",
                    "split": "test",
                    "noise": "heavy",
                    "doc_id": "VNM_2025_EN",
                    "page": 5,
                    "has_number": True,
                    "source": "Net revenue reached VND l,25O blllion",
                    "target": "Net revenue reached VND 1,250 billion",
                    "error_types": ["SO", "KT"],
                },
            ]
            en_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in en_rows) + "\n",
                encoding="utf-8",
            )

            argv = [
                "--model",
                "grammarly/coedit-large",
                "--data",
                str(en_file),
                "--prefix",
                "Fix grammatical errors in this sentence: ",
                "--out_dir",
                str(out_dir),
                "--log_dir",
                str(log_dir),
                "--batch_size",
                "2",
                "--dry_run",
            ]
            run_seq2seq_en.main(argv)

            light_path = out_dir / "coedit-large_en_light.jsonl"
            heavy_path = out_dir / "coedit-large_en_heavy.jsonl"
            self.assertTrue(light_path.exists())
            self.assertTrue(heavy_path.exists())

            light_preds = run_seq2seq_en.read_jsonl(light_path)
            self.assertEqual([r["id"] for r in light_preds], ["en_0001_light", "en_0002_light"])
            self.assertEqual(set(light_preds[0].keys()), {"id", "source", "prediction"})

            # Chạy lại với resume -> không xử lý lại dòng nào nhưng vẫn giữ nguyên thống kê tập output
            run_seq2seq_en.main(argv)
            meta = json.loads(
                (log_dir / "coedit-large_en_light.meta.json").read_text(encoding="utf-8")
            )
            self.assertEqual(meta["processed_this_run"], 0)
            self.assertEqual(meta["resumed_lines"], 2)
            self.assertEqual(meta["unchanged_count"], 2)
            self.assertNotIn("\\", meta["output_path"])
            self.assertNotIn("\\", meta["data_path"])


def patch_cuda(available: bool, bf16: bool = False, capability: tuple[int, int] = (7, 5)):
    import torch

    return (
        mock.patch.object(torch.cuda, "is_available", return_value=available),
        mock.patch.object(torch.cuda, "is_bf16_supported", return_value=bf16),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=capability),
    )


class TestSeq2SeqV2Options(unittest.TestCase):
    def test_run_name_overrides_stem(self) -> None:
        self.assertEqual(
            run_seq2seq_en.build_output_stem(
                "/local/out/checkpoint-1000", "en", "heavy", run_name="byt5-small-ft-s42"
            ),
            "byt5-small-ft-s42_en_heavy",
        )

    def test_t5_family_never_runs_in_fp16(self) -> None:
        import torch

        for model_type in ("t5", "mt5"):
            with self.assertRaises(ValueError):
                run_seq2seq_en.resolve_seq2seq_dtype("fp16", model_type)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(run_seq2seq_en.resolve_seq2seq_dtype("fp16"), torch.float16)

        turing, ampere = patch_cuda(True, False, (7, 5)), patch_cuda(True, True, (8, 9))
        with turing[0], turing[1], turing[2]:
            self.assertEqual(run_seq2seq_en.resolve_seq2seq_dtype("auto", "t5"), torch.float32)
        with ampere[0], ampere[1], ampere[2]:
            self.assertEqual(run_seq2seq_en.resolve_seq2seq_dtype("auto", "t5"), torch.bfloat16)
        cpu = patch_cuda(False)
        with cpu[0], cpu[1], cpu[2]:
            self.assertEqual(run_seq2seq_en.resolve_seq2seq_dtype("auto", "t5"), torch.float32)

    def test_token_limit_flags(self) -> None:
        import torch

        self.assertTrue(run_seq2seq_en.reached_token_limit([5, 6, 7], {1}, 3))
        self.assertFalse(run_seq2seq_en.reached_token_limit([5, 6, 1], {1}, 3))
        self.assertFalse(run_seq2seq_en.reached_token_limit([5, 1], {1}, 3))

        model = mock.Mock(generation_config=mock.Mock(eos_token_id=1))
        tokenizer = mock.Mock(eos_token_id=1)
        outputs = torch.tensor([[0, 5, 6, 7], [0, 5, 1, 0], [0, 1, 0, 0]])
        self.assertEqual(
            run_seq2seq_en.seq2seq_limit_flags(model, tokenizer, outputs, 3), [True, False, False]
        )

    def test_dry_run_skips_empty_sources_and_records_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data = tmp_dir / "en_test.jsonl"
            rows = [
                {"id": f"en_{i}_heavy", "lang": "en", "split": "test", "noise": "heavy",
                 "source": source, "target": source}
                for i, source in enumerate(["Net revenue l5%", "  ", "Total assets"])
            ]
            data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            argv = [
                "--model", "google/byt5-small", "--data", str(data), "--prefix", "",
                "--out_dir", str(tmp_dir / "pred"), "--log_dir", str(tmp_dir / "logs"),
                "--dry_run", "--run_name", "byt5-small-ft-s42", "--skip_empty_sources",
                "--revision", "abc123",
            ]
            run_seq2seq_en.main(argv)
            preds = run_seq2seq_en.read_jsonl(tmp_dir / "pred" / "byt5-small-ft-s42_en_heavy.jsonl")
            self.assertEqual(
                [row["prediction"] for row in preds], ["Net revenue l5%", "", "Total assets"]
            )
            meta = json.loads(
                (tmp_dir / "logs" / "byt5-small-ft-s42_en_heavy.meta.json").read_text("utf-8")
            )
            self.assertEqual(meta["empty_source_count"], 1)
            self.assertEqual(meta["max_new_tokens_hit_count"], 0)
            self.assertEqual(meta["run_name"], "byt5-small-ft-s42")
            self.assertEqual(meta["revision"], "abc123")
            self.assertEqual(meta["run_config"]["num_beams"], 1)
            self.assertEqual(meta["run_config"]["prefix"], "")
            with self.assertRaises(ValueError):
                run_seq2seq_en.main([*argv, "--num_beams", "4"])

    def test_local_checkpoint_is_fingerprinted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt = tmp_dir / "checkpoint-1000"
            ckpt.mkdir()
            (ckpt / "config.json").write_text('{"model_type": "t5"}', encoding="utf-8")
            (ckpt / "model.safetensors").write_bytes(b"weights")
            data = tmp_dir / "en_test.jsonl"
            data.write_text(
                json.dumps({"id": "en_1_light", "lang": "en", "noise": "light", "source": "a",
                            "target": "a"}) + "\n",
                encoding="utf-8",
            )
            argv = [
                "--model", str(ckpt), "--data", str(data), "--run_name", "byt5-small-ft",
                "--out_dir", str(tmp_dir / "pred"), "--log_dir", str(tmp_dir / "logs"),
                "--dry_run",
            ]
            run_seq2seq_en.main(argv)
            meta_path = tmp_dir / "logs" / "byt5-small-ft_en_light.meta.json"
            first = json.loads(meta_path.read_text("utf-8"))
            self.assertEqual(
                first["run_config"]["checkpoint_sha256"], provenance.checkpoint_fingerprint(ckpt)
            )
            (ckpt / "model.safetensors").write_bytes(b"other weights")
            with self.assertRaises(ValueError):
                run_seq2seq_en.main(argv)


def tiny_byt5():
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
    return model, ByT5Tokenizer()


V2_ROWS = [
    {"id": "en_a_light", "lang": "en", "noise": "light", "source": "Net revenue l5%",
     "target": "Net revenue 15%"},
    {"id": "vi_a_heavy", "lang": "vi", "noise": "heavy", "source": "Doanh thu 1.25O",
     "target": "Doanh thu 1.250"},
    {"id": "en_b_heavy", "lang": "en", "noise": "heavy", "source": "", "target": ""},
]


class TestRunSeq2SeqEnV2(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.model, self.tokenizer = tiny_byt5()
        self.data = self.tmp / "val.jsonl"
        self.data.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in V2_ROWS), "utf-8"
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_v2(self, out: str, extra: list[str] = ()) -> tuple[Path, Path, list[dict]]:
        calls: list[dict] = []
        real = run_seq2seq_en.generate_seq2seq_batch

        def spy(**kwargs):
            calls.append(kwargs)
            return real(**kwargs)

        load = mock.Mock(return_value=(self.model, self.tokenizer, "FakeT5", "torch.float32"))
        argv = [
            "--v2", "--model", "google/byt5-base", "--family", "byt5", "--run_name", "s2s-b-s1",
            "--prefix", "ocr {lang}: ", "--data", str(self.data), "--batch_size", "2",
            "--out_dir", str(self.tmp / out / "pred"), "--log_dir", str(self.tmp / out / "logs"),
            *extra,
        ]
        with (
            mock.patch.object(run_seq2seq_en, "load_seq2seq_model_and_tokenizer", load),
            mock.patch.object(run_seq2seq_en, "generate_seq2seq_batch", side_effect=spy),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                run_seq2seq_en.main(argv)
        self.assertEqual(load.call_args.kwargs["family"], "byt5")
        return self.tmp / out / "pred", self.tmp / out / "logs", calls

    def test_family_rules_cell_views_and_scores(self) -> None:
        pred, logs, calls = self.run_v2("a", ["--save_scores", "--skip_empty_sources"])
        by_lang = sorted(p.name for p in (pred / "by_lang").glob("*.jsonl"))
        self.assertEqual(by_lang, ["s2s-b-s1-val_en.jsonl", "s2s-b-s1-val_vi.jsonl"])
        self.assertEqual(
            sorted(p.name for p in pred.glob("*.jsonl")),
            ["s2s-b-s1-val_en_heavy.jsonl", "s2s-b-s1-val_en_light.jsonl",
             "s2s-b-s1-val_vi_heavy.jsonl"],
        )
        prefixes = {call["prefix"] for call in calls}
        self.assertEqual(prefixes, {"ocr en: ", "ocr vi: "})
        for call in calls:
            self.assertEqual(call["max_source_length"], 320)
            self.assertEqual(
                call["row_budgets"], [runner_v2_budget(s) for s in call["sources"]]
            )
        meta = json.loads((logs / "s2s-b-s1-val_en.meta.json").read_text("utf-8"))
        self.assertEqual(meta["family"], "byt5")
        self.assertEqual(meta["prefix_resolved"], "ocr en: ")
        self.assertEqual(meta["postprocess"]["applied_by"], "evaluator")
        self.assertIsNone(meta["run_config"]["noise"])
        scores = run_seq2seq_en.read_jsonl(logs / "s2s-b-s1-val_en.scores.jsonl")
        self.assertEqual([row["id"] for row in scores], ["en_a_light", "en_b_heavy"])
        self.assertEqual(scores[1]["skipped"], "empty_source")
        self.assertGreater(scores[0]["num_tokens"], 0)
        self.assertLessEqual(scores[0]["num_tokens"], runner_v2_budget("Net revenue l5%"))

    def test_scores_do_not_change_output(self) -> None:
        plain, _, _ = self.run_v2("plain")
        scored, _, _ = self.run_v2("scored", ["--save_scores"])
        for name in ("by_lang/s2s-b-s1-val_en.jsonl", "by_lang/s2s-b-s1-val_vi.jsonl"):
            self.assertEqual((plain / name).read_bytes(), (scored / name).read_bytes())

    def test_output_does_not_depend_on_forbidden_fields(self) -> None:
        full_pred, full_logs, _ = self.run_v2("full", ["--save_scores"])
        stripped = self.tmp / "stripped_input"
        stripped.mkdir()
        self.data = stripped / "val.jsonl"
        self.data.write_text("".join(
            json.dumps({k: v for k, v in row.items() if k not in ("target", "noise")},
                       ensure_ascii=False) + "\n"
            for row in V2_ROWS
        ), "utf-8")
        bare_pred, bare_logs, _ = self.run_v2("bare", ["--save_scores"])
        for lang in ("en", "vi"):
            name = f"s2s-b-s1-val_{lang}"
            self.assertEqual(
                (full_pred / "by_lang" / f"{name}.jsonl").read_bytes(),
                (bare_pred / "by_lang" / f"{name}.jsonl").read_bytes(),
            )
            self.assertEqual(
                (full_logs / f"{name}.scores.jsonl").read_bytes(),
                (bare_logs / f"{name}.scores.jsonl").read_bytes(),
            )
        self.assertEqual(list(bare_pred.glob("*.jsonl")), [])

    def test_context_matches_training_format(self) -> None:
        import train_common as tc

        side = self.tmp / "val_context.jsonl"
        side.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in [
            {"id": "en_a_light", "prev": {"source": "Revenue"}, "next": None},
            {"id": "vi_a_heavy", "prev": None, "next": {"source": "Chi phí"}},
            {"id": "en_b_heavy", "prev": None, "next": None},
        ]), "utf-8")
        _, logs, calls = self.run_v2("ctx", ["--context", "--context_file", str(side)])
        seen = {}
        for call in calls:
            for source, (prev, next_) in zip(call["sources"], call["contexts"]):
                seen[source] = run_seq2seq_en.format_context_input(source, call["prefix"],
                                                                   prev, next_)
            self.assertEqual(call["max_source_length"], tc.CONTEXT_SOURCE_LIMIT["byt5"])
        example = tc.Example("vi_a_heavy", "vi", tc.OCR, "Doanh thu 1.25O", "", None, "Chi phí")
        self.assertEqual(seen["Doanh thu 1.25O"],
                         tc.format_seq2seq(example, context=True).source)
        meta = json.loads((logs / "s2s-b-s1-val_vi.meta.json").read_text("utf-8"))
        self.assertTrue(meta["run_config"]["context"])
        with self.assertRaises(ValueError):
            self.run_v2("no-flag", ["--context_file", str(side)])
        other = self.tmp / "test_context.jsonl"
        other.write_text(side.read_text("utf-8"), "utf-8")
        with self.assertRaises(ValueError):
            self.run_v2("wrong-set", ["--context", "--context_file", str(other)])

    def test_grammar_mode_uses_number_placeholders_like_training(self) -> None:
        calls: list[dict] = []

        def echo(**kwargs):
            calls.append(kwargs)
            return list(kwargs["sources"])

        load = mock.Mock(return_value=(self.model, self.tokenizer, "FakeT5", "torch.float32"))
        argv = [
            "--v2", "--mode", "gec", "--model", "google/byt5-base", "--family", "byt5",
            "--run_name", "gr-s2s-s1", "--prefix", "gec {lang}: ", "--data", str(self.data),
            "--batch_size", "2", "--skip_empty_sources", "--out_dir", str(self.tmp / "gec" / "pred"),
            "--log_dir", str(self.tmp / "gec" / "logs"),
        ]
        with (
            mock.patch.object(run_seq2seq_en, "load_seq2seq_model_and_tokenizer", load),
            mock.patch.object(run_seq2seq_en, "generate_seq2seq_batch", side_effect=echo),
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                run_seq2seq_en.main(argv)
        sources = sorted(s for call in calls for s in call["sources"])
        self.assertEqual(sources, ["Doanh thu <N0>O", "Net revenue l<N0>%"])
        # Ngân sách tính trên nguồn gốc có số, như train_seq2seq.predict.
        originals = {"Doanh thu <N0>O": "Doanh thu 1.25O", "Net revenue l<N0>%": "Net revenue l5%"}
        for call in calls:
            self.assertEqual(call["row_budgets"],
                             [runner_v2_budget(originals[s]) for s in call["sources"]])
        rows = run_seq2seq_en.read_jsonl(self.tmp / "gec" / "pred" / "by_lang" / "gr-s2s-s1-val_vi.jsonl")
        self.assertEqual(rows[0]["prediction"], "Doanh thu 1.25O")
        with self.assertRaises(ValueError):
            run_seq2seq_en.main(["--mode", "gec", "--data", str(self.data), "--dry_run",
                                 "--family", "byt5", "--out_dir", str(self.tmp / "p"),
                                 "--log_dir", str(self.tmp / "l")])

    def test_rejected_option_combinations(self) -> None:
        common = ["--data", str(self.data), "--dry_run", "--family", "byt5",
                  "--out_dir", str(self.tmp / "p"), "--log_dir", str(self.tmp / "l")]
        for argv in (
            ["--v2", *common, "--baseline"],
            ["--v2", *common, "--max_new_tokens", "64"],
            [*common, "--official_test"],
        ):
            with self.assertRaises(ValueError, msg=argv):
                run_seq2seq_en.main(argv)

    def test_test_split_requires_official_flag(self) -> None:
        test_data = self.tmp / "en_test.jsonl"
        test_data.write_text(self.data.read_text("utf-8"), "utf-8")
        with self.assertRaises(PermissionError):
            run_seq2seq_en.main([
                "--v2", "--family", "byt5", "--data", str(test_data),
                "--out_dir", str(self.tmp / "p"), "--log_dir", str(self.tmp / "l"),
            ])


class TestMbartMapping(unittest.TestCase):
    """Ánh xạ '…' và khoảng trắng kép của train_common chỉ áp cho checkpoint mBART-50 đã fine-tune."""

    SOURCE = "Lãi… ròng  12 tỷ"

    def test_generate_maps_like_training_and_restores(self) -> None:
        import torch

        import train_common as tc

        seen: list[str] = []

        def tokenizer(texts, **kwargs):
            seen.extend(texts)
            return {"input_ids": torch.zeros((len(texts), 1), dtype=torch.long)}

        tokenizer.batch_decode = lambda outputs, skip_special_tokens=True: list(seen)
        model = SimpleNamespace(generate=lambda **kwargs: torch.zeros((1, 2), dtype=torch.long),
                                generation_config=None)
        decoded = run_seq2seq_en.generate_seq2seq_batch(
            model, tokenizer, [f" {self.SOURCE} "], "ocr vi: ", 8, mbart_mapping=True
        )
        example = tc.Example("a", "vi", tc.OCR, self.SOURCE, self.SOURCE)
        self.assertEqual(seen, [tc.mbart_protect(tc.format_seq2seq(example).source)])
        self.assertNotIn("…", seen[0])
        self.assertNotIn("  ", seen[0])
        self.assertEqual(decoded, [f"ocr vi: {self.SOURCE}"])
        seen.clear()
        plain = run_seq2seq_en.generate_seq2seq_batch(
            model, tokenizer, [self.SOURCE], "ocr vi: ", 8
        )
        self.assertEqual(seen, [f"ocr vi: {self.SOURCE}"])
        self.assertEqual(plain, seen)

    def test_main_maps_only_trained_mbart_checkpoints(self) -> None:
        import train_common as tc

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data = tmp_dir / "val.jsonl"
            data.write_text(json.dumps({"id": "vi_a_light", "lang": "vi", "noise": "light",
                                        "source": self.SOURCE}, ensure_ascii=False) + "\n",
                            encoding="utf-8")
            ckpt = tmp_dir / "mbart-ft"
            ckpt.mkdir()
            (ckpt / "config.json").write_text("{}", encoding="utf-8")
            model, tokenizer = tiny_byt5()
            cases = {"google/byt5-base": None, str(ckpt): True}
            for model_id, expected in cases.items():
                if expected:
                    (ckpt / tc.TRAINING_MANIFEST).write_text(json.dumps(
                        {"kind": "seq2seq", "runner": {"family": "mbart"}}), encoding="utf-8")
                calls: list[dict] = []
                load = mock.Mock(return_value=(model, tokenizer, "FakeT5", "torch.float32"))
                out = tmp_dir / ("mapped" if expected else "plain")
                argv = ["--v2", "--model", model_id, "--family", "byt5", "--run_name", "m-s1",
                        "--prefix", "ocr {lang}: ", "--data", str(data),
                        "--out_dir", str(out / "pred"), "--log_dir", str(out / "logs")]
                with (
                    mock.patch.object(run_seq2seq_en, "load_seq2seq_model_and_tokenizer", load),
                    mock.patch.object(run_seq2seq_en, "generate_seq2seq_batch",
                                      side_effect=lambda **kw: calls.append(kw) or ["x"]),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    run_seq2seq_en.main(argv)
                self.assertEqual(calls[0].get("mbart_mapping"), expected, model_id)
                meta = json.loads((out / "logs" / "m-s1-val_vi.meta.json").read_text("utf-8"))
                self.assertEqual(meta["run_config"].get("mbart_mapping"), expected, model_id)


def runner_v2_budget(source: str) -> int:
    import runner_v2

    return runner_v2.byt5_budget(source.strip())


if __name__ == "__main__":
    unittest.main()
