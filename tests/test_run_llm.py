"""Unit tests (chạy hoàn toàn trên CPU) cho src/run_llm.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import run_llm  # noqa: E402


class TestRunLLM(unittest.TestCase):
    def test_postprocess_clean(self) -> None:
        pred, err = run_llm.postprocess_output("Doanh thu thuần năm 2025 đạt 1.250 tỷ đồng")
        self.assertEqual(pred, "Doanh thu thuần năm 2025 đạt 1.250 tỷ đồng")
        self.assertFalse(err)

    def test_postprocess_prefix_quotes_multiline(self) -> None:
        raw = '\n\nDòng đã sửa: "Doanh thu thuần"\nGiải thích: đã thêm dấu.'
        pred, err = run_llm.postprocess_output(raw)
        self.assertEqual(pred, "Doanh thu thuần")
        self.assertTrue(err)

    def test_postprocess_english_prefix_and_think(self) -> None:
        raw = "<think>let me check...</think>\nCorrected line: “Net revenue increased 15%”"
        pred, err = run_llm.postprocess_output(raw)
        self.assertEqual(pred, "Net revenue increased 15%")
        self.assertTrue(err)

    def test_postprocess_empty(self) -> None:
        pred, err = run_llm.postprocess_output("   \n\t  ")
        self.assertEqual(pred, "")
        self.assertTrue(err)

    def test_postprocess_nfc_normalization(self) -> None:
        # "thuần" dạng NFD (chưa dựng sẵn) -> NFC
        nfd = "Doanh thu thua\u0302\u0300n"
        pred, err = run_llm.postprocess_output(nfd)
        self.assertEqual(pred, "Doanh thu thuần")
        self.assertFalse(err)

    def test_fill_prompt_with_braces_in_source(self) -> None:
        tmpl = "OCR: {source}\nFixed:"
        out = run_llm.fill_prompt(tmpl, "Chi phí {khác} là 100")
        self.assertEqual(out, "OCR: Chi phí {khác} là 100\nFixed:")

    def test_output_stem_naming(self) -> None:
        stem = run_llm.build_output_stem(
            "Qwen/Qwen3.5-2B", Path("prompts/vi_strict.txt"), lang="vi", noise="heavy"
        )
        self.assertEqual(stem, "qwen3.5-2b-strict_vi_heavy")

        stem_short = run_llm.build_output_stem(
            run_llm.resolve_model_id("Qwen3.5-2B"),
            Path("prompts/en_basic.txt"),
            lang="en",
            noise="light",
        )
        self.assertEqual(stem_short, "qwen3.5-2b-basic_en_light")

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
                    "doc_id": "VNM_2025",
                    "page": 1,
                    "has_number": True,
                    "source": "Doanh thu 1.25O ty",
                    "target": "Doanh thu 1.250 tỷ",
                    "error_types": [],
                },
                {
                    "id": "vi_0001_heavy",
                    "lang": "vi",
                    "split": "test",
                    "noise": "heavy",
                    "doc_id": "VNM_2025",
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
                "Qwen/Qwen3.5-2B",
                "--data",
                str(data_file),
                "--prompt",
                str(ROOT / "prompts/vi_basic.txt"),
                "--out_dir",
                str(out_dir),
                "--log_dir",
                str(log_dir),
                "--batch_size",
                "2",
                "--dry_run",
            ]
            run_llm.main(argv)

            light_out = out_dir / "qwen3.5-2b-basic_vi_light.jsonl"
            heavy_out = out_dir / "qwen3.5-2b-basic_vi_heavy.jsonl"
            self.assertTrue(light_out.exists())
            self.assertTrue(heavy_out.exists())

            pred_rows = run_llm.read_jsonl(light_out)
            self.assertEqual(len(pred_rows), 1)
            self.assertEqual(set(pred_rows[0].keys()), {"id", "source", "prediction"})
            self.assertEqual(pred_rows[0]["id"], "vi_0001_light")

            # Chạy lại với resume -> processed_this_run phải bằng 0
            run_llm.main(argv)
            meta = json.loads((log_dir / "qwen3.5-2b-basic_vi_light.meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["processed_this_run"], 0)
            self.assertEqual(meta["resumed_lines"], 1)


def write_rows(path: Path, sources: list[str], lang: str = "vi", noise: str = "light") -> None:
    rows = [
        {"id": f"{lang}_{i:04d}_{noise}", "lang": lang, "split": "test", "noise": noise,
         "source": source, "target": source}
        for i, source in enumerate(sources, 1)
    ]
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


class FakeChatTokenizer:
    eos_token = "<|im_end|>"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, **kwargs) -> str:
        self.calls.append(kwargs)
        content = messages[0]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": list(range(len(text.split())))}


class TestRunLLMv2Helpers(unittest.TestCase):
    def test_run_name_and_prompt_variant_override_stem(self) -> None:
        prompt = Path("prompts/v2/vi_sft.txt")
        self.assertEqual(
            run_llm.build_output_stem("Qwen/Qwen3.5-2B", prompt, "vi", "light"),
            "qwen3.5-2b-vi-sft_vi_light",
        )
        self.assertEqual(
            run_llm.build_output_stem(
                "Qwen/Qwen3.5-2B", prompt, "vi", "light", prompt_variant="basic"
            ),
            "qwen3.5-2b-basic_vi_light",
        )
        self.assertEqual(
            run_llm.build_output_stem(
                "/local/out/checkpoint-1000", prompt, "vi", "heavy",
                run_name="qwen3.5-2b-lora",
            ),
            "qwen3.5-2b-lora_vi_heavy",
        )

    def test_prompt_leak_detection(self) -> None:
        vi_basic = (ROOT / "prompts/vi_basic.txt").read_text(encoding="utf-8")
        vi_strict = (ROOT / "prompts/vi_strict.txt").read_text(encoding="utf-8")
        en_basic = (ROOT / "prompts/en_basic.txt").read_text(encoding="utf-8")
        first_line = run_llm.prompt_first_line(vi_strict)
        self.assertTrue(first_line)
        self.assertNotIn("{source}", first_line)

        self.assertTrue(run_llm.is_prompt_leak("Dòng OCR:", "", vi_basic))
        self.assertTrue(run_llm.is_prompt_leak("OCR line: Net revenue", "", en_basic))
        self.assertTrue(run_llm.is_prompt_leak(first_line, "", vi_strict))
        self.assertFalse(run_llm.is_prompt_leak("Doanh thu thuần", "Doanh thu thuan", vi_basic))
        self.assertFalse(
            run_llm.is_prompt_leak("Dòng OCR số 3 bị mờ", "Dòng OCR số 3 bi mo", vi_basic)
        )

    def test_first_line_complete_skips_think_block(self) -> None:
        self.assertFalse(run_llm.first_line_complete("Doanh thu"))
        self.assertFalse(run_llm.first_line_complete("\n\n"))
        self.assertTrue(run_llm.first_line_complete("Doanh thu\n"))
        self.assertFalse(run_llm.first_line_complete("<think>\nđang nghĩ\n"))
        self.assertFalse(run_llm.first_line_complete("<think>x</think>\n\nDoanh"))
        self.assertTrue(run_llm.first_line_complete("<think>x</think>\nDoanh thu\n"))

    def test_adaptive_token_budget(self) -> None:
        tok = FakeChatTokenizer()
        self.assertEqual(run_llm.adaptive_token_budget(tok, ["a b c", "a"], 256), 22)
        self.assertEqual(run_llm.adaptive_token_budget(tok, ["x " * 200], 256), 256)
        self.assertEqual(run_llm.adaptive_token_budget(tok, [], 256), 16)

    def test_shared_chat_formatting(self) -> None:
        tok = FakeChatTokenizer()
        template = "Sửa dòng OCR.\nDòng OCR: {source}\nDòng đã sửa:"
        prompt = run_llm.build_chat_prompt(tok, template, "Doanh thu {x}")
        self.assertEqual(
            prompt, run_llm.render_chat_prompt(tok, run_llm.fill_prompt(template, "Doanh thu {x}"), False)
        )
        self.assertIn("Dòng OCR: Doanh thu {x}\nDòng đã sửa:", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))
        self.assertIs(tok.calls[0]["enable_thinking"], False)
        self.assertTrue(tok.calls[0]["add_generation_prompt"])

        example_prompt, completion = run_llm.chat_training_example(
            tok, template, "Doanh thu", "Doanh thu thuần"
        )
        self.assertEqual(example_prompt, run_llm.build_chat_prompt(tok, template, "Doanh thu"))
        self.assertEqual(completion, "Doanh thu thuần<|im_end|>")

    def test_adapter_base_matching(self) -> None:
        self.assertTrue(run_llm.adapter_base_matches("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-2B"))
        self.assertTrue(run_llm.adapter_base_matches("Qwen/Qwen3.5-2B", "/local/models/qwen3.5-2b/"))
        self.assertFalse(run_llm.adapter_base_matches("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B"))
        self.assertFalse(run_llm.adapter_base_matches(None, "Qwen/Qwen3.5-2B"))

    def test_rejects_invalid_new_options(self) -> None:
        base = ["--data", "data/vi_test.jsonl", "--prompt", "prompts/vi_basic.txt", "--dry_run"]
        with self.assertRaises(ValueError):
            run_llm.main([*base, "--run_name", "Bad_Name"])
        with self.assertRaises(ValueError):
            run_llm.main([*base, "--num_beams", "0"])
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            run_llm.main([*base, "--adapter", str(Path(tmp) / "missing")])


class TestRunLLMv2Main(unittest.TestCase):
    """Chạy main() với mô hình giả để kiểm tra các cờ v2 mà không cần GPU."""

    SOURCES = ["Doanh thu 1.25O ty", "", "Lợi nhuan gộp"]

    def run_main(self, tmp_dir: Path, extra: list[str]) -> tuple[list[list[str]], dict, list[dict]]:
        data = tmp_dir / "vi_test.jsonl"
        write_rows(data, self.SOURCES)
        calls: list[list[str]] = []

        def fake_generate_batch(model, tokenizer, prompts, is_multimodal, max_new_tokens,
                                diagnostics=None, num_beams=1, stop_at_newline=False):
            calls.append(prompts)
            outputs = []
            for prompt in prompts:
                if "1.25O" in prompt:
                    text, reason = "Doanh thu 1.250 tỷ", "eos"
                elif "Lợi nhuan" in prompt:
                    text, reason = "Dòng OCR: Lợi nhuận gộp", "max_new_tokens"
                else:
                    text, reason = "Dòng OCR:", "eos"
                diagnostics.append({"generated_tokens_including_eos": 3, "stop_reason": reason})
                outputs.append((text, text))
            return outputs

        fake_load = mock.Mock(return_value=(object(), None, "FakeLM", "torch.float32", False))
        argv = [
            "--model", "Qwen/Qwen3.5-2B", "--data", str(data),
            "--prompt", str(ROOT / "prompts/vi_basic.txt"),
            "--out_dir", str(tmp_dir / "pred"), "--log_dir", str(tmp_dir / "logs"),
            "--batch_size", "4", *extra,
        ]
        with (
            mock.patch.object(run_llm, "load_model_and_tokenizer", fake_load),
            mock.patch.object(run_llm, "generate_batch", side_effect=fake_generate_batch),
        ):
            run_llm.main(argv)
        stem = next((tmp_dir / "pred").glob("*.jsonl")).stem
        preds = [row["prediction"] for row in run_llm.read_jsonl(tmp_dir / "pred" / f"{stem}.jsonl")]
        meta = json.loads((tmp_dir / "logs" / f"{stem}.meta.json").read_text(encoding="utf-8"))
        raw = run_llm.read_jsonl(tmp_dir / "logs" / f"{stem}.raw.jsonl")
        return calls, {"stem": stem, "preds": preds, **meta}, raw

    def test_defaults_keep_v1_behaviour(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls, meta, _ = self.run_main(Path(tmp), [])
        self.assertEqual(len(calls[0]), 3)
        self.assertEqual(meta["stem"], "qwen3.5-2b-basic_vi_light")
        self.assertEqual(meta["preds"], ["Doanh thu 1.250 tỷ", "Dòng OCR:", "Dòng OCR: Lợi nhuận gộp"])
        self.assertEqual(meta["prompt_leak_count"], 0)
        self.assertEqual(meta["empty_source_count"], 1)
        self.assertEqual(meta["max_new_tokens_hit_count"], 1)
        self.assertEqual(meta["num_beams"], 1)
        self.assertEqual(meta["decoding"], "greedy")
        self.assertEqual(meta["run_config"]["num_beams"], 1)

    def test_skip_empty_and_leak_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls, meta, raw = self.run_main(
                Path(tmp),
                ["--skip_empty_sources", "--leak_fallback", "--run_name", "qwen3.5-2b-lora",
                 "--num_beams", "2", "--revision", "abc123"],
            )
        self.assertEqual(len(calls[0]), 2)
        self.assertTrue(all("{source}" not in prompt for prompt in calls[0]))
        self.assertEqual(meta["stem"], "qwen3.5-2b-lora_vi_light")
        self.assertEqual(meta["preds"], ["Doanh thu 1.250 tỷ", "", "Lợi nhuan gộp"])
        self.assertEqual(meta["empty_source_count"], 1)
        self.assertEqual(meta["empty_prediction_count"], 1)
        self.assertEqual(meta["prompt_leak_count"], 1)
        self.assertEqual(meta["format_error_count"], 1)
        self.assertEqual(meta["max_new_tokens_hit_count"], 1)
        self.assertEqual(meta["decoding"], "beam")
        self.assertEqual(meta["run_config"]["num_beams"], 2)
        self.assertEqual(meta["run_config"]["revision"], "abc123")
        self.assertEqual(meta["revision"], "abc123")
        self.assertEqual([row["stop_reason"] for row in raw], ["eos", "empty_source", "max_new_tokens"])
        self.assertEqual([row["prompt_leak"] for row in raw], [False, False, True])

    def test_num_beams_is_part_of_the_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data = tmp_dir / "vi_test.jsonl"
            write_rows(data, ["Doanh thu"])
            argv = [
                "--model", "Qwen/Qwen3.5-2B", "--data", str(data),
                "--prompt", str(ROOT / "prompts/vi_basic.txt"),
                "--out_dir", str(tmp_dir / "pred"), "--log_dir", str(tmp_dir / "logs"), "--dry_run",
            ]
            run_llm.main(argv)
            with self.assertRaisesRegex(ValueError, "fingerprint|Cấu hình"):
                run_llm.main([*argv, "--num_beams", "2"])


class CharTokenizer:
    """Mỗi id là mã ký tự, đủ để giải mã phần sinh thêm trong stopping criteria."""

    def batch_decode(self, rows, skip_special_tokens=True):
        return ["".join(chr(i) for i in row.tolist()) for row in rows]


class TestNewlineStopping(unittest.TestCase):
    def test_stops_each_row_after_its_first_line(self) -> None:
        import torch

        prompt = [ord(c) for c in "P:\n"]
        rows = [prompt + [ord(c) for c in text] for text in ("ab\n", "\nab", "abc")]
        criteria = run_llm.newline_stopping_criteria(CharTokenizer(), len(prompt))
        done = criteria(torch.tensor(rows), None)
        self.assertEqual(done.tolist(), [True, False, False])


class TestRunLLMResumeCounts(unittest.TestCase):
    def test_leak_and_limit_counts_survive_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            data = tmp_dir / "vi_test.jsonl"
            write_rows(data, ["Lợi nhuan gộp", "", "Doanh thu 1.25O ty"])
            crash = {"on": True}

            def fake_generate_batch(model, tokenizer, prompts, is_multimodal, max_new_tokens,
                                    diagnostics=None, num_beams=1, stop_at_newline=False):
                if "1.25O" in prompts[0]:
                    if crash["on"]:
                        raise RuntimeError("gián đoạn")
                    text, reason = "Doanh thu 1.250 tỷ", "eos"
                else:
                    text, reason = "Dòng OCR: Lợi nhuận gộp", "max_new_tokens"
                diagnostics.append({"generated_tokens_including_eos": 3, "stop_reason": reason})
                return [(text, text)]

            argv = [
                "--model", "Qwen/Qwen3.5-2B", "--data", str(data),
                "--prompt", str(ROOT / "prompts/vi_basic.txt"),
                "--out_dir", str(tmp_dir / "pred"), "--log_dir", str(tmp_dir / "logs"),
                "--batch_size", "1", "--skip_empty_sources", "--leak_fallback",
            ]
            fake_load = mock.Mock(return_value=(object(), None, "FakeLM", "torch.float32", False))
            with (
                mock.patch.object(run_llm, "load_model_and_tokenizer", fake_load),
                mock.patch.object(run_llm, "generate_batch", side_effect=fake_generate_batch),
            ):
                with self.assertRaisesRegex(RuntimeError, "gián đoạn"):
                    run_llm.main(argv)
                crash["on"] = False
                run_llm.main(argv)
            meta = json.loads(
                (tmp_dir / "logs" / "qwen3.5-2b-basic_vi_light.meta.json").read_text("utf-8")
            )
        self.assertEqual(meta["resumed_lines"], 2)
        self.assertEqual(meta["prompt_leak_count"], 1)
        self.assertEqual(meta["max_new_tokens_hit_count"], 1)
        self.assertEqual(meta["format_error_count"], 1)
        self.assertEqual(meta["empty_prediction_count"], 1)


V2_ROWS = [
    {"id": "vi_a_light", "lang": "vi", "split": "val", "noise": "light", "doc_id": "VNM_2025",
     "has_number": True, "source": "Doanh thu 1.25O ty", "target": "Doanh thu 1.250 tỷ",
     "error_types": ["SO"]},
    {"id": "vi_a_heavy", "lang": "vi", "split": "val", "noise": "heavy", "doc_id": "VNM_2025",
     "has_number": True, "source": "Doanh thu l.25O ty", "target": "Doanh thu 1.250 tỷ",
     "error_types": ["SO", "DAU"]},
    {"id": "vi_b_heavy", "lang": "vi", "split": "val", "noise": "heavy", "doc_id": "VNM_2025",
     "has_number": False, "source": "", "target": "", "error_types": []},
    {"id": "vi_c_light", "lang": "vi", "split": "val", "noise": "light", "doc_id": "FPT_2024",
     "has_number": False, "source": "Lợi nhuận gộp", "target": "Lợi nhuận gộp",
     "error_types": []},
]
FORBIDDEN = ("target", "has_number", "noise", "error_types")


def tiny_chat_model():
    import torch
    from transformers import ByT5Tokenizer, Qwen2Config, Qwen2ForCausalLM

    tokenizer = ByT5Tokenizer()
    tokenizer.chat_template = "{% for m in messages %}<{{ m['content'] }}>{% endfor %}"
    config = Qwen2Config(
        vocab_size=384, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
        eos_token_id=1, pad_token_id=0,
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.5)
    tokenizer.padding_side = "left"
    return model, tokenizer


class TestRunLLMv2EndToEnd(unittest.TestCase):
    """--v2 trên mô hình Qwen2 rất nhỏ chạy CPU (bộ tách từ byte, không cần mạng)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.model, self.tokenizer = tiny_chat_model()
        self.prompt = self.tmp / "vi_sft.txt"
        self.prompt.write_text("Sửa dòng OCR:\n{source}\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write_data(self, name: str, rows: list[dict]) -> Path:
        path = self.tmp / name
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    def run_v2(self, data: Path, out: str, extra: list[str] = ()) -> tuple[Path, Path]:
        load = mock.Mock(return_value=(self.model, self.tokenizer, "FakeLM", "torch.float32", False))
        argv = [
            "--v2", "--model", "Qwen/Qwen3.5-0.8B", "--run_name", "llm-0.8-s1",
            "--data", str(data), "--prompt", str(self.prompt), "--batch_size", "2",
            "--out_dir", str(self.tmp / out / "pred"), "--log_dir", str(self.tmp / out / "logs"),
            *extra,
        ]
        with mock.patch.object(run_llm, "load_model_and_tokenizer", load):
            run_llm.main(argv)
        self.assertEqual(load.call_args.kwargs["family"], "qwen")
        self.assertEqual(load.call_args.kwargs["model_class"], "AutoModelForCausalLM")
        return self.tmp / out / "pred", self.tmp / out / "logs"

    def test_outputs_scores_and_cell_views(self) -> None:
        data = self.write_data("vi_val.jsonl", V2_ROWS)
        pred, logs = self.run_v2(data, "a", ["--save_scores"])
        by_lang = pred / "by_lang" / "llm-0.8-s1-val_vi.jsonl"
        rows = run_llm.read_jsonl(by_lang)
        self.assertEqual([r["id"] for r in rows], [r["id"] for r in V2_ROWS])
        self.assertNotIn(b"\r", by_lang.read_bytes())
        self.assertEqual(
            sorted(p.name for p in pred.glob("*.jsonl")),
            ["llm-0.8-s1-val_vi_heavy.jsonl", "llm-0.8-s1-val_vi_light.jsonl"],
        )
        heavy = run_llm.read_jsonl(pred / "llm-0.8-s1-val_vi_heavy.jsonl")
        self.assertEqual([r["id"] for r in heavy], ["vi_a_heavy", "vi_b_heavy"])
        meta = json.loads((logs / "llm-0.8-s1-val_vi.meta.json").read_text("utf-8"))
        self.assertTrue(meta["run_config"]["v2"])
        self.assertIsNone(meta["noise"])
        self.assertEqual(meta["split"], "val")
        self.assertEqual(meta["postprocess"]["applied_by"], "evaluator")
        self.assertTrue(meta["stop_at_newline"])
        self.assertEqual(meta["model_kernel_backend"], "not_applicable")
        for path in (meta["output_path"], meta["scores_path"], *meta["cell_files"]):
            self.assertNotIn("\\", path)
        raw = run_llm.read_jsonl(logs / "llm-0.8-s1-val_vi.raw.jsonl")
        for row, rec in zip(raw, V2_ROWS):
            n_tokens = len(self.tokenizer(rec["source"], add_special_tokens=False)["input_ids"])
            self.assertEqual(row["max_new_tokens"], 2 * n_tokens + 16)
        scores = run_llm.read_jsonl(logs / "llm-0.8-s1-val_vi.scores.jsonl")
        self.assertEqual([s["id"] for s in scores], [r["id"] for r in V2_ROWS])
        for score, row in zip(scores, raw):
            self.assertEqual(score["text"], row["decoded_output"])
            self.assertEqual(len(score["logprobs"]), len(score["char_end"]))
            self.assertLessEqual(score["num_tokens"], row["max_new_tokens"])
            self.assertTrue(all(value <= 0 for value in score["logprobs"]))

    def test_grammar_mode_uses_number_placeholders_like_training(self) -> None:
        data = self.write_data("vi_val.jsonl", V2_ROWS)
        prompts: list[str] = []

        def echo(**kwargs):
            prompts.extend(kwargs["prompts"])
            diagnostics = kwargs["diagnostics"]
            lines = [p.split("Sửa dòng OCR:\n", 1)[1].split("\n", 1)[0]
                     for p in kwargs["prompts"]]
            diagnostics.extend({"generated_tokens_including_eos": 3, "stop_reason": "eos"}
                               for _ in lines)
            return [(line, line) for line in lines]

        with mock.patch.object(run_llm, "generate_batch", side_effect=echo):
            pred, _ = self.run_v2(data, "gec", ["--mode", "gec", "--skip_empty_sources"])
        self.assertTrue(any("Doanh thu <N0>O ty" in p for p in prompts))
        self.assertFalse(any("1.25O" in p for p in prompts))
        rows = run_llm.read_jsonl(pred / "by_lang" / "llm-0.8-s1-val_vi.jsonl")
        self.assertEqual([r["prediction"] for r in rows], [r["source"] for r in V2_ROWS])
        self.assertEqual(rows[1]["prediction"], "Doanh thu l.25O ty")
        with self.assertRaises(ValueError):
            run_llm.main(["--mode", "gec", "--data", str(data), "--prompt", str(self.prompt),
                          "--out_dir", str(self.tmp / "p"), "--log_dir", str(self.tmp / "l"),
                          "--dry_run"])

    def test_scores_do_not_change_greedy_output(self) -> None:
        data = self.write_data("vi_val.jsonl", V2_ROWS)
        plain, _ = self.run_v2(data, "plain")
        scored, _ = self.run_v2(data, "scored", ["--save_scores"])
        name = "by_lang/llm-0.8-s1-val_vi.jsonl"
        self.assertEqual((plain / name).read_bytes(), (scored / name).read_bytes())

    def test_output_does_not_depend_on_forbidden_fields(self) -> None:
        full = self.write_data("vi_val.jsonl", V2_ROWS)
        stripped_dir = self.tmp / "stripped"
        stripped_dir.mkdir()
        stripped = stripped_dir / "vi_val.jsonl"
        stripped.write_text("".join(
            json.dumps({k: v for k, v in row.items() if k not in FORBIDDEN}, ensure_ascii=False)
            + "\n" for row in V2_ROWS
        ), encoding="utf-8")
        a_pred, a_logs = self.run_v2(full, "full", ["--save_scores"])
        b_pred, b_logs = self.run_v2(stripped, "stripped", ["--save_scores"])
        for left, right in (
            (a_pred / "by_lang/llm-0.8-s1-val_vi.jsonl", b_pred / "by_lang/llm-0.8-s1-val_vi.jsonl"),
            (a_logs / "llm-0.8-s1-val_vi.scores.jsonl", b_logs / "llm-0.8-s1-val_vi.scores.jsonl"),
        ):
            self.assertEqual(left.read_bytes(), right.read_bytes())
        self.assertEqual(list(b_pred.glob("*.jsonl")), [])

    def test_refuses_test_split_without_official_flag(self) -> None:
        data = self.write_data("vi_test.jsonl", V2_ROWS)
        load = mock.Mock()
        with mock.patch.object(run_llm, "load_model_and_tokenizer", load):
            with self.assertRaisesRegex(PermissionError, "official_test"):
                run_llm.main([
                    "--v2", "--model", "Qwen/Qwen3.5-0.8B", "--data", str(data),
                    "--prompt", str(self.prompt), "--out_dir", str(self.tmp / "p"),
                    "--log_dir", str(self.tmp / "l"),
                ])
        load.assert_not_called()

    def test_local_checkpoint_on_test_needs_v2_official_run(self) -> None:
        ckpt = self.tmp / "ckpt"
        ckpt.mkdir()
        (ckpt / "config.json").write_text("{}", encoding="utf-8")
        data = self.write_data("vi_test.jsonl", V2_ROWS)
        base = ["--model", str(ckpt), "--run_name", "x", "--data", str(data),
                "--prompt", str(self.prompt), "--out_dir", str(self.tmp / "p"),
                "--log_dir", str(self.tmp / "l")]
        with self.assertRaises(PermissionError):
            run_llm.main(base)
        with self.assertRaisesRegex(ValueError, "--v2"):
            run_llm.main([*base, "--official_test"])
        from v2paths import V1PathError

        with self.assertRaises(V1PathError):
            run_llm.main([*base[:-4], "--out_dir", str(ROOT / "results/predictions"), "--dry_run"])

    def test_official_test_run_is_logged(self) -> None:
        data = self.write_data("vi_test.jsonl", V2_ROWS)
        log = self.tmp / "test_access.log"
        protocol = {"protocol_sha256": "b" * 64, "protocol_commit": "c", "git_head": "h"}
        with (
            mock.patch.object(run_llm.runner_v2.provenance, "verify_protocol", return_value=protocol),
            mock.patch.object(run_llm.runner_v2.provenance, "TEST_ACCESS_LOG", log),
        ):
            pred, logs = self.run_v2(data, "official", ["--official_test", "--save_scores"])
        entries = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
        self.assertEqual([e["event"] for e in entries], ["start", "done"])
        self.assertEqual(entries[0]["tool"], "run_llm")
        self.assertEqual(entries[0]["run_name"], "llm-0.8-s1")
        self.assertEqual(len(entries[1]["output_files"]), 4)
        meta = json.loads((logs / "llm-0.8-s1-test_vi.meta.json").read_text("utf-8"))
        self.assertEqual(meta["run_config"]["protocol_sha256"], "b" * 64)
        self.assertEqual(meta["protocol"], protocol)

    def test_v2_rejects_v1_length_options(self) -> None:
        data = self.write_data("vi_val.jsonl", V2_ROWS)
        for extra in (["--max_new_tokens", "64"], ["--adaptive_max_new_tokens"], ["--noise", "light"],
                      ["--leak_fallback"]):
            with self.assertRaises(ValueError, msg=extra):
                run_llm.main(["--v2", "--data", str(data), "--prompt", str(self.prompt),
                              "--dry_run", "--out_dir", str(self.tmp / "p"),
                              "--log_dir", str(self.tmp / "l"), *extra])


@unittest.skipUnless(importlib.util.find_spec("peft"), "cần peft để kiểm tra --adapter")
class TestApplyLoraAdapter(unittest.TestCase):
    def setUp(self) -> None:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.base_dir = tmp / "tiny-qwen"
        self.adapter_dir = tmp / "lora"
        config = Qwen2Config(
            vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
        )
        torch.manual_seed(0)
        Qwen2ForCausalLM(config).save_pretrained(self.base_dir)
        lora = LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                          init_lora_weights=False)
        get_peft_model(AutoModelForCausalLM.from_pretrained(self.base_dir), lora).save_pretrained(
            self.adapter_dir
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def q_proj(self, model):
        return model.model.layers[0].self_attn.q_proj

    def test_merges_lora_into_base(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(self.base_dir)
        before = self.q_proj(base).weight.detach().clone()
        merged, info = run_llm.apply_lora_adapter(base, self.adapter_dir, str(self.base_dir))
        self.assertEqual(info["adapter_lora_layers"], 2)
        self.assertEqual(info["adapter_tensors"], 4)
        self.assertEqual(info["adapter_base"], str(self.base_dir))
        self.assertNotIn("Peft", type(merged).__name__)
        self.assertFalse(torch.allclose(self.q_proj(merged).weight, before))

    def test_rejects_adapter_trained_on_another_base(self) -> None:
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(self.base_dir)
        with self.assertRaisesRegex(ValueError, "không khớp"):
            run_llm.apply_lora_adapter(base, self.adapter_dir, "Qwen/Qwen3.5-4B")

    def test_rejects_adapter_that_does_not_load_into_this_class(self) -> None:
        from transformers import AutoModel

        backbone = AutoModel.from_pretrained(self.base_dir)
        with self.assertRaisesRegex(RuntimeError, "không được nạp đủ"):
            run_llm.apply_lora_adapter(backbone, self.adapter_dir, str(self.base_dir))


if __name__ == "__main__":
    unittest.main()
