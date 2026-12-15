"""Kiểm thử src/train_llm.py trên Qwen3.5 rất nhỏ (lớp Qwen3_5ForCausalLM, cấu hình ngẫu nhiên) với bộ
tách từ byte, CPU, fp32: loss chỉ trên phần trả lời, vài bước toàn phần và LoRA, nhánh B2, tiếp tục."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

HAS_DEPS = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "safetensors", "jiwer"))
HAS_PEFT = HAS_DEPS and importlib.util.find_spec("peft") is not None


def _has_qwen35() -> bool:
    if not HAS_DEPS:
        return False
    try:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig  # noqa: F401
    except ImportError:
        return False
    return True


HAS_QWEN35 = _has_qwen35()

if HAS_DEPS:
    import torch

    import train_common as tc
    import train_llm

CHAT_TEMPLATE = (
    "{% for m in messages %}<{{ m['content'] }}>{% endfor %}"
    "{% if add_generation_prompt %}{% if enable_thinking is defined and not enable_thinking %}"
    "#{% else %}?{% endif %}{% endif %}"
)


def tiny_tokenizer():
    from transformers import ByT5Tokenizer

    tokenizer = ByT5Tokenizer()
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def tiny_model():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=384, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"],
        pad_token_id=0, eos_token_id=1, bos_token_id=2, tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(config)


def write_rows(path: Path, count: int, offset: int = 0) -> Path:
    rows = [{
        "id": f"r{i}", "lang": "vi" if i % 2 else "en", "source": f"Tài sản {i}O{'x' * (i % 4)}",
        "target": f"Tài sản {i}0{'x' * (i % 4)}", "noise": "light",
    } for i in range(offset, offset + count)]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


@unittest.skipUnless(HAS_QWEN35, "cần torch, transformers có Qwen3.5, safetensors, jiwer")
class AnswerLossTest(unittest.TestCase):
    def test_labelled_positions_loss_equals_full_logits_loss(self):
        model = tiny_model().eval()
        tokenizer = tiny_tokenizer()
        rows = [tc.Example("a", "vi", tc.OCR, "Năm 2O24", "Năm 2024"),
                tc.Example("b", "en", tc.OCR, "Total assets of the Group 1,25O", "Total assets 1,250"),
                tc.Example("c", "vi", tc.GEC, "Lãi 12 tỷ", "Lãi 12 tỷ.")]
        kept, sequences, prompt_lengths, dropped, _ = train_llm.encode_examples(
            rows, tokenizer, context=False, max_tokens=384
        )
        self.assertEqual(len(kept), 3)
        self.assertEqual(len({len(s) for s in sequences}), 3)
        batch = train_llm.make_collate(sequences, prompt_lengths, 0)([0, 1, 2])
        with torch.no_grad():
            reference = model(**batch).loss
            total = train_llm.answer_loss(model, batch)
        self.assertTrue(torch.allclose(total / train_llm.count_targets(batch), reference,
                                       atol=1e-6))

    def test_prompt_matches_runner_and_labels_cover_answer_only(self):
        from run_llm import build_chat_prompt

        tokenizer = tiny_tokenizer()
        ex = tc.Example("a", "vi", tc.OCR, "Năm 2O24", "Năm 2024")
        kept, sequences, prompt_lengths, _, templates = train_llm.encode_examples(
            [ex], tokenizer, context=False, max_tokens=384
        )
        prompt = build_chat_prompt(tokenizer, templates["ocr_vi"], "Năm 2O24")
        self.assertTrue(prompt.endswith("#"))
        self.assertEqual(prompt, "<Correct OCR errors [vi]:\nNăm 2O24>#")
        self.assertEqual(sequences[0][: prompt_lengths[0]], tokenizer(prompt)["input_ids"])
        batch = train_llm.make_collate(sequences, prompt_lengths, 0)([0])
        answer = [t for t in batch["labels"][0].tolist() if t != -100]
        self.assertEqual(tokenizer.decode(answer), "Năm 2024</s>")

    def test_placeholders_only_in_grammar_mode(self):
        tokenizer = tiny_tokenizer()
        rows = [tc.Example("a", "vi", tc.OCR, "Lãi 12 tỷ", "Lãi 12 tỷ"),
                tc.Example("b", "vi", tc.GEC, "Lãi 12 tỷ", "Lãi 12 tỷ.")]
        _, sequences, _, _, _ = train_llm.encode_examples(rows, tokenizer, context=False,
                                                          max_tokens=384)
        texts = [tokenizer.decode(s) for s in sequences]
        self.assertNotIn("<N0>", texts[0])
        self.assertIn("Lãi 12 tỷ", texts[0])
        self.assertIn("Lãi <N0> tỷ.", texts[1])
        self.assertIn("Correct grammar errors [vi]:", texts[1])

    def test_too_long_examples_are_dropped(self):
        rows = [tc.Example("a", "vi", tc.OCR, "x" * 50, "x" * 50)]
        kept, _, _, dropped, _ = train_llm.encode_examples(rows, tiny_tokenizer(), context=False,
                                                           max_tokens=60)
        self.assertEqual((kept, dropped), ([], {"too_long": 1}))


@unittest.skipUnless(HAS_QWEN35, "cần torch, transformers có Qwen3.5, safetensors, jiwer")
class TrainLLMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.base = cls.tmp / "base"
        tiny_model().save_pretrained(cls.base)
        tiny_tokenizer().save_pretrained(cls.base)
        cls.train = write_rows(cls.tmp / "train.jsonl", 12)
        cls.val = write_rows(cls.tmp / "val.jsonl", 4, offset=50)

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(False)
        cls._tmp.cleanup()

    def run_train(self, output: str, *extra: str) -> Path | None:
        argv = [
            "--model", str(self.base), "--train", str(self.train), "--val", str(self.val),
            "--output_dir", str(self.tmp / output), "--seed", "2", "--lr", "1e-3",
            "--batch_size", "2", "--grad_accum", "2", "--device", "cpu", "--log_every", "1",
            "--eval_batch_size", "4", *extra,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            return train_llm.main(argv)

    def manifest(self, out: Path) -> dict:
        return json.loads((out / tc.TRAINING_MANIFEST).read_text(encoding="utf-8"))

    def test_full_fine_tune_three_steps(self):
        out = self.run_train("full", "--budget_examples", "12", "--eval_every", "3",
                             "--system", "LLM-0.8")
        names = {p.name for p in out.iterdir()}
        self.assertTrue({"model.safetensors", "config.json", "prompt_ocr_vi.txt",
                         "prompt_ocr_en.txt", tc.TRAINING_MANIFEST} <= names)
        self.assertEqual((out / "prompt_ocr_vi.txt").read_bytes(),
                         "Correct OCR errors [vi]:\n{source}".encode("utf-8"))
        manifest = self.manifest(out)
        self.assertEqual(manifest["kind"], "llm")
        self.assertEqual(manifest["training"]["steps"], 3)
        self.assertEqual(manifest["recipe"]["method"], "full")
        self.assertEqual(manifest["recipe"]["weight_decay"], 0.01)
        self.assertEqual(manifest["recipe"]["lr_grid"], [1e-5, 2e-5, 5e-5])
        self.assertFalse(manifest["recipe"]["lr_in_plan_grid"])
        self.assertFalse(manifest["recipe"]["enable_thinking"])
        self.assertEqual(manifest["base_model"]["model_class"], "Qwen3_5ForCausalLM")
        self.assertEqual(manifest["system"], "LLM-0.8")
        self.assertEqual(manifest["selection"]["best_step"], 3)
        self.assertIn("model_kernel_backend", manifest["model_kernel"])

        from transformers import AutoModelForCausalLM

        reloaded = AutoModelForCausalLM.from_pretrained(out)
        self.assertEqual(type(reloaded).__name__, "Qwen3_5ForCausalLM")

    def test_padding_check_val_train_curve_and_split_val_files(self):
        rows = [json.loads(line) for line in self.val.read_text(encoding="utf-8").splitlines()]
        val_vi = self.tmp / "val_vi.jsonl"
        val_en = self.tmp / "val_en.jsonl"
        for path, lang in ((val_vi, "vi"), (val_en, "en")):
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows
                                    if r["lang"] == lang), encoding="utf-8")
        curve = self.tmp / "val_train_llm.jsonl"
        curve.write_text("".join(
            json.dumps({**r, "id": f"vt{i}", "split": "val_train"}, ensure_ascii=False) + "\n"
            for i, r in enumerate(rows)), encoding="utf-8")
        out = self.run_train("curve", "--budget_examples", "8", "--eval_every", "1",
                             "--val", str(val_vi), str(val_en), "--val_train", str(curve))
        manifest = self.manifest(out)
        self.assertEqual(manifest["val_data"]["records"], len(rows))
        self.assertEqual([f["name"] for f in manifest["val_data"]["files"]],
                         ["val_vi.jsonl", "val_en.jsonl"])
        self.assertTrue(manifest["padding_check"]["checked"])
        history = manifest["training"]["eval_history"]
        self.assertEqual(len(history), 2)
        self.assertTrue(all(row["val_train_loss"] > 0 for row in history))
        self.assertEqual(manifest["selection"]["best_val_cer"],
                         min(row["cer"] for row in history))

    def test_resume_matches_uninterrupted_run(self):
        common = ("--budget_examples", "16", "--eval_every", "2", "--state_every", "2",
                  "--keep_scratch")
        self.run_train("ref", *common)
        self.assertIsNone(self.run_train("cut", *common, "--stop_after_steps", "3"))
        self.run_train("cut", *common, "--resume")
        self.assertEqual((self.tmp / "ref" / "model.safetensors").read_bytes(),
                         (self.tmp / "cut" / "model.safetensors").read_bytes())
        self.assertEqual(self.manifest(self.tmp / "cut")["training"]["resumed_from_step"], 2)

    @unittest.skipUnless(HAS_PEFT, "cần peft")
    def test_lora_b2_adapter_and_dsc_reload(self):
        out = self.run_train("b2", "--arm", "B2", "--budget_examples", "12", "--eval_every", "3",
                             "--lr", "2e-4")
        names = {p.name for p in out.iterdir()}
        self.assertTrue({"adapter_config.json", "adapter_model.safetensors", tc.DSC_WEIGHTS,
                         tc.DSC_CONFIG} <= names)
        manifest = self.manifest(out)
        self.assertEqual(manifest["recipe"]["method"], "lora")
        self.assertEqual(manifest["recipe"]["lora"]["r"], 16)
        self.assertEqual(manifest["recipe"]["lora"]["alpha"], 32)
        self.assertEqual(manifest["recipe"]["lora"]["dropout"], 0.05)
        self.assertTrue(manifest["recipe"]["lr_in_plan_grid"])
        self.assertEqual(manifest["dsc"]["arm"], "B2")
        self.assertIn("in_proj_qkv", manifest["recipe"]["lora"]["target_modules"])
        self.assertIn("q_proj", manifest["recipe"]["lora"]["target_modules"])
        self.assertNotIn("lm_head", manifest["recipe"]["lora"]["target_modules"])

        import dsc
        from peft import PeftModel
        from safetensors.torch import load_file

        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(self.base)
        info = tc.attach_saved_dsc(base, out)
        self.assertEqual(info["arm"], "B2")
        saved = load_file(str(out / tc.DSC_WEIGHTS))
        for name, value in dsc.dsc_state_dict(base).items():
            self.assertTrue(torch.equal(value, saved[name]), name)
        model = PeftModel.from_pretrained(base, out)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([[5, 6, 7, 8]])).logits
        self.assertTrue(torch.isfinite(logits).all())

    @unittest.skipUnless(HAS_PEFT, "cần peft")
    def test_lora_trained_conv_is_saved(self):
        out = self.run_train("b3", "--arm", "B3", "--budget_examples", "8", "--eval_every", "2",
                             "--lr", "2e-4")
        manifest = self.manifest(out)
        self.assertEqual((manifest["recipe"]["lora"]["r"], manifest["recipe"]["lora"]["alpha"]),
                         (28, 56))
        self.assertTrue(manifest["recipe"]["lora"]["train_conv"])
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(self.base)
        before = {n: p.clone() for n, p in base.named_parameters() if "conv1d" in n}
        loaded = tc.load_extra_weights(base, out)
        self.assertEqual(sorted(before), loaded)
        after = dict(base.named_parameters())
        self.assertTrue(any(not torch.equal(before[n], after[n]) for n in loaded))

    def test_linear_targets_and_arm_presets(self):
        self.assertEqual(
            train_llm.linear_targets(tiny_model()),
            ["down_proj", "gate_proj", "in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z",
             "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj"],
        )
        base = ["--train", "t", "--val", "v", "--output_dir", "o", "--seed", "1", "--lr", "1e-4"]
        args = train_llm.parse_args([*base, "--arm", "B1"])
        self.assertEqual((args.method, args.lora_r, args.lora_alpha, args.train_conv),
                         ("lora", 16, 32, True))
        self.assertEqual(train_llm.parse_args(base).method, "full")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            train_llm.parse_args([*base, "--arm", "B0", "--method", "full"])


if __name__ == "__main__":
    unittest.main()
