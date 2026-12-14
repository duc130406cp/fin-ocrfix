"""Kiểm thử src/train_seq2seq.py trên T5 rất nhỏ với bộ tách từ ByT5, CPU, fp32: vài bước huấn luyện,
checkpoint và manifest, tiếp tục sau khi bị ngắt, nhánh DSC nạp lại qua runner."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

HAS_DEPS = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "safetensors", "jiwer"))

if HAS_DEPS:
    import torch

    import train_common as tc
    import train_seq2seq


def tiny_checkpoint(directory: Path) -> Path:
    from transformers import ByT5Tokenizer, T5Config, T5ForConditionalGeneration

    config = T5Config(
        vocab_size=384, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_decoder_layers=2,
        num_heads=4, feed_forward_proj="gated-gelu", decoder_start_token_id=0, pad_token_id=0,
        eos_token_id=1, tie_word_embeddings=False, dropout_rate=0.1,
    )
    torch.manual_seed(0)
    T5ForConditionalGeneration(config).save_pretrained(directory)
    ByT5Tokenizer().save_pretrained(directory)
    return directory


def write_rows(path: Path, count: int, offset: int = 0) -> Path:
    rows = []
    for i in range(offset, offset + count):
        lang = "vi" if i % 2 else "en"
        rows.append({
            "id": f"r{i}", "lang": lang, "source": f"Tổng tài sản {i}O {'x' * (i % 5)}",
            "target": f"Tổng tài sản {i}0 {'x' * (i % 5)}", "noise": "heavy" if i % 3 else "light",
            "prev": {"source": f"trên {i}"}, "next": None, "words": [],
        })
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


@unittest.skipUnless(HAS_DEPS, "cần torch, transformers, safetensors, jiwer")
class TrainSeq2SeqTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.base = tiny_checkpoint(cls.tmp / "base")
        cls.train = write_rows(cls.tmp / "train.jsonl", 14)
        cls.val = write_rows(cls.tmp / "val.jsonl", 6, offset=100)

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(False)
        cls._tmp.cleanup()

    def run_train(self, output: str, *extra: str) -> Path | None:
        argv = [
            "--model", str(self.base), "--train", str(self.train), "--val", str(self.val),
            "--output_dir", str(self.tmp / output), "--seed", "3", "--lr", "1e-3",
            "--batch_size", "2", "--grad_accum", "2", "--device", "cpu", "--log_every", "1",
            *extra,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            return train_seq2seq.main(argv)

    def final_state(self, output: str) -> dict:
        state = torch.load(self.tmp / f"{output}.work" / "state" / tc.STATE_FILE,
                           weights_only=False)
        return state["trainable"]

    def test_three_steps_checkpoint_and_manifest(self):
        out = self.run_train("plain", "--budget_examples", "12", "--eval_every", "2",
                             "--system", "S2S-B")
        self.assertEqual(out, (self.tmp / "plain").resolve())
        names = {p.name for p in out.iterdir()}
        self.assertTrue({"model.safetensors", "config.json", "training_manifest.json"} <= names)
        self.assertNotIn(tc.BEST_INFO, names)
        self.assertFalse((self.tmp / "plain.work").exists())
        manifest = json.loads((out / "training_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["kind"], "seq2seq")
        self.assertEqual(manifest["training"]["steps"], 3)
        self.assertEqual(manifest["recipe"]["optimizer"], "adamw")
        self.assertEqual(manifest["recipe"]["weight_decay"], 0.01)
        self.assertEqual(manifest["recipe"]["effective_batch"], 4)
        self.assertEqual(manifest["recipe"]["precision"], "fp32")
        self.assertFalse(manifest["recipe"]["packing"])
        self.assertEqual(manifest["base_model"]["family"], "byt5")
        self.assertEqual(manifest["runner"]["prefix"], "ocr {lang}: ")
        self.assertEqual(manifest["system"], "S2S-B")
        self.assertEqual(manifest["dsc"], {"arm": "none"})
        from provenance import stream_hash

        self.assertEqual(manifest["train_data"]["files"][0]["sha256"], stream_hash(self.train))
        self.assertEqual(manifest["val_data"]["records"], 6)
        self.assertEqual(manifest["train_data"]["composition"], {"ocr_en": 7, "ocr_vi": 7})
        self.assertIn("code_commit", manifest)
        self.assertIn("src/train_seq2seq.py", manifest["code_sha256_lf"])
        self.assertIn("transformers", manifest["versions"])
        steps = [row["step"] for row in manifest["training"]["eval_history"]]
        self.assertEqual(steps, [2, 3])
        best = manifest["selection"]["best_step"]
        cers = {row["step"]: row["cer"] for row in manifest["training"]["eval_history"]}
        self.assertEqual(manifest["selection"]["best_val_cer"], min(cers.values()))
        self.assertEqual(cers[best], min(cers.values()))
        self.assertEqual(set(manifest["training"]["eval_history"][0]["cer_cells"]),
                         {"en_heavy", "en_light", "vi_heavy", "vi_light"})
        from provenance import checkpoint_files, read_training_manifest

        self.assertEqual(read_training_manifest(out)["config_fingerprint"],
                         manifest["config_fingerprint"])
        self.assertIn("training_manifest.json", checkpoint_files(out))

    def test_fraction_run_keeps_fp32_adafactor_state_under_bf16(self):
        out = self.run_train("fraction", "--budget_examples", "8", "--eval_every", "2",
                             "--train_fraction", "0.5", "--optimizer", "adafactor",
                             "--precision", "bf16")
        manifest = json.loads((out / "training_manifest.json").read_text(encoding="utf-8"))
        rows = [tc.Example(json.loads(line)["id"], "vi", "ocr", "", "")
                for line in self.train.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(manifest["train_data"]["fraction"], 0.5)
        self.assertEqual(manifest["train_data"]["examples_before_fraction"], 14)
        self.assertEqual(manifest["train_data"]["examples_before_filter"],
                         len(tc.fraction_subset(rows, 0.5)))
        self.assertEqual(manifest["recipe"]["precision"], "bf16")
        self.assertEqual(manifest["recipe"]["optimizer_state_dtype"], ["float32"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train_seq2seq.parse_args(["--model", "m", "--train", "t", "--val", "v",
                                      "--output_dir", "o", "--seed", "1", "--lr", "1e-3",
                                      "--train_fraction", "0"])

    def test_mode_share_fixes_the_grammar_share_of_the_budget(self):
        gram = self.tmp / "gram.jsonl"
        gram.write_text("".join(
            json.dumps({"id": f"g{i}", "lang": "vi", "source": "Loi nhuan tang",
                        "target": "Lợi nhuận tăng"}, ensure_ascii=False) + "\n"
            for i in range(2)), encoding="utf-8")
        out = self.run_train("share", "--budget_examples", "10", "--eval_every", "2",
                             "--train", str(self.train), f"{gram}@gec", "--mode_share", "gec=0.3")
        manifest = json.loads((out / "training_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["train_data"]["mode_share"], {"gec": 0.3})
        composition = manifest["train_data"]["composition"]
        self.assertEqual(composition["gec_vi"], 3)
        self.assertEqual(sum(composition.values()), 10)
        base = ["--model", "m", "--train", "t", "--val", "v", "--output_dir", "o", "--seed", "1",
                "--lr", "1e-3"]
        for bad in (["--mode_share", "gec=0.3"], ["--budget_examples", "8", "--mode_share", "gec"],
                    ["--budget_examples", "8", "--mode_share", "xx=0.3"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                train_seq2seq.parse_args([*base, *bad])

    def test_val_train_is_curve_only_and_padding_is_checked(self):
        rows = [json.loads(line) for line in self.train.read_text(encoding="utf-8").splitlines()]
        mixed = self.tmp / "mixed.jsonl"
        mixed.write_text("".join(
            json.dumps({**row, "split": "val_train" if i < 4 else "train"}, ensure_ascii=False)
            + "\n" for i, row in enumerate(rows)), encoding="utf-8")
        curve = self.tmp / "val_train.jsonl"
        curve.write_text(mixed.read_text(encoding="utf-8"), encoding="utf-8")
        argv = [
            "--model", str(self.base), "--train", str(mixed), "--val", str(self.val),
            "--val_train", str(curve), "--output_dir", str(self.tmp / "curve"), "--seed", "3",
            "--lr", "1e-3", "--batch_size", "2", "--grad_accum", "2", "--device", "cpu",
            "--budget_examples", "8", "--eval_every", "1",
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            out = train_seq2seq.main(argv)
        manifest = json.loads((out / tc.TRAINING_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["train_data"]["skipped"], {"val_train": 4})
        self.assertEqual(manifest["train_data"]["examples"], len(rows) - 4)
        self.assertEqual(manifest["val_data"]["val_train"]["records"], len(rows))
        history = manifest["training"]["eval_history"]
        self.assertTrue(all(row["val_train_loss"] > 0 for row in history))
        self.assertTrue(all(row["metric"] == row["cer"] for row in history))
        self.assertTrue(manifest["padding_check"]["checked"])
        self.assertLessEqual(manifest["padding_check"]["relative_difference"],
                             manifest["padding_check"]["tolerance"])
        with self.assertRaises(ValueError):
            self.run_train("bad", "--budget_examples", "4", "--val", str(curve))

    def test_dia_training_selects_on_stripped_val(self):
        dia_val = self.tmp / "val_dia.jsonl"
        dia_val.write_text(self.val.read_text(encoding="utf-8"), encoding="utf-8")
        seen: list[list[str]] = []
        original = train_seq2seq.predict

        def spy(model, tokenizer, family, examples, **kwargs):
            seen.append([tc.format_seq2seq(ex).source for ex in examples])
            return original(model, tokenizer, family, examples, **kwargs)

        with mock.patch.object(train_seq2seq, "predict", spy):
            out = self.run_train("dia", "--budget_examples", "4", "--mode", "dia", "--langs", "vi",
                                 "--val", str(dia_val))
        manifest = json.loads((out / tc.TRAINING_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(manifest["val_data"]["mode"], "dia")
        self.assertEqual(manifest["train_data"]["composition"], {"dia_vi": 7})
        self.assertEqual(manifest["val_data"]["records"], 3)
        self.assertTrue(seen and all(text.startswith("dia vi: Tong tai san") for text in seen[0]))

    def test_bf16_autocast_with_checkpointing_changes_weights(self):
        from safetensors.torch import load_file

        out = self.run_train("bf16", "--budget_examples", "12", "--eval_every", "3",
                             "--precision", "bf16", "--gradient_checkpointing")
        manifest = json.loads((out / "training_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["recipe"]["precision"], "bf16")
        self.assertEqual(manifest["recipe"]["checkpoint_dtype"], "bfloat16")
        self.assertTrue(manifest["recipe"]["gradient_checkpointing"])
        trained = load_file(str(out / "model.safetensors"))
        initial = load_file(str(self.base / "model.safetensors"))
        name = "encoder.block.0.layer.0.SelfAttention.q.weight"
        self.assertEqual(trained[name].dtype, torch.bfloat16)
        change = (trained[name].float() - initial[name]).norm() / initial[name].norm()
        self.assertGreater(float(change), 0.0)

    def test_resume_matches_uninterrupted_run(self):
        common = ("--budget_examples", "16", "--eval_every", "2", "--state_every", "2",
                  "--keep_scratch")
        self.run_train("full", *common)
        self.assertIsNone(self.run_train("cut", *common, "--stop_after_steps", "3"))
        self.assertFalse((self.tmp / "cut").exists())
        self.run_train("cut", *common, "--resume")
        reference, resumed = self.final_state("full"), self.final_state("cut")
        self.assertEqual(set(reference), set(resumed))
        for name in reference:
            self.assertTrue(torch.equal(reference[name], resumed[name]), name)
        load = lambda name: json.loads(  # noqa: E731
            (self.tmp / name / "training_manifest.json").read_text(encoding="utf-8"))
        full, cut = load("full"), load("cut")
        self.assertEqual(cut["training"]["resumed_from_step"], 2)
        self.assertEqual(
            [(r["step"], r["cer"]) for r in full["training"]["eval_history"]],
            [(r["step"], r["cer"]) for r in cut["training"]["eval_history"]],
        )
        self.assertEqual(full["selection"]["best_step"], cut["selection"]["best_step"])
        self.assertEqual(
            (self.tmp / "full" / "model.safetensors").read_bytes(),
            (self.tmp / "cut" / "model.safetensors").read_bytes(),
        )

    def test_resume_rejects_state_of_another_run(self):
        common = ("--budget_examples", "12", "--eval_every", "2", "--state_every", "2")
        self.assertIsNone(self.run_train("other", *common, "--stop_after_steps", "2"))
        with self.assertRaises(ValueError):
            self.run_train("other", *common, "--resume", "--lr", "2e-3")

    def test_dsc_arm_checkpoint_loads_in_runner(self):
        out = self.run_train("a2", "--arm", "A2", "--budget_examples", "12", "--eval_every", "3",
                             "--state_every", "3", "--keep_scratch")
        manifest = json.loads((out / "training_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["recipe"]["optimizer"], "adafactor")
        self.assertEqual(manifest["recipe"]["weight_decay"], 0.0)
        self.assertEqual(manifest["recipe"]["lr_grid"], [3e-4, 1e-3, 3e-3])
        self.assertTrue(manifest["recipe"]["lr_in_plan_grid"])
        self.assertEqual(manifest["dsc"]["arm"], "A2")
        self.assertGreater(manifest["parameters"]["dsc_added"], 0)
        self.assertIn("weight_growth", manifest["training"]["eval_history"][0]["dsc"])
        self.assertTrue((out / tc.DSC_WEIGHTS).is_file())

        from run_seq2seq_vi import load_model_and_tokenizer
        from transformers import T5ForConditionalGeneration

        from run_seq2seq_en import load_seq2seq_model_and_tokenizer

        with mock.patch("torch.cuda.is_available", return_value=False):
            model, _, _, _ = load_model_and_tokenizer(str(out), "fp32", family="byt5")
            model_en, _, _, _ = load_seq2seq_model_and_tokenizer(str(out), "fp32", family="byt5")
        trained = self.final_state("a2")
        for loaded in (model, model_en):
            state = loaded.state_dict()
            self.assertLessEqual(set(trained), set(state))
            for name, value in trained.items():
                self.assertTrue(torch.equal(state[name], value), name)

        plain = T5ForConditionalGeneration.from_pretrained(out)
        self.assertIsNone(__import__("dsc").attachment(plain))
        source = torch.tensor([[5, 6, 7, 1, 0]])
        mask = torch.tensor([[1, 1, 1, 1, 0]])
        decoder = torch.tensor([[0, 5, 6]])
        tc.attach_saved_dsc(plain, out)
        plain.eval()
        with torch.no_grad():
            a = model(input_ids=source, attention_mask=mask, decoder_input_ids=decoder).logits
            b = plain(input_ids=source, attention_mask=mask, decoder_input_ids=decoder).logits
        self.assertTrue(torch.equal(a, b))

    def test_encode_drops_too_long_and_keeps_raw_numbers(self):
        from transformers import ByT5Tokenizer

        tokenizer = ByT5Tokenizer()
        rows = [
            tc.Example("a", "vi", tc.OCR, "Năm 2O24", "Năm 2024"),
            tc.Example("b", "vi", tc.OCR, "x" * 400, "x"),
            tc.Example("c", "vi", tc.OCR, "x", "y" * 400),
            tc.Example("d", "en", tc.GEC, "Paid 1,250 in 2024", "Paid 1,250 in 2024."),
        ]
        kept, sources, targets, dropped = train_seq2seq.encode_examples(
            rows, tokenizer, "byt5", context=False, prefix=True, max_source=320, max_target=320,
        )
        self.assertEqual([ex.id for ex in kept], ["a", "d"])
        self.assertEqual(dropped, {"source_too_long": 1, "target_too_long": 1})
        decoded = [tokenizer.decode(ids, skip_special_tokens=True) for ids in sources]
        self.assertEqual(decoded[0], "ocr vi: Năm 2O24")
        self.assertEqual(tokenizer.decode(targets[0], skip_special_tokens=True), "Năm 2024")
        self.assertEqual(decoded[1], "gec en: Paid <N0> in <N1>")
        self.assertLessEqual(max(len(s) for s in sources), 320)

    def test_predict_restores_placeholders(self):
        from transformers import ByT5Tokenizer

        class Echo(torch.nn.Module):
            def generate(self, input_ids, attention_mask, **kwargs):
                return torch.cat([torch.zeros_like(input_ids[:, :1]), input_ids[:, 8:]], dim=1)

        rows = [tc.Example("a", "en", tc.GEC, "Paid 1,250 in 2024", "x"),
                tc.Example("b", "vi", tc.OCR, "Năm 2O24", "x")]
        out = train_seq2seq.predict(Echo(), ByT5Tokenizer(), "byt5", rows, context=False,
                                    prefix=True, max_source=320, batch_size=4, device="cpu")
        self.assertEqual(out, ["Paid 1,250 in 2024", "Năm 2O24"])

    def test_loss_sum_matches_model_loss_without_computing_it_twice(self):
        from transformers import AutoModelForSeq2SeqLM, MBartConfig, MBartForConditionalGeneration

        mbart = MBartForConditionalGeneration(MBartConfig(
            vocab_size=60, d_model=16, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16,
            decoder_ffn_dim=16, pad_token_id=1, eos_token_id=2, decoder_start_token_id=2,
        ))
        collate = train_seq2seq.make_collate([[5, 6, 2], [7, 2]], [[9, 10, 11, 2], [12, 2]], 1)
        for model in (AutoModelForSeq2SeqLM.from_pretrained(self.base), mbart):
            model.eval()
            batch = collate([0, 1])
            expected = model(**batch).loss * train_seq2seq.count_targets(batch)
            with mock.patch.object(type(model), "forward", autospec=True,
                                   side_effect=type(model).forward) as forward:
                total = train_seq2seq.make_loss("cpu")(model, collate([0, 1]))
            self.assertNotIn("labels", forward.call_args.kwargs)
            self.assertTrue(torch.allclose(total, expected, atol=1e-5))

    def test_lr_grid_keys(self):
        self.assertEqual(train_seq2seq.lr_grid_key("byt5", "google/byt5-base", "none"), "byt5-base")
        self.assertEqual(train_seq2seq.lr_grid_key("byt5", "google/byt5-large", "none"),
                         "byt5-large")
        self.assertEqual(train_seq2seq.lr_grid_key("byt5", "google/byt5-small", "A1"),
                         "byt5-small-dsc")
        self.assertEqual(train_seq2seq.lr_grid_key("bart", "nrl-ai/vn-spell", "none"), "vn-spell")
        self.assertEqual(train_seq2seq.lr_grid_key("byt5", "google/byt5-base", "A2"), "byt5-base")
        self.assertFalse(train_seq2seq.uses_arm_recipe("google/byt5-base", "A2"))
        self.assertFalse(train_seq2seq.uses_arm_recipe(
            "/hf/models--google--byt5-large/snapshots/abc", "A2"))
        self.assertTrue(train_seq2seq.uses_arm_recipe("google/byt5-small", "A0"))
        self.assertFalse(train_seq2seq.uses_arm_recipe("google/byt5-small", "none"))
        self.assertEqual(train_seq2seq.length_limits("byt5", True, None, None), (640, 320))
        self.assertEqual(train_seq2seq.length_limits("byt5", False, None, None), (320, 320))


if __name__ == "__main__":
    unittest.main()
