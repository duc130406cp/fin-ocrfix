"""Kiểm tra mô hình Qwen3.5 đã lưu cho logits và đầu ra giống mô hình trong bộ nhớ, cùng prompt ngữ cảnh."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import run_llm  # noqa: E402
import test_train_llm as tiny  # noqa: E402

if tiny.HAS_DEPS:
    import torch

    import provenance
    import train_common as tc
    import train_llm

SOURCES = ["Tài sản 1O", "Total assets 2,5OO of the Group"]
CONTEXT_ROWS = [
    {"id": "vi_a_light", "lang": "vi", "noise": "light", "source": "Doanh thu 1.25O tỷ",
     "target": "Doanh thu 1.250 tỷ"},
    {"id": "vi_b_heavy", "lang": "vi", "noise": "heavy", "source": "  Lợi nhuan gộp ",
     "target": "Lợi nhuận gộp"},
    {"id": "vi_c_light", "lang": "vi", "noise": "light", "source": "Tổng cộng",
     "target": "Tổng cộng"},
]
CONTEXT_SIDECAR = [
    {"id": "vi_a_light", "prev": {"source": "Báo cáo kết quả " * 12, "bbox": [0, 0, 1, 1]},
     "next": {"source": "Giá vốn hàng bán và cung cấp dịch vụ " * 6, "seed": 3}},
    {"id": "vi_b_heavy", "prev": None, "next": {"source": "Chi phí tài chính"}},
    {"id": "vi_c_light", "prev": {"source": "Thuế"}, "next": None},
]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8", newline="\n")
    return path


@unittest.skipUnless(tiny.HAS_QWEN35 and tiny.HAS_PEFT, "cần torch, transformers có Qwen3.5, peft")
class TrainedSystemTest(unittest.TestCase):
    ARMS = ("B1", "B2", "B3")

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.base = cls.tmp / "base"
        tiny.tiny_model().save_pretrained(cls.base)
        tiny.tiny_tokenizer().save_pretrained(cls.base)
        cls.train = tiny.write_rows(cls.tmp / "train.jsonl", 12)
        cls.val = tiny.write_rows(cls.tmp / "vi_val.jsonl", 4, offset=50)
        cls.runs = {arm: cls.train_arm(arm) for arm in cls.ARMS}

    @classmethod
    def tearDownClass(cls):
        torch.use_deterministic_algorithms(False)
        cls._tmp.cleanup()

    @classmethod
    def train_arm(cls, arm: str) -> tuple[Path, object]:
        """(thư mục checkpoint, mô hình PEFT trong bộ nhớ ở bước cuối = bước tốt nhất)."""
        captured = {}
        real_loop = tc.train_loop

        def spy(**kwargs):
            captured["model"] = kwargs["model"]
            return real_loop(**kwargs)

        argv = [
            "--model", str(cls.base), "--train", str(cls.train), "--val", str(cls.val),
            "--output_dir", str(cls.tmp / arm.lower()), "--seed", "3", "--lr", "1e-2",
            "--arm", arm, "--budget_examples", "8", "--batch_size", "2", "--grad_accum", "2",
            "--eval_every", "2", "--device", "cpu", "--eval_batch_size", "4",
        ]
        with mock.patch.object(tc, "train_loop", spy), contextlib.redirect_stdout(io.StringIO()):
            out = train_llm.main(argv)
        model = captured["model"].eval()
        train_llm.base_of(model).config.use_cache = True
        return out, model

    def load(self, arm: str, *, extras: bool = True):
        out = self.runs[arm][0]
        found = run_llm.trained_extras(out, provenance.read_training_manifest(out)) if extras else {}
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            model, tokenizer, _, _, _, info = run_llm.load_trained_system(
                str(self.base), out, found, dtype_arg="fp32", model_class="AutoModelForCausalLM",
                family="qwen",
            )
        return model, tokenizer, info

    def users(self, arm: str) -> list[str]:
        template = (self.runs[arm][0] / "prompt_ocr_vi.txt").read_text(encoding="utf-8")
        return [run_llm.fill_prompt(template, source) for source in SOURCES]

    def logits(self, model, tokenizer, users: list[str]):
        rendered = [run_llm.render_chat_prompt(tokenizer, user, False) for user in users]
        batch = tokenizer(rendered, return_tensors="pt", padding=True)
        with torch.no_grad():
            return model(**batch).logits

    def greedy(self, model, tokenizer, users: list[str]) -> list[tuple[str, str]]:
        return run_llm.generate_batch(model, tokenizer, users, False, 24)

    def assert_dsc_is_trained(self, model, tokenizer, users, logits):
        """U của DSC khởi đầu bằng 0: phép so khớp chỉ có nghĩa khi U đã lưu khác 0 và góp vào đầu ra."""
        import dsc

        convs = [m for m in model.modules() if isinstance(m, dsc.DynamicShortConv)]
        self.assertTrue(convs)
        self.assertGreater(max(float(conv.U.abs().max()) for conv in convs), 0.0)
        saved = {conv: conv.U.detach().clone() for conv in convs}
        try:
            with torch.no_grad():
                for conv in convs:
                    conv.U.zero_()
            gap = (self.logits(model, tokenizer, users) - logits).abs().max()
        finally:
            with torch.no_grad():
                for conv, value in saved.items():
                    conv.U.copy_(value)
        self.assertGreater(float(gap), 1e-3)

    def test_loaded_checkpoint_matches_the_trained_model(self):
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                trained = self.runs[arm][1]
                model, tokenizer, info = self.load(arm)
                self.assertNotIn("Peft", type(model).__name__)
                users = self.users(arm)
                expected = self.logits(trained, tokenizer, users)
                got = self.logits(model, tokenizer, users)
                self.assertTrue(torch.allclose(got, expected, atol=1e-5, rtol=0),
                                float((got - expected).abs().max()))
                self.assertEqual(self.greedy(model, tokenizer, users),
                                 self.greedy(trained, tokenizer, users))
                extras = info["trained_extras"]
                if arm == "B2":
                    self.assertEqual(set(extras), {"dsc"})
                    self.assertEqual(extras["dsc"]["arm"], "B2")
                    self.assertEqual(set(extras["dsc"]["sha256"]), {tc.DSC_CONFIG, tc.DSC_WEIGHTS})
                    self.assert_dsc_is_trained(model, tokenizer, users, got)
                else:
                    self.assertEqual(set(extras), {"conv"})
                    self.assertTrue(all("conv1d" in name for name in extras["conv"]["tensors"]))

    def test_adapter_alone_is_a_different_model(self):
        for arm in self.ARMS:
            with self.subTest(arm=arm):
                trained = self.runs[arm][1]
                model, tokenizer, info = self.load(arm, extras=False)
                self.assertNotIn("trained_extras", info)
                users = self.users(arm)
                gap = (self.logits(model, tokenizer, users)
                       - self.logits(trained, tokenizer, users)).abs().max()
                self.assertGreater(float(gap), 1e-3)

    def test_manifest_requires_the_saved_extras(self):
        b2 = self.tmp / "b2-incomplete"
        shutil.copytree(self.runs["B2"][0], b2)
        (b2 / tc.DSC_WEIGHTS).unlink()
        (b2 / tc.DSC_CONFIG).unlink()
        with self.assertRaisesRegex(FileNotFoundError, tc.DSC_CONFIG):
            run_llm.trained_extras(b2, provenance.read_training_manifest(b2))

        b1 = self.tmp / "b1-unrecorded"
        shutil.copytree(self.runs["B1"][0], b1)
        manifest = provenance.read_training_manifest(b1)
        manifest["runner"]["trained_extra"] = None
        with self.assertRaisesRegex(ValueError, tc.EXTRA_WEIGHTS):
            run_llm.trained_extras(b1, manifest)

    def test_main_runs_the_trained_b2_system_and_records_extras(self):
        out, trained = self.runs["B2"]
        work = self.tmp / "main"
        work.mkdir()
        val_vi = write_jsonl(work / "vi_val.jsonl", [
            row for row in run_llm.read_jsonl(self.val) if row["lang"] == "vi"
        ])
        pred_dir, log_dir = work / "pred", work / "logs"
        argv = [
            "--v2", "--model", str(self.base), "--adapter", str(out), "--run_name", "b2-s3",
            "--data", str(val_vi), "--prompt", str(out / "prompt_ocr_vi.txt"),
            "--batch_size", "1", "--dtype", "fp32", "--out_dir", str(pred_dir),
            "--log_dir", str(log_dir),
        ]
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_llm.main(argv)
        predictions = run_llm.read_jsonl(pred_dir / "by_lang" / "b2-s3-val_vi.jsonl")
        _, tokenizer, _ = self.load("B2", extras=False)
        examples = tc.load_examples([val_vi], role="val")
        expected = train_llm.predict(trained, tokenizer, examples, context=False, batch_size=1)
        self.assertEqual([row["prediction"] for row in predictions], expected)

        meta = json.loads((log_dir / "b2-s3-val_vi.meta.json").read_text(encoding="utf-8"))
        dsc_info = meta["trained_extras"]["dsc"]
        self.assertEqual(dsc_info["sha256"][tc.DSC_WEIGHTS],
                         provenance.stream_hash(out / tc.DSC_WEIGHTS))
        self.assertEqual(meta["run_config"]["trained_extras"], meta["trained_extras"])
        self.assertNotIn("context", meta["run_config"])

        with self.assertRaisesRegex(ValueError, "context"):
            run_llm.main([*argv, "--context"])
        with self.assertRaisesRegex(ValueError, "bf16 hoặc fp32"):
            run_llm.main([*argv, "--dtype", "fp16"])
        with self.assertRaisesRegex(ValueError, "bf16 hoặc fp32"):
            run_llm.main([arg for arg in argv if arg != "--v2"])


@unittest.skipUnless(tiny.HAS_DEPS, "cần torch, transformers, safetensors, jiwer")
class ContextPromptTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.tokenizer = tiny.tiny_tokenizer()
        self.data = write_jsonl(self.tmp / "vi_val.jsonl", CONTEXT_ROWS)
        self.sidecar = write_jsonl(self.tmp / "val_context.jsonl", CONTEXT_SIDECAR)
        self.prompt = self.tmp / "prompt_ocr_vi.txt"
        self.prompt.write_text(tc.llm_template(tc.OCR, "vi"), encoding="utf-8", newline="\n")

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, data: Path, *extra: str, v2: bool = True) -> tuple[list[str], list[dict],
                                                                         mock.Mock]:
        users: list[str] = []

        def fake_generate(model, tokenizer, prompts, is_multimodal, max_new_tokens,
                          diagnostics=None, **kwargs):
            users.extend(prompts)
            diagnostics.extend({"generated_tokens_including_eos": 1, "stop_reason": "eos"}
                               for _ in prompts)
            return [("x", "x") for _ in prompts]

        load = mock.Mock(return_value=(object(), self.tokenizer, "FakeLM", "torch.float32", False))
        out = Path(tempfile.mkdtemp(dir=self.tmp))
        argv = [*(["--v2"] if v2 else []), "--model", "Qwen/Qwen3.5-0.8B", "--run_name", "ctx-s1",
                "--data", str(data), "--prompt", str(self.prompt), "--batch_size", "2",
                "--out_dir", str(out / "pred"), "--log_dir", str(out / "logs"), *extra]
        with (
            mock.patch.object(run_llm, "load_model_and_tokenizer", load),
            mock.patch.object(run_llm, "generate_batch", side_effect=fake_generate),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_llm.main(argv)
        metas = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted((out / "logs").glob("*.meta.json"))]
        return users, metas, load

    def test_context_prompt_equals_the_training_prompt(self):
        users, metas, _ = self.run_main(self.data, "--context", "--context_file", str(self.sidecar))
        examples = tc.load_examples([self.data], context=tc.load_context(self.sidecar), role="val")
        kept, sequences, prompt_lengths, _, templates = train_llm.encode_examples(
            examples, self.tokenizer, context=True, max_tokens=4096
        )
        self.assertEqual(len(kept), len(users))
        self.assertEqual(templates["ocr_vi"], self.prompt.read_text(encoding="utf-8"))
        for user, example, sequence, length in zip(users, kept, sequences, prompt_lengths):
            template, formatted = tc.format_llm(example, context=True)
            prompt, _ = run_llm.chat_training_example(
                self.tokenizer, template, formatted.source, formatted.target
            )
            self.assertEqual(run_llm.render_chat_prompt(self.tokenizer, user, False), prompt)
            self.assertEqual(self.tokenizer(prompt)["input_ids"], sequence[:length])
        self.assertIn("\n\nChi phí tài chính", users[1])
        self.assertLessEqual(len(users[0].split("\n")[2].encode("utf-8")), tc.CONTEXT_BYTES)
        config = metas[0]["run_config"]
        self.assertTrue(config["context"])
        self.assertEqual(config["context_file"], "val_context.jsonl")
        self.assertEqual(config["context_file_sha256"], provenance.file_hash(self.sidecar))

    def test_rows_may_carry_their_own_context(self):
        sidecar = {row["id"]: row for row in CONTEXT_SIDECAR}
        (self.tmp / "inline").mkdir()
        inline = write_jsonl(self.tmp / "inline" / "vi_val.jsonl", [
            {**row, "prev": sidecar[row["id"]]["prev"], "next": sidecar[row["id"]]["next"]}
            for row in CONTEXT_ROWS
        ])
        from_rows, _, _ = self.run_main(inline, "--context")
        from_file, _, _ = self.run_main(self.data, "--context", "--context_file", str(self.sidecar))
        self.assertEqual(from_rows, from_file)

    def test_context_must_cover_every_row_of_the_same_set(self):
        with self.assertRaisesRegex(ValueError, "prev/next"):
            self.run_main(self.data, "--context")
        (self.tmp / "part").mkdir()
        partial = write_jsonl(self.tmp / "part" / "val_context.jsonl", CONTEXT_SIDECAR[:2])
        with self.assertRaisesRegex(ValueError, "thiếu ngữ cảnh"):
            self.run_main(self.data, "--context", "--context_file", str(partial))
        other = write_jsonl(self.tmp / "test_context.jsonl", CONTEXT_SIDECAR)
        with self.assertRaisesRegex(ValueError, "không thuộc tập"):
            self.run_main(self.data, "--context", "--context_file", str(other))
        with self.assertRaisesRegex(ValueError, "--context_file"):
            self.run_main(self.data, "--context_file", str(self.sidecar))

    def test_context_file_set_names(self):
        pairs = [("vi_val.jsonl", "val_context.jsonl"), ("val_en.jsonl", "val_context.jsonl"),
                 ("en_test.jsonl", "test_context.jsonl"),
                 ("vi_test_b.jsonl", "test_b_context.jsonl"),
                 ("testB_vi.jsonl", "testB_context.jsonl")]
        for data, sidecar in pairs:
            self.assertEqual(run_llm.set_name(Path(data)), run_llm.set_name(Path(sidecar)), data)
        self.assertNotEqual(run_llm.set_name(Path("vi_test.jsonl")),
                            run_llm.set_name(Path("test_b_context.jsonl")))

    def test_default_runs_are_unchanged(self):
        template = self.prompt.read_text(encoding="utf-8")
        expected = [run_llm.fill_prompt(template, row["source"]) for row in CONTEXT_ROWS]
        cases = {
            True: {"dtype_arg": "auto", "revision": None, "model_class": "AutoModelForCausalLM",
                   "family": "qwen"},
            False: {"dtype_arg": "auto", "revision": None, "model_class": "auto"},
        }
        for v2, load_kwargs in cases.items():
            with self.subTest(v2=v2):
                users, metas, load = self.run_main(self.data, v2=v2)
                self.assertEqual(sorted(users), sorted(expected))
                self.assertEqual(load.call_args.kwargs, load_kwargs)
                for meta in metas:
                    for key in ("context", "context_file", "trained_extras", "mbart_mapping"):
                        self.assertNotIn(key, meta["run_config"])
                    self.assertNotIn("trained_extras", meta)


if __name__ == "__main__":
    unittest.main()
