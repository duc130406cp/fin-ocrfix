"""Unit tests cho src/train_common.py: định dạng theo chế độ, placeholder số, ngữ cảnh, dữ liệu, lô
theo độ dài, lịch learning rate và đường ghi."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import train_common as tc
from v2paths import V1PathError

HAS_TORCH = importlib.util.find_spec("torch") is not None


def example(**fields) -> tc.Example:
    base = {"id": "x", "lang": "vi", "mode": tc.OCR, "source": "Doanh thu 1.250 tỷ", "target":
            "Doanh thu 1.250 tỷ"}
    base.update(fields)
    return tc.Example(**base)


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


class FormattingTest(unittest.TestCase):
    def test_prefix_of_every_mode(self):
        cases = {
            (tc.OCR, "vi"): "ocr vi: ", (tc.OCR, "en"): "ocr en: ",
            (tc.GEC, "vi"): "gec vi: ", (tc.GEC, "en"): "gec en: ", (tc.DIA, "vi"): "dia vi: ",
        }
        for (mode, lang), prefix in cases.items():
            with self.subTest(mode=mode, lang=lang):
                self.assertEqual(tc.mode_prefix(mode, lang), prefix)
                self.assertEqual(len(prefix.encode("utf-8")), 8)
                self.assertEqual(tc.runner_prefix(mode).replace("{lang}", lang), prefix)
                ex = example(mode=mode, lang=lang, source="  Lợi nhuận  ", target="Lợi nhuận")
                formatted = tc.format_seq2seq(ex)
                self.assertEqual(formatted.source, prefix + "Lợi nhuận")
                self.assertEqual(formatted.target, "Lợi nhuận")

    def test_matches_runner_format_input(self):
        from run_seq2seq_vi import format_input

        ex = example(source=" Tiền gửi 15OOO ")
        self.assertEqual(tc.format_seq2seq(ex).source, format_input(ex.source, "ocr vi: "))

    def test_ocr_mode_keeps_raw_numbers(self):
        ex = example(source="Năm 2O24 lãi 1,25O tỷ", target="Năm 2024 lãi 1,250 tỷ")
        formatted = tc.format_seq2seq(ex)
        self.assertNotIn("<N", formatted.source + formatted.target)
        self.assertEqual(formatted.placeholders, {})
        _, llm = tc.format_llm(ex)
        self.assertNotIn("<N", llm.source + llm.target)
        self.assertIn("2O24", llm.source)

    def test_grammar_mode_placeholders(self):
        ex = example(mode=tc.GEC, source="Lãi 1.250 tỷ và 1.250 tỷ, năm 2024 tăng 3,5%",
                     target="Lãi 1.250 tỷ, và 1.250 tỷ; năm 2024 tăng 3,5%")
        formatted = tc.format_seq2seq(ex)
        self.assertEqual(formatted.source, "gec vi: Lãi <N0> tỷ và <N0> tỷ, năm <N1> tăng <N2>%")
        self.assertEqual(formatted.target, "Lãi <N0> tỷ, và <N0> tỷ; năm <N1> tăng <N2>%")
        self.assertEqual(tc.restore_placeholders(formatted.target, formatted.placeholders), ex.target)

    def test_placeholder_mapping_ignores_target(self):
        a = tc.format_seq2seq(example(mode=tc.GEC, source="Thu 12 và 7", target="Thu 12, và 7"))
        b = tc.format_seq2seq(example(mode=tc.GEC, source="Thu 12 và 7", target=""))
        c = tc.format_seq2seq(example(mode=tc.GEC, source="Thu 12 và 7", target="99 khác 12"))
        self.assertEqual(a.placeholders, b.placeholders)
        self.assertEqual(a.placeholders, c.placeholders)
        self.assertEqual(a.source, b.source)
        self.assertEqual(c.target, "99 khác <N0>")

    def test_unknown_placeholder_is_kept(self):
        self.assertEqual(tc.restore_placeholders("<N0> và <N3>", {"7": "<N0>"}), "7 và <N3>")

    def test_context_format_and_byte_clipping(self):
        prev = "đ" * 100
        nxt = "x" * 200
        ex = example(source="dòng", target="dòng", prev=prev, next=nxt)
        formatted = tc.format_seq2seq(ex, context=True)
        line, above, below = formatted.source.split("\n")
        self.assertEqual(line, "ocr vi: dòng")
        self.assertLessEqual(len(above.encode("utf-8")), tc.CONTEXT_BYTES)
        self.assertEqual(above, "đ" * 60)
        self.assertEqual(below, "x" * 120)
        self.assertEqual(formatted.target, "dòng")
        empty = tc.format_seq2seq(example(source="a", target="a"), context=True)
        self.assertEqual(empty.source, "ocr vi: a\n\n")
        self.assertEqual(tc.format_seq2seq(ex).source, "ocr vi: dòng")

    def test_clip_bytes_never_splits_characters(self):
        text = "ấ" * 10
        for limit in range(0, 31):
            head = tc.clip_bytes(text, limit, from_end=False)
            tail = tc.clip_bytes(text, limit, from_end=True)
            self.assertLessEqual(len(head.encode("utf-8")), limit)
            self.assertTrue(set(head) <= {"ấ"} and set(tail) <= {"ấ"})

    def test_llm_template_per_mode(self):
        for mode, langs in tc.MODE_LANGS.items():
            for lang in langs:
                template, formatted = tc.format_llm(example(mode=mode, lang=lang))
                self.assertIn("{source}", template)
                self.assertIn(f"[{lang}]", template)
                self.assertTrue(template.endswith("\n{source}"))
                self.assertLessEqual(len(template.split()), 8)
                self.assertEqual(formatted.target, "Doanh thu <N0> tỷ" if mode == tc.GEC
                                 else "Doanh thu 1.250 tỷ")

    def test_mbart_round_trip(self):
        for text in ("Ghi chú… tiếp", "a  b", "…  …", "không đổi"):
            self.assertEqual(tc.mbart_restore(tc.mbart_protect(text)), text)
        self.assertNotIn("…", tc.mbart_protect("a…b"))
        self.assertNotIn("  ", tc.mbart_protect("a  b"))


class DataTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_examples_fields_and_modes(self):
        path = write_jsonl(self.tmp / "t.jsonl", [
            {"id": "a", "lang": "vi", "source": "A", "target": "A", "prev": {"source": "trên"},
             "next": None, "noise": "Heavy", "words": [1]},
            {"id": "b", "lang": "en", "source": "B", "target": "B.", "mode": "gec"},
            {"id": "c", "lang": "fr", "source": "C", "target": "C"},
        ])
        rows = tc.load_examples([path])
        self.assertEqual([r.id for r in rows], ["a", "b"])
        self.assertEqual((rows[0].mode, rows[0].prev, rows[0].next, rows[0].noise),
                         (tc.OCR, "trên", None, "heavy"))
        self.assertEqual(rows[1].mode, tc.GEC)
        gec = tc.load_examples([f"{path}@gec"])
        self.assertEqual([r.mode for r in gec], [tc.GEC, tc.GEC])
        self.assertEqual(len(tc.load_examples([path], langs=["en"])), 1)

    def test_dia_source_from_target(self):
        path = write_jsonl(self.tmp / "d.jsonl", [{"id": "a", "lang": "vi", "target": "Tài sản"}])
        rows = tc.load_examples([f"{path}@dia"])
        self.assertEqual(rows[0].source, "Tai san")
        self.assertEqual(tc.format_seq2seq(rows[0]).source, "dia vi: Tai san")

    def test_dia_source_ignores_ocr_source(self):
        path = write_jsonl(self.tmp / "val_vi.jsonl", [
            {"id": "a", "lang": "vi", "source": "Tài sỏn đài hạn", "target": "Tài sản dài hạn"},
        ])
        (row,) = tc.load_examples([f"{path}@dia"])
        self.assertEqual(row.source, "Tai san dai han")
        (ocr,) = tc.load_examples([path])
        self.assertEqual(ocr.source, "Tài sỏn đài hạn")

    def test_test_and_scan_files_are_refused(self):
        row = [{"id": "a", "lang": "vi", "source": "x", "target": "x", "prev": None}]
        for name in ("test_vi", "vi_test", "testB_en", "en_test_b", "scan_vi", "test_context"):
            path = write_jsonl(self.tmp / f"{name}.jsonl", row)
            with self.subTest(name=name), self.assertRaises(ValueError):
                tc.load_examples([path])
            with self.subTest(name=name, context=True), self.assertRaises(ValueError):
                tc.load_context(path)
        for name in ("val_vi", "val", "train_vi", "latest_train", "val_context"):
            path = write_jsonl(self.tmp / f"{name}.jsonl", row)
            with self.subTest(name=name):
                self.assertEqual(len(tc.load_examples([path])), 1)

    def test_val_train_rows_never_train_or_select(self):
        path = write_jsonl(self.tmp / "pairs.jsonl", [
            {"id": "a", "lang": "vi", "split": "train", "source": "x", "target": "x"},
            {"id": "b", "lang": "vi", "split": "val_train", "source": "y", "target": "y"},
            {"id": "c", "lang": "en", "source": "z", "target": "z"},
        ])
        skipped = Counter()
        rows = tc.load_examples([path], skipped=skipped)
        self.assertEqual([r.id for r in rows], ["a", "c"])
        self.assertEqual(skipped, Counter({"val_train": 1}))
        with self.assertRaises(ValueError):
            tc.load_examples([path], role="val")
        self.assertEqual([r.id for r in tc.load_examples([path], role="curve")], ["a", "b", "c"])
        with self.assertRaises(ValueError):
            tc.load_examples([path], role="test")

    def test_selection_files_exclude_dev_and_val_train(self):
        row = [{"id": "a", "lang": "vi", "source": "x", "target": "x"}]
        for name in ("vi_dev", "en_dev", "dev_context", "val_train", "valtrain_vi", "testB_vi"):
            path = write_jsonl(self.tmp / f"{name}.jsonl", row)
            with self.subTest(name=name), self.assertRaises(ValueError):
                tc.load_examples([path], role="val")
            with self.subTest(name=name, context=True), self.assertRaises(ValueError):
                tc.load_context(path)
        for name in ("val", "val_vi", "val_en", "device_val"):
            path = write_jsonl(self.tmp / f"{name}.jsonl", row)
            with self.subTest(name=name):
                self.assertEqual(len(tc.load_examples([path], role="val")), 1)
        self.assertEqual(len(tc.load_examples([self.tmp / "val_train.jsonl"], role="curve")), 1)

    def test_val_mode_follows_dia_training(self):
        self.assertEqual(tc.val_mode_for(tc.DIA), tc.DIA)
        self.assertEqual(tc.val_mode_for(tc.OCR), tc.OCR)
        self.assertEqual(tc.val_mode_for(tc.GEC), tc.OCR)
        self.assertEqual(tc.mode_langs(tc.DIA, ["vi", "en"]), ["vi"])
        self.assertEqual(tc.mode_langs(tc.OCR, ["en"]), ["en"])
        path = write_jsonl(self.tmp / "val.jsonl", [
            {"id": "a", "lang": "vi", "source": "Tài sỏn", "target": "Tài sản"},
            {"id": "b", "lang": "en", "source": "Assets", "target": "Assets"},
        ])
        rows = tc.load_examples([path], default_mode=tc.val_mode_for(tc.DIA),
                                langs=tc.mode_langs(tc.DIA, tc.LANGS), role="val")
        self.assertEqual([(r.id, r.mode, r.source) for r in rows], [("a", tc.DIA, "Tai san")])

    def test_fraction_subset_is_fixed_by_id(self):
        rows = [tc.Example(f"r{i}", "vi", "ocr", "a", "b") for i in range(2000)]
        subset = tc.fraction_subset(rows, 0.1)
        self.assertEqual([ex.id for ex in tc.fraction_subset(rows[::-1], 0.1)][::-1],
                         [ex.id for ex in subset])
        self.assertTrue(150 < len(subset) < 250, len(subset))
        self.assertEqual(len(tc.fraction_subset(rows, 1.0)), 2000)
        with self.assertRaises(ValueError):
            tc.fraction_subset(rows, 0)

    def test_mode_quota_fixes_the_share_and_cycles_short_groups(self):
        ocr = [tc.Example(f"o{i}", "vi", tc.OCR, "a", "b") for i in range(20)]
        gec = [tc.Example(f"g{i}", "en", tc.GEC, "a", "b") for i in range(4)]
        chosen = tc.mode_quota(ocr + gec, {tc.GEC: 0.3}, 10)
        self.assertEqual(tc.composition(chosen), {"gec_en": 3, "ocr_vi": 7})
        self.assertEqual([ex.id for ex in tc.mode_quota(gec[::-1] + ocr[::-1], {tc.GEC: 0.3}, 10)],
                         [ex.id for ex in chosen])
        many = tc.mode_quota(ocr + gec, {tc.GEC: 0.5}, 20)
        self.assertEqual(sum(ex.mode == tc.GEC for ex in many), 10)
        self.assertEqual(len({ex.id for ex in many if ex.mode == tc.GEC}), 4)
        for bad in ({tc.GEC: 0.0}, {tc.GEC: 1.0}, {}):
            with self.assertRaises(ValueError):
                tc.mode_quota(ocr + gec, bad, 10)
        with self.assertRaises(ValueError):
            tc.mode_quota(ocr, {tc.GEC: 0.3}, 10)

    def test_duplicate_ids_and_bad_mode(self):
        one = write_jsonl(self.tmp / "1.jsonl", [{"id": "a", "lang": "vi", "source": "x",
                                                 "target": "x"}])
        two = write_jsonl(self.tmp / "2.jsonl", [{"id": "a", "lang": "vi", "source": "y",
                                                 "target": "y"}])
        with self.assertRaises(ValueError):
            tc.load_examples([one, two])
        with self.assertRaises(ValueError):
            tc.load_examples([f"{one}@xyz"])
        en = write_jsonl(self.tmp / "3.jsonl", [{"id": "b", "lang": "en", "target": "y"}])
        with self.assertRaises(ValueError):
            tc.load_examples([f"{en}@dia"])

    def test_context_sidecar_overrides_record(self):
        path = write_jsonl(self.tmp / "v.jsonl", [{"id": "a", "lang": "vi", "source": "x",
                                                  "target": "x"}])
        side = write_jsonl(self.tmp / "c.jsonl", [{"id": "a", "prev": {"source": "p"},
                                                  "next": {"source": "n"}}])
        rows = tc.load_examples([path], context=tc.load_context(side))
        self.assertEqual((rows[0].prev, rows[0].next), ("p", "n"))

    def test_fingerprint_and_composition(self):
        rows = [example(id="a"), example(id="b", lang="en", mode=tc.GEC)]
        self.assertEqual(tc.examples_fingerprint(rows), tc.examples_fingerprint(list(rows)))
        self.assertNotEqual(tc.examples_fingerprint(rows), tc.examples_fingerprint(rows[::-1]))
        self.assertEqual(tc.composition(rows), {"gec_en": 1, "ocr_vi": 1})


class BatchingTest(unittest.TestCase):
    def test_length_grouped_batches_cover_all(self):
        lengths = [random.Random(i).randint(1, 50) for i in range(103)]
        batches = tc.length_grouped_batches(lengths, 8, random.Random(1), megabatch=4)
        flat = sorted(i for batch in batches for i in batch)
        self.assertEqual(flat, list(range(103)))
        self.assertEqual(max(lengths[i] for i in batches[0]), max(lengths))
        for batch in batches:
            self.assertLessEqual(len(batch), 8)

    def test_stream_is_deterministic_and_resumable(self):
        lengths = list(range(1, 30))
        a = tc.BatchStream(lengths, 4, seed=3)
        seq = [a.next() for _ in range(20)]
        b = tc.BatchStream(lengths, 4, seed=3)
        for _ in range(7):
            b.next()
        state = b.state_dict()
        c = tc.BatchStream(lengths, 4, seed=3)
        c.load_state_dict(state)
        self.assertEqual([c.next() for _ in range(13)], seq[7:])
        self.assertNotEqual([tc.BatchStream(lengths, 4, seed=4).next() for _ in range(3)], seq[:3])
        self.assertGreater(a.epoch, 0)
        self.assertEqual(a.examples_seen, sum(len(x) for x in seq))

    def test_total_steps(self):
        self.assertEqual(tc.total_steps(100_000, 64, budget_examples=160_000), (2500, 160_000))
        self.assertEqual(tc.total_steps(1000, 64, epochs=3), (47, 3000))
        self.assertEqual(tc.total_steps(200_000, 64, epochs=3, max_examples=350_000)[1], 350_000)
        with self.assertRaises(ValueError):
            tc.total_steps(10, 2, budget_examples=10, epochs=1)

    def test_lr_schedule(self):
        steps = 2500
        values = [tc.lr_multiplier(s, steps) for s in range(steps)]
        warmup = round(0.05 * steps)
        self.assertAlmostEqual(values[warmup - 1], 1.0)
        self.assertAlmostEqual(values[0], 1 / warmup)
        self.assertAlmostEqual(values[-1], tc.FINAL_LR_FRACTION)
        self.assertTrue(all(a >= b for a, b in zip(values[warmup:], values[warmup + 1:])))
        self.assertGreaterEqual(min(values), 1 / warmup)


class PathTest(unittest.TestCase):
    def test_output_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(tc.check_output_dir(Path(tmp) / "ckpt"), (Path(tmp) / "ckpt").resolve())
        tc.check_output_dir(ROOT / "results" / "v2" / "ckpt" / "x")
        with self.assertRaises(ValueError):
            tc.check_output_dir(ROOT / "src" / "ckpt")
        with self.assertRaises(V1PathError):
            tc.check_output_dir(ROOT / "data" / "ckpt")
        with self.assertRaises(V1PathError):
            tc.check_output_dir(ROOT / "results" / "predictions" / "x")

    def test_no_dsc_config_means_no_attachment(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(tc.attach_saved_dsc(object(), tmp))
        self.assertIsNone(tc.attach_saved_dsc(object(), "google/byt5-small"))
        self.assertIsNone(tc.attach_saved_dsc(object(), None))


class SummaryTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("jiwer"), "cần jiwer")
    def test_cer_summary(self):
        rows = [example(id="a", target="abcd", source="abcd", noise="light"),
                example(id="b", lang="en", target="abcd", source="abxd", noise="heavy")]
        summary = tc.cer_summary(rows, ["abcd", "abcf"])
        self.assertAlmostEqual(summary["cer"], 100 * 1 / 8)
        self.assertEqual(summary["metric"], summary["cer"])
        self.assertEqual(summary["cer_cells"], {"en_heavy": 25.0, "vi_light": 0.0})
        self.assertEqual(summary["unchanged"], 1)


@unittest.skipUnless(HAS_TORCH, "cần torch")
class OptimizerTest(unittest.TestCase):
    def test_adamw_groups_and_adafactor(self):
        import torch

        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
        exempt = torch.nn.Parameter(torch.zeros(3, 4))
        named = [*model.named_parameters(), ("conv.S", exempt)]
        optimizer = tc.make_optimizer(named, "adamw", 1e-3, 0.01, [exempt])
        decay = {id(p) for g in optimizer.param_groups if g["weight_decay"] for p in g["params"]}
        self.assertEqual(decay, {id(model[0].weight)})
        if importlib.util.find_spec("transformers"):
            adafactor = tc.make_optimizer(model.named_parameters(), "adafactor", 1e-3, 0.0)
            group = adafactor.param_groups[0]
            self.assertFalse(group["scale_parameter"] or group["relative_step"]
                             or group["warmup_init"])
        scheduler = tc.make_scheduler(optimizer, 20)
        self.assertAlmostEqual(scheduler.get_last_lr()[0], 1e-3 * tc.lr_multiplier(0, 20))

    def test_adafactor_state_stays_fp32_under_bf16_autocast(self):
        import torch

        if not importlib.util.find_spec("transformers"):
            self.skipTest("cần transformers")
        model = torch.nn.Linear(8, 8)
        optimizer = tc.make_optimizer(model.named_parameters(), "adafactor", 1e-3, 0.0)
        self.assertEqual(tc.optimizer_state_dtypes(optimizer), [])
        with tc.autocast_context("bf16", torch.device("cpu")):
            loss = model(torch.randn(4, 8)).float().pow(2).sum()
        loss.backward()
        optimizer.step()
        self.assertEqual(model.weight.dtype, torch.float32)
        self.assertEqual(tc.optimizer_state_dtypes(optimizer), ["float32"])

    def test_precision_never_fp16(self):
        import torch

        self.assertEqual(tc.resolve_device_precision("auto", torch.device("cpu")), "fp32")
        with self.assertRaises(ValueError):
            tc.resolve_precision("fp16")


@unittest.skipUnless(HAS_TORCH and importlib.util.find_spec("numpy"), "cần torch, numpy")
class TrainLoopTest(unittest.TestCase):
    """Vòng lặp chung trên một lớp tuyến tính, đánh giá giả trả về CER định trước."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_loop(self, metrics: list[float], *, resume: bool = False, precision: str = "fp32",
                 patience: int = 0, seen: list | None = None):
        import torch

        tc.set_seed(0, deterministic=False)
        model = torch.nn.Linear(3, 2)
        optimizer = tc.make_optimizer(model.named_parameters(), "adamw", 1e-2, 0.0)
        scheduler = tc.make_scheduler(optimizer, 6)
        data = torch.randn(8, 3)
        calls = iter(metrics)

        def evaluate(_model):
            if seen is not None:
                seen.append(torch.is_autocast_enabled("cpu"))
            return {"metric": next(calls)}

        def loss_fn(current, batch):
            return current(batch["x"]).pow(2).sum()

        return tc.train_loop(
            model=model, optimizer=optimizer, scheduler=scheduler,
            stream=tc.BatchStream([1] * 8, 2, 0),
            collate=lambda idx: {"x": data[idx]}, loss_fn=loss_fn,
            count_targets=lambda batch: int(batch["x"].shape[0]), evaluate=evaluate,
            save_weights=lambda current, d: torch.save(current.state_dict(), d / "w.pt"),
            config=tc.LoopConfig(steps=6, eval_every=1, state_every=1, log_every=1,
                                 early_stopping_patience=patience, run_key="k"),
            work=tc.WorkDirs(self.tmp / "work"), precision=precision, device="cpu",
            resume=resume, printer=lambda _line: None,
        )

    def test_resume_after_early_stop_does_not_train_further(self):
        first = self.run_loop([1.0, 2.0, 3.0], patience=2)
        self.assertTrue(first.stopped_early)
        self.assertEqual((first.step, first.best_step), (3, 1))
        again = self.run_loop([], resume=True, patience=2)
        self.assertTrue(again.stopped_early)
        self.assertEqual((again.step, again.best_step, again.resumed_from), (3, 1, 3))
        self.assertTrue((self.tmp / "work" / "best" / "w.pt").is_file())

    def test_padding_check_detects_padding_leak(self):
        import torch

        data = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 1.0, 2.0, 5.0])]
        model = torch.nn.Identity()

        def collate(indices):
            width = max(len(data[i]) for i in indices)
            x = torch.zeros(len(indices), width)
            mask = torch.zeros(len(indices), width)
            for row, index in enumerate(indices):
                x[row, : len(data[index])] = data[index]
                mask[row, : len(data[index])] = 1
            return {"x": x, "mask": mask}

        def masked(_model, batch):
            return (batch["x"] * batch["mask"]).pow(2).sum()

        def leaky(_model, batch):
            return (batch["x"] + 1).pow(2).sum()

        result = tc.check_padding(model, collate, masked, [2, 4], "fp32", "cpu")
        self.assertTrue(result["checked"])
        self.assertEqual(result["rows"], [0, 1])
        self.assertLessEqual(result["relative_difference"], result["tolerance"])
        self.assertTrue(model.training)
        with self.assertRaises(RuntimeError):
            tc.check_padding(model, collate, leaky, [2, 4], "fp32", "cpu")
        self.assertFalse(tc.check_padding(model, collate, leaky, [3, 3], "fp32", "cpu")["checked"])

    def test_padding_check_runs_fp32_when_master_weights_are_fp32(self):
        import torch

        data = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 1.0, 2.0, 5.0])]

        def collate(indices):
            width = max(len(data[i]) for i in indices)
            x = torch.zeros(len(indices), width)
            for row, index in enumerate(indices):
                x[row, : len(data[index])] = data[index]
            return {"x": x}

        seen = []

        def loss(model, batch):
            seen.append(torch.is_autocast_enabled("cpu"))
            return model(batch["x"].unsqueeze(-1)).float().pow(2).sum()

        fp32 = torch.nn.Linear(1, 1, bias=False)
        result = tc.check_padding(fp32, collate, loss, [2, 4], "bf16", "cpu")
        self.assertEqual((result["precision"], result["tolerance"]), ("fp32", 1e-3))
        self.assertFalse(any(seen))
        seen.clear()
        base = torch.nn.Linear(1, 1, bias=False).to(torch.bfloat16)
        result = tc.check_padding(base, collate, loss, [2, 4], "bf16", "cpu")
        self.assertEqual((result["precision"], result["tolerance"]), ("bf16", 2e-2))
        self.assertTrue(all(seen))

    def test_val_train_loss_is_token_mean(self):
        import torch

        data = {0: (2.0, 2), 1: (6.0, 3), 2: (1.0, 1)}

        def collate(indices):
            return {"loss": torch.tensor(sum(data[i][0] for i in indices)),
                    "tokens": sum(data[i][1] for i in indices)}

        batches = tc.loss_batches([5, 1, 9], 2)
        self.assertEqual(batches, [[2, 0], [1]])
        result = tc.mean_loss(None, collate, lambda _m, b: b["loss"], lambda b: b["tokens"],
                              batches)
        self.assertEqual(result, {"val_train_loss": 9.0 / 6, "val_train_tokens": 6})

    def test_evaluation_runs_under_training_autocast(self):
        seen: list[bool] = []
        self.run_loop([1.0] * 6, precision="bf16", seen=seen)
        self.assertEqual(seen, [True] * 6)
        seen.clear()
        self.run_loop([1.0] * 6, precision="fp32", seen=seen)
        self.assertEqual(seen, [False] * 6)


if __name__ == "__main__":
    unittest.main()
