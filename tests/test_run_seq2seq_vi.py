"""Unit tests (CPU) cho src/run_seq2seq_vi.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
