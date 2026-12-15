"""Kiểm thử cho phân tích ablation guard-v2 trên tập val."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate_v2 as ev2  # noqa: E402
import guard_ablation_val as gav  # noqa: E402
from guardrails import GuardConfig  # noqa: E402


class TestGuardAblationVal(unittest.TestCase):
    def test_build_guard_ablations_toggles_single_component(self) -> None:
        base = GuardConfig(
            line_gate=True,
            revert_final_punct=True,
            revert_first_case=True,
            revert_quote_style=True,
            number_rule=True,
            edit_gate=True,
            theta_sim=0.85,
            k_abs=2,
        )
        variants = dict(gav.build_guard_ablations(base))
        self.assertEqual(len(variants), 8)
        self.assertIsNone(variants["raw"])
        self.assertEqual(variants["full_guard"], base)

        checks = {
            "no_line_gate": "line_gate",
            "no_edit_gate": "edit_gate",
            "no_number_rule": "number_rule",
            "no_final_punct": "revert_final_punct",
            "no_first_case": "revert_first_case",
            "no_quote_style": "revert_quote_style",
        }
        for var_name, field in checks.items():
            cfg = variants[var_name]
            self.assertIsNotNone(cfg)
            self.assertFalse(getattr(cfg, field))
            for other_field in checks.values():
                if other_field != field:
                    self.assertTrue(getattr(cfg, other_field))
            self.assertEqual(cfg.theta_sim, 0.85)
            self.assertEqual(cfg.k_abs, 2)

    def test_end_to_end_synthetic_ablation_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            val_dir = tmp_path / "val_preds"
            guard_dir = tmp_path / "guards"
            post_dir = tmp_path / "postprocess"
            out_dir = tmp_path / "analysis"
            for d in (data_dir, val_dir, guard_dir, post_dir, out_dir):
                d.mkdir(parents=True, exist_ok=True)

            terms_csv = tmp_path / "terms.csv"
            terms_csv.write_text(
                "term,lang,group\nnet revenue,en,indicator\n",
                encoding="utf-8",
            )
            (data_dir / "val_en.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "id": "en_h1",
                                "lang": "en",
                                "noise": "heavy",
                                "doc_id": "TEST_2024_EN",
                                "source": "Net rvenue was 100 million",
                                "target": "Net revenue was 100 million",
                            }
                        ),
                        json.dumps(
                            {
                                "id": "en_l1",
                                "lang": "en",
                                "noise": "light",
                                "doc_id": "TEST_2024_EN",
                                "source": "and total equity",
                                "target": "and total equity",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (guard_dir / "s2s-b.json").write_text(
                json.dumps({"en": {"line_gate": True, "number_rule": True, "revert_first_case": True}}),
                encoding="utf-8",
            )
            (post_dir / "s2s-b.json").write_text(
                json.dumps({"en": {"trim": True, "trim_k": 0}}),
                encoding="utf-8",
            )
            for seed in ("s1", "s2"):
                (val_dir / f"s2s-b-{seed}-val_en_heavy.jsonl").write_text(
                    json.dumps(
                        {
                            "id": "en_h1",
                            "source": "Net rvenue was 100 million",
                            "prediction": "Net revenue was 200 million",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (val_dir / f"s2s-b-{seed}-val_en_light.jsonl").write_text(
                    json.dumps(
                        {
                            "id": "en_l1",
                            "source": "and total equity",
                            "prediction": "And total equity",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

            seed_rows, summary_rows = gav.run_ablation(
                systems=("s2s-b",),
                seeds=("s1", "s2"),
                langs=("en",),
                noises=("light", "heavy"),
                val_dir=val_dir,
                guard_dir=guard_dir,
                postprocess_dir=post_dir,
                data_dir=data_dir,
                terms_path=terms_csv,
                out_dir=out_dir,
            )
            # 1 system * 2 seeds * 1 lang * 2 noise * 8 variants = 32
            self.assertEqual(len(seed_rows), 32)
            # 1 system * 1 lang * 2 noise * 8 variants = 16
            self.assertEqual(len(summary_rows), 16)

            for fname in (
                "guard_ablation_val.csv",
                "guard_ablation_val_seeds.csv",
                "guard_ablation_val.md",
                "guard_ablation_val.png",
                "guard_ablation_val.pdf",
            ):
                p = out_dir / fname
                self.assertTrue(p.exists(), f"Thiếu file {fname}")
                self.assertGreater(p.stat().st_size, 0)

            by_key = {(r["noise"], r["variant"]): r for r in summary_rows}
            self.assertEqual(by_key[("heavy", "full_guard")]["num_value_change_introduced_sum"], 0)
            self.assertGreater(by_key[("heavy", "no_number_rule")]["num_value_change_introduced_sum"], 0)
            self.assertEqual(by_key[("light", "full_guard")]["clean_corrupted_rate_pct"], 0.0)
            self.assertEqual(by_key[("light", "no_first_case")]["clean_corrupted_rate_pct"], 100.0)

    def test_matches_stored_val_raw_and_full_guard(self) -> None:
        """Đối chiếu khớp 100% với số đo raw và guard đã lưu trên val thật (không chạm test)."""
        stored_path = ROOT / "results" / "v2" / "metrics" / "selected" / "s2s-b-s1-val_en_heavy.json"
        pred_path = ROOT / "results" / "v2" / "evaluation" / "val" / "s2s-b-s1-val_en_heavy.jsonl"
        if not stored_path.is_file() or not pred_path.is_file():
            self.skipTest("Thiếu file val thật trong repo.")

        stored = json.loads(stored_path.read_text(encoding="utf-8"))
        gold = ev2.GOLD_SPLITS["val"].reader(ROOT / "data" / "v2" / "val_en.jsonl", "en", "heavy")
        guard_cfg = ev2._load_config(ROOT / "results" / "v2" / "guards" / "s2s-b.json", gav.GuardConfig, "en")
        post_cfg = ev2._load_config(
            ROOT / "results" / "v2" / "postprocess" / "s2s-b.json", gav.PostprocessConfig, "en"
        )
        terms = gav.metrics.load_terms(ROOT / "data" / "terms.csv")["en"]
        rows = gav.evaluate_val_run(
            system="s2s-b",
            seed="s1",
            lang="en",
            noise="heavy",
            gold=gold,
            pred_path=pred_path,
            post_cfg=post_cfg,
            guard_cfg=guard_cfg,
            terms=terms,
        )
        by_var = {r["variant"]: r for r in rows}
        self.assertAlmostEqual(
            by_var["raw"]["cer_pct"],
            stored["variants"]["raw"]["metrics"]["cer"] * 100.0,
            places=9,
        )
        self.assertAlmostEqual(
            by_var["full_guard"]["cer_pct"],
            stored["variants"]["guard"]["metrics"]["cer"] * 100.0,
            places=9,
        )
        self.assertEqual(
            by_var["full_guard"]["n_guard_fired"],
            stored["variants"]["guard"]["n_guard_fired"],
        )


if __name__ == "__main__":
    unittest.main()
