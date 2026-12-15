"""Unit tests cho src/evaluate_v2.py: gold theo tập, biến thể, tài liệu, truy cập test, đường v1."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate_v2  # noqa: E402
import metrics  # noqa: E402
import metrics_v2  # noqa: E402
import stats_v2  # noqa: E402
from guardrails import apply_guard  # noqa: E402
from postprocess import clean_output  # noqa: E402

VI_GOLD = [
    {
        "id": "vi_a_heavy",
        "lang": "vi",
        "noise": "heavy",
        "doc_id": "AAA_2024_BCTN_VI",
        "source": "Doanh thu thuàn năm 2O24 đạt 1.250 tỷ đồng",
        "target": "Doanh thu thuần năm 2024 đạt 1.250 tỷ đồng",
    },
    {
        "id": "vi_b_heavy",
        "lang": "vi",
        "noise": "heavy",
        "doc_id": "AAA_2024_BCTN_VI",
        "source": "Lợi nhuận sau thuế",
        "target": "Lợi nhuận sau thuế",
    },
    {
        "id": "vi_c_heavy",
        "lang": "vi",
        "noise": "heavy",
        "doc_id": "BBB_2024_BCTN_VI",
        "source": "Tổng tài sàn tăng 15%",
        "target": "Tổng tài sản tăng 15%",
    },
    {
        "id": "vi_c_light",
        "lang": "vi",
        "noise": "light",
        "doc_id": "BBB_2024_BCTN_VI",
        "source": "Tổng tài sản tăng 15%",
        "target": "Tổng tài sản tăng 15%",
    },
]
VI_PRED = {
    "vi_a_heavy": "Doanh thu thuần năm 2024 đạt 1.250 tỷ đồng",
    "vi_b_heavy": "Lợi nhuận sau thuế.",
    "vi_c_heavy": "Tổng tài sản tăng 15%",
}
EN_GOLD = [
    {
        "id": "en_a_heavy",
        "lang": "en",
        "noise": "heavy",
        "doc_id": "AAA_2024_AR_EN",
        "source": "Net revenue reached 1,250 bi11ion",
        "target": "Net revenue reached 1,250 billion",
    },
    {
        "id": "en_b_heavy",
        "lang": "en",
        "noise": "heavy",
        "doc_id": "CCC_2024_AR_EN",
        "source": "Total assets",
        "target": "Total assets",
    },
]
EN_PRED = {"en_a_heavy": "Net revenue reached 1,250 billion", "en_b_heavy": "Total assets"}


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def run_main(args: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = evaluate_v2.main(args)
    return code, out.getvalue(), err.getvalue()


class TempCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.gold = self.tmp / "gold" / "{lang}.jsonl"
        write_jsonl(self.tmp / "gold" / "vi.jsonl", VI_GOLD)
        write_jsonl(self.tmp / "gold" / "en.jsonl", EN_GOLD)
        self.pred_dir = self.tmp / "pred"
        write_jsonl(
            self.pred_dir / "sys-val_vi_heavy.jsonl",
            [{"id": k, "prediction": v} for k, v in VI_PRED.items()],
        )
        write_jsonl(
            self.pred_dir / "sys-val_en_heavy.jsonl",
            [{"id": k, "prediction": v} for k, v in EN_PRED.items()],
        )
        self.metrics_dir = self.tmp / "metrics"
        self.summary = self.tmp / "summary.csv"

    def tearDown(self):
        self._tmp.cleanup()

    def base_args(self, split: str = "val") -> list[str]:
        return [
            "--split",
            split,
            "--gold",
            str(self.gold),
            "--metrics_dir",
            str(self.metrics_dir),
            "--summary",
            str(self.summary),
            "--access_log",
            str(self.tmp / "test_access.log"),
        ]

    def record(self, stem: str) -> dict:
        return json.loads((self.metrics_dir / f"{stem}.json").read_text(encoding="utf-8"))


class TestFileNames(unittest.TestCase):
    def test_noise_labels(self):
        for noise in ("light", "heavy", "rand", "scan", "gram"):
            pred = evaluate_v2.parse_pred_file(f"s2s-b-s1-val_vi_{noise}.jsonl")
            self.assertEqual((pred.system, pred.lang, pred.noise), ("s2s-b-s1-val", "vi", noise))

    def test_bad_names(self):
        for name in ("model_vi_medium.jsonl", "model_fr_light.jsonl", "model_vi_light.json"):
            with self.assertRaises(evaluate_v2.EvaluationError):
                evaluate_v2.parse_pred_file(name)

    def test_company(self):
        self.assertEqual(evaluate_v2.company_of("VCB_2024_BCTN_VI"), "VCB")
        self.assertEqual(evaluate_v2.company_of("VCB"), "VCB")

    def test_test_splits_are_marked(self):
        flagged = {name for name, split in evaluate_v2.GOLD_SPLITS.items() if split.is_test}
        self.assertEqual(flagged, {"test_v1", "test_b", "scan", "fingram_test", "rq3b", "l1"})


class TestGoldReaders(TempCase):
    def test_ocr_reader_filters_cell(self):
        rows = evaluate_v2.read_ocr_gold(self.tmp / "gold" / "vi.jsonl", "vi", "light")
        self.assertEqual([r.id for r in rows], ["vi_c_light"])
        with self.assertRaises(evaluate_v2.EvaluationError):
            evaluate_v2.read_ocr_gold(self.tmp / "gold" / "vi.jsonl", "vi", "rand")

    def test_ocr_reader_requires_doc_id(self):
        path = write_jsonl(self.tmp / "nodoc.jsonl", [{**VI_GOLD[0], "doc_id": None}])
        with self.assertRaises(evaluate_v2.EvaluationError):
            evaluate_v2.read_ocr_gold(path, "vi", "heavy")

    def test_fingram_reader_uses_first_reference(self):
        path = write_jsonl(
            self.tmp / "fg.jsonl",
            [
                {
                    "id": "fg1",
                    "lang": "vi",
                    "doc_id": "DGC_2024_BCTN_VI",
                    "source": "Qua kết quả cho thấy lợi nhuận tăng.",
                    "references": [
                        "Kết quả cho thấy lợi nhuận tăng.",
                        "Qua kết quả, lợi nhuận tăng.",
                    ],
                    "origin": "human",
                }
            ],
        )
        rows = evaluate_v2.read_fingram_gold(path, "vi", "gram")
        self.assertEqual(rows[0].target, "Kết quả cho thấy lợi nhuận tăng.")
        self.assertEqual(rows[0].noise, "gram")
        with self.assertRaises(evaluate_v2.EvaluationError):
            evaluate_v2.read_fingram_gold(path, "vi", "heavy")

    def test_register_split(self):
        split = evaluate_v2.GoldSplit("l1_probe", str(self.gold), False, evaluate_v2.read_ocr_gold)
        evaluate_v2.register_split(split)
        try:
            self.assertIs(evaluate_v2.GOLD_SPLITS["l1_probe"], split)
            self.assertEqual(split.gold_path("en"), self.tmp / "gold" / "en.jsonl")
        finally:
            del evaluate_v2.GOLD_SPLITS["l1_probe"]


class TestAlignment(TempCase):
    def gold_rows(self):
        return evaluate_v2.read_ocr_gold(self.tmp / "gold" / "vi.jsonl", "vi", "heavy")

    def test_missing_id_is_error(self):
        path = write_jsonl(self.tmp / "p_vi_heavy.jsonl", [{"id": "vi_a_heavy", "prediction": "x"}])
        with self.assertRaises(evaluate_v2.EvaluationError):
            evaluate_v2.align_predictions(self.gold_rows(), path)

    def test_source_mismatch_is_error(self):
        rows = [{"id": k, "prediction": v, "source": "khác"} for k, v in VI_PRED.items()]
        path = write_jsonl(self.tmp / "p_vi_heavy.jsonl", rows)
        with self.assertRaises(evaluate_v2.EvaluationError):
            evaluate_v2.align_predictions(self.gold_rows(), path)

    def test_order_follows_gold(self):
        rows = [{"id": k, "prediction": v} for k, v in reversed(VI_PRED.items())]
        path = write_jsonl(self.tmp / "p_vi_heavy.jsonl", rows)
        aligned = evaluate_v2.align_predictions(self.gold_rows(), path)
        self.assertEqual(aligned, list(VI_PRED.values()))


class TestEvaluateSynthetic(TempCase):
    def test_record_layout_and_values(self):
        code, out, err = run_main(
            [*self.base_args(), "--pred_dir", str(self.pred_dir), "--variants", "raw", "guard"]
        )
        self.assertEqual(code, 0, err)
        self.assertIn("sys-val_vi_heavy", out)
        record = self.record("sys-val_vi_heavy")
        self.assertEqual(
            (record["run"], record["system"], record["split"], record["lang"], record["noise"]),
            ("sys-val_vi_heavy", "sys-val", "val", "vi", "heavy"),
        )
        self.assertEqual(record["n_lines"], 3)
        self.assertFalse(record["official_test"])
        self.assertEqual(sorted(record["variants"]), ["guard", "raw", "verbatim"])
        self.assertEqual(record["metrics"], record["variants"]["verbatim"]["metrics"])
        self.assertIn("guard_config", record["variants"]["guard"])
        self.assertNotIn("guard_config", record["variants"]["raw"])

        targets = [r["target"] for r in VI_GOLD[:3]]
        sources = [r["source"] for r in VI_GOLD[:3]]
        preds = list(VI_PRED.values())
        terms = metrics.load_terms(evaluate_v2.DEFAULT_TERMS)
        expected = metrics_v2.compute_v2(preds, sources, targets, "vi", terms)
        verbatim = record["variants"]["verbatim"]
        self.assertAlmostEqual(verbatim["metrics"]["cer"], expected["cer"])
        self.assertAlmostEqual(verbatim["metrics"]["cer"], metrics.corpus_cer(preds, targets))
        self.assertAlmostEqual(verbatim["wer"], metrics.corpus_wer(preds, targets))
        self.assertFalse(any(key.startswith("line_") for key in verbatim["metrics"]))
        self.assertEqual(verbatim["n_changed"], 0)

    def test_variants_match_shared_postprocess_and_guard(self):
        code, _, err = run_main(
            [*self.base_args(), "--pred_dir", str(self.pred_dir), "--variants", "raw", "guard"]
        )
        self.assertEqual(code, 0, err)
        record = self.record("sys-val_vi_heavy")
        sources = [r["source"] for r in VI_GOLD[:3]]
        targets = [r["target"] for r in VI_GOLD[:3]]
        raw = [clean_output(s, p, "vi").text for s, p in zip(sources, VI_PRED.values())]
        guard = [apply_guard(s, r, "vi").text for s, r in zip(sources, raw)]
        for name, texts in (("raw", raw), ("guard", guard)):
            block = record["variants"][name]
            self.assertAlmostEqual(block["metrics"]["cer"], metrics.corpus_cer(texts, targets))
            changed = sum(t != p for t, p in zip(texts, VI_PRED.values()))
            self.assertEqual(block["n_changed"], changed)

    def test_document_changed_lines_compare_output_to_source(self):
        code, _, err = run_main(
            [*self.base_args(), "--pred_dir", str(self.pred_dir), "--variants", "raw", "guard"]
        )
        self.assertEqual(code, 0, err)
        variants = self.record("sys-val_vi_heavy")["variants"]
        verbatim = variants["verbatim"]
        self.assertEqual(verbatim["n_changed"], 0)
        self.assertEqual(verbatim["documents"]["AAA_2024_BCTN_VI"]["lines_changed"], 2)
        self.assertEqual(verbatim["documents"]["BBB_2024_BCTN_VI"]["lines_changed"], 1)
        for variant, changed in (("raw", 2), ("guard", 1)):
            docs = variants[variant]["documents"]
            self.assertEqual(docs["AAA_2024_BCTN_VI"]["lines_changed"], changed)
            self.assertEqual(docs["BBB_2024_BCTN_VI"]["lines_changed"], 1)
        docs = self.record("sys-val_en_heavy")["variants"]["verbatim"]["documents"]
        self.assertEqual(docs["AAA_2024_AR_EN"]["lines_changed"], 1)
        self.assertEqual(docs["CCC_2024_AR_EN"]["lines_changed"], 0)

    def test_notrim_variants_skip_only_trimming(self):
        long_pred = "Doanh thu thuần năm 2024 đạt 1.250 tỷ đồng. Lợi nhuận sau thuế tăng"
        preds = {**VI_PRED, "vi_a_heavy": long_pred}
        write_jsonl(
            self.pred_dir / "sys-val_vi_heavy.jsonl",
            [{"id": k, "prediction": v} for k, v in preds.items()],
        )
        variants = ["raw", "guard", "raw_notrim", "guard_notrim"]
        code, _, err = run_main(
            [*self.base_args(), "--pred_dir", str(self.pred_dir), "--variants", *variants]
        )
        self.assertEqual(code, 0, err)
        record = self.record("sys-val_vi_heavy")["variants"]
        self.assertEqual(record["raw"]["postprocess_flags"], {"trim": 1})
        self.assertEqual(record["raw_notrim"]["postprocess_flags"], {})
        self.assertTrue(record["raw"]["postprocess_config"]["trim"])
        self.assertFalse(record["raw_notrim"]["postprocess_config"]["trim"])
        self.assertFalse(record["guard_notrim"]["postprocess_config"]["trim"])
        self.assertIn("guard_config", record["guard_notrim"])
        self.assertLess(record["raw"]["metrics"]["cer"], record["raw_notrim"]["metrics"]["cer"])
        with self.summary.open(encoding="utf-8", newline="") as f:
            order = [r["variant"] for r in csv.DictReader(f) if r["run"] == "sys-val_vi_heavy"]
        self.assertEqual(order, ["verbatim", *variants])

    def test_document_blocks_add_up_to_cell(self):
        code, _, err = run_main([*self.base_args(), "--pred_dir", str(self.pred_dir)])
        self.assertEqual(code, 0, err)
        block = self.record("sys-val_vi_heavy")["variants"]["verbatim"]
        docs = block["documents"]
        self.assertEqual(sorted(docs), ["AAA_2024_BCTN_VI", "BBB_2024_BCTN_VI"])
        self.assertEqual(docs["AAA_2024_BCTN_VI"]["company"], "AAA")
        self.assertEqual(docs["AAA_2024_BCTN_VI"]["n_lines"], 2)

        def total(key):
            return sum(d[key] for d in docs.values())

        m = block["metrics"]
        self.assertAlmostEqual(total("errors") / total("target_chars"), m["cer"])
        self.assertAlmostEqual(total("errors_src") / total("target_chars"), m["cer_src"])
        self.assertAlmostEqual(total("num_ok") / total("num_n"), m["num_acc"])
        self.assertAlmostEqual(total("num_ok_src") / total("num_n"), m["num_acc_src"])
        self.assertAlmostEqual(total("diac") / total("syl_n"), m["der_fixed"])
        self.assertAlmostEqual(1 - total("syl_ok") / total("syl_n"), m["syl_er"])
        self.assertEqual(total("diac_harmed"), m["diac_harmed"])
        self.assertEqual(total("lines_worse"), m["lines_worse"])
        self.assertEqual(total("term_n"), m["term_n"])
        if m["term_n"]:
            self.assertAlmostEqual(total("term_ok") / total("term_n"), m["term_recall"])
        self.assertEqual(docs["AAA_2024_BCTN_VI"]["lines_worse"], 1)

    def test_company_clusters_pool_languages(self):
        code, _, err = run_main([*self.base_args(), "--pred_dir", str(self.pred_dir)])
        self.assertEqual(code, 0, err)
        parts = []
        for stem in ("sys-val_vi_heavy", "sys-val_en_heavy"):
            docs = self.record(stem)["variants"]["verbatim"]["documents"].values()
            parts.append(
                (
                    [d["num_ok"] for d in docs],
                    [d["num_ok_src"] for d in docs],
                    [d["num_n"] for d in docs],
                    [d["company"] for d in docs],
                )
            )
        pooled = stats_v2.pooled_cluster_rate_differences(parts)
        self.assertEqual(pooled.keys, ("AAA", "BBB"))
        # AAA: VI 2O24 -> 2024 sửa đúng (1 trên 2 token số), EN không đổi (1 token): 1/3.
        self.assertAlmostEqual(pooled.differences[0], 1 / 3)
        self.assertAlmostEqual(pooled.differences[1], 0.0)

    def test_summary_rows(self):
        code, _, err = run_main(
            [*self.base_args(), "--pred_dir", str(self.pred_dir), "--variants", "raw"]
        )
        self.assertEqual(code, 0, err)
        with self.summary.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            [(r["run"], r["variant"]) for r in rows],
            [
                ("sys-val_en_heavy", "verbatim"),
                ("sys-val_en_heavy", "raw"),
                ("sys-val_vi_heavy", "verbatim"),
                ("sys-val_vi_heavy", "raw"),
            ],
        )
        self.assertEqual(rows[0]["der_fixed_pct"], "")
        self.assertEqual(list(rows[0]), list(evaluate_v2.SUMMARY_COLUMNS))
        self.assertTrue(self.summary.read_bytes().endswith(b"\n"))
        self.assertNotIn(b"\r\n", self.summary.read_bytes())

    def test_no_terms(self):
        code, _, err = run_main(
            [*self.base_args(), "--pred_dir", str(self.pred_dir), "--variants", "--no_terms"]
        )
        self.assertEqual(code, 0, err)
        record = self.record("sys-val_en_heavy")
        self.assertIsNone(record["terms_file"])
        self.assertIsNone(record["metrics"]["term_recall"])
        self.assertNotIn("term_n", record["variants"]["verbatim"]["documents"]["CCC_2024_AR_EN"])

    def test_output_is_deterministic(self):
        args = [*self.base_args(), "--pred", str(self.pred_dir / "sys-val_vi_heavy.jsonl")]
        self.assertEqual(run_main(args)[0], 0)
        first = (self.metrics_dir / "sys-val_vi_heavy.json").read_bytes()
        self.assertEqual(run_main(args)[0], 0)
        self.assertEqual((self.metrics_dir / "sys-val_vi_heavy.json").read_bytes(), first)

    def test_duplicate_stems_rejected(self):
        other = self.tmp / "other" / "sys-val_vi_heavy.jsonl"
        write_jsonl(other, [{"id": k, "prediction": v} for k, v in VI_PRED.items()])
        code, _, err = run_main(
            [*self.base_args(), "--pred", str(other), "--pred_dir", str(self.pred_dir)]
        )
        self.assertEqual(code, 1)
        self.assertIn("trùng tên", err)


EDGE_GOLD = [
    ("e_empty", "XYZ_2024_BCTN_VI", "", "Xin chào", "Xin chào"),
    (
        "e_code",
        "XYZ_2024_BCTN_VI",
        "Mẫu số B05/TCTD ban hành",
        "Mẫu số B05/TCTD ban hành",
        "Mẫu số 805/TCTD ban hành",
    ),
    (
        "e_ward",
        "XYZ_2024_BCTN_VI",
        "Lô đất 91B đường Lê Lợi",
        "Lô đất 91B đường Lê Lợi",
        "Lô đất 918 đường Lê Lợi",
    ),
    (
        "e_digits",
        "QRS_2024_BCTN_VI",
        "Năm 2O24 đạt 1.25O tỷ",
        "Năm 2024 đạt 1.250 tỷ",
        "Năm 2024 đạt 1.250 tỷ",
    ),
    ("e_sep", "QRS_2024_BCTN_VI", "Giá 1.250 đồng", "Giá 1.250 đồng", "Giá 1,250 đồng"),
    ("e_nfd", "QRS_2024_BCTN_VI", "Giá bán", "Giá bán", "Gia\u0301 ba\u0301n  "),
]


class TestEdgeCases(TempCase):
    """Nguồn rỗng, mã (B05/TCTD, 91B), dấu phân cách, NFD qua cả ba biến thể."""

    def setUp(self):
        super().setUp()
        gold = [
            {"id": i, "lang": "vi", "noise": "heavy", "doc_id": d, "source": s, "target": t}
            for i, d, s, t, _ in EDGE_GOLD
        ]
        write_jsonl(self.tmp / "edge" / "vi.jsonl", gold)
        self.pred = write_jsonl(
            self.tmp / "edge_pred" / "edge-val_vi_heavy.jsonl",
            [{"id": i, "prediction": p} for i, *_, p in EDGE_GOLD],
        )

    def run_edge(self, *extra: str) -> tuple[int, str]:
        args = self.base_args()
        args[args.index("--gold") + 1] = str(self.tmp / "edge" / "{lang}.jsonl")
        code, _, err = run_main([*args, "--pred", str(self.pred), *extra])
        return code, err

    def test_guard_restores_codes_and_separators(self):
        code, err = self.run_edge("--variants", "raw", "guard")
        self.assertEqual(code, 0, err)
        variants = self.record("edge-val_vi_heavy")["variants"]
        self.assertGreater(variants["verbatim"]["metrics"]["cer"], 0.0)
        docs = variants["guard"]["documents"]
        self.assertEqual(docs["XYZ_2024_BCTN_VI"]["errors"], len("Xin chào"))
        self.assertEqual(docs["QRS_2024_BCTN_VI"]["errors"], 0)
        self.assertEqual(variants["guard"]["metrics"]["num_acc"], 1.0)
        self.assertEqual(variants["guard"]["metrics"]["num_value_change_introduced"], 0)
        self.assertEqual(variants["guard"]["guard_fired"], {"number": 3})
        self.assertEqual(variants["raw"]["postprocess_flags"], {"empty_source": 1})

    def test_changed_lines_ignore_normalization(self):
        code, err = self.run_edge("--variants", "raw", "guard")
        self.assertEqual(code, 0, err)
        variants = self.record("edge-val_vi_heavy")["variants"]
        self.assertEqual(variants["verbatim"]["n_changed"], 0)
        self.assertEqual(variants["raw"]["n_changed"], 1)
        self.assertEqual(variants["guard"]["n_changed"], 4)
        for variant, counts in (("verbatim", (3, 2)), ("raw", (2, 2)), ("guard", (0, 1))):
            docs = variants[variant]["documents"]
            self.assertEqual(docs["XYZ_2024_BCTN_VI"]["lines_changed"], counts[0])
            self.assertEqual(docs["QRS_2024_BCTN_VI"]["lines_changed"], counts[1])

    def test_empty_target_rejected(self):
        path = write_jsonl(self.tmp / "empty.jsonl", [{**VI_GOLD[0], "target": " \t"}])
        with self.assertRaises(evaluate_v2.EvaluationError):
            evaluate_v2.read_ocr_gold(path, "vi", "heavy")

    def test_document_counts(self):
        code, err = self.run_edge()
        self.assertEqual(code, 0, err)
        docs = self.record("edge-val_vi_heavy")["variants"]["verbatim"]["documents"]
        self.assertEqual(docs["XYZ_2024_BCTN_VI"]["n_lines"], 3)
        self.assertEqual(docs["QRS_2024_BCTN_VI"]["errors_src"], 2)
        self.assertEqual(docs["QRS_2024_BCTN_VI"]["errors"], 1)
        self.assertEqual(docs["QRS_2024_BCTN_VI"]["num_broken"], 1)
        self.assertEqual(docs["QRS_2024_BCTN_VI"]["num_repaired"], 2)

    def test_lexicon_gate_needs_evidence(self):
        config = self.tmp / "guard.json"
        config.write_text(json.dumps({"lexicon_gate": True}), encoding="utf-8")
        code, err = self.run_edge("--variants", "guard", "--guard_config", str(config))
        self.assertEqual(code, 1)
        self.assertIn("lexicon_gate", err)
        self.assertFalse(self.metrics_dir.exists())

        lexicon = self.tmp / "lexicon.txt"
        lexicon.write_bytes("Mẫu\nsố\nban\nhành\n\n".encode())
        code, err = self.run_edge(
            "--variants", "guard", "--guard_config", str(config), "--lexicon", str(lexicon)
        )
        self.assertEqual(code, 0, err)
        inputs = self.record("edge-val_vi_heavy")["variants"]["guard"]["guard_inputs"]
        self.assertEqual(
            inputs["lexicon_sha256"], hashlib.sha256(lexicon.read_bytes()).hexdigest()
        )
        self.assertIsNone(inputs["kenlm_file"])
        self.assertEqual(
            evaluate_v2.load_lexicon(lexicon), frozenset({"mẫu", "số", "ban", "hành"})
        )

    def test_bad_config_is_reported(self):
        config = self.tmp / "broken.json"
        config.write_text("{", encoding="utf-8")
        code, err = self.run_edge("--variants", "raw", "--postprocess_config", str(config))
        self.assertEqual(code, 1)
        self.assertIn("broken.json", err)
        code, err = self.run_edge("--postprocess_config", str(self.tmp / "missing.json"))
        self.assertEqual(code, 1)
        self.assertIn("missing.json", err)


class TestPaths(TempCase):
    def test_refuses_v1_metrics_dir(self):
        args = self.base_args()
        args[args.index("--metrics_dir") + 1] = str(ROOT / "results" / "metrics")
        before = sorted(p.name for p in (ROOT / "results" / "metrics").iterdir())
        code, _, err = run_main([*args, "--pred_dir", str(self.pred_dir)])
        self.assertEqual(code, 1)
        self.assertIn("v1", err)
        self.assertEqual(sorted(p.name for p in (ROOT / "results" / "metrics").iterdir()), before)

    def test_refuses_v1_summary(self):
        args = self.base_args()
        args[args.index("--summary") + 1] = str(ROOT / "results" / "summary.csv")
        code, _, _ = run_main([*args, "--pred_dir", str(self.pred_dir)])
        self.assertEqual(code, 1)
        self.assertFalse(self.metrics_dir.exists())

    def test_test_gold_through_other_split_refused(self):
        args = self.base_args()
        args[args.index("--gold") + 1] = "data/{lang}_test.jsonl"
        code, _, err = run_main([*args, "--pred_dir", str(self.pred_dir)])
        self.assertEqual(code, 1)
        self.assertIn("--official_test", err)
        self.assertFalse(self.metrics_dir.exists())

    def test_registered_gold_files_exist(self):
        # Đường dẫn trong GOLD_SPLITS phải là đúng tên file do các bộ dựng ghi.
        for split in evaluate_v2.GOLD_SPLITS.values():
            for lang in ("vi", "en"):
                if split.name == "scan_app" and lang == "en":
                    continue
                path = split.gold_path(lang)
                if split.name.startswith(("scan", "fingram", "rq3b", "l1")) and not path.exists():
                    continue
                self.assertTrue(path.is_file(), path)
        self.assertEqual(evaluate_v2.GOLD_SPLITS["test_b"].gold_path("vi"),
                         ROOT / "data" / "v2" / "testB_vi.jsonl")
        self.assertEqual(evaluate_v2.GOLD_SPLITS["val"].gold_path("en"),
                         ROOT / "data" / "v2" / "val_en.jsonl")
        self.assertEqual(evaluate_v2.GOLD_SPLITS["fingram_test"].gold_path("vi"),
                         ROOT / "data" / "v2" / "fingram_test_vi.jsonl")
        self.assertEqual(evaluate_v2.GOLD_SPLITS["scan"].gold_path("en"),
                         ROOT / "data" / "v2" / "scan_eval_en.jsonl")

    def test_test_b_gold_through_val_split_refused(self):
        args = self.base_args()
        args[args.index("--gold") + 1] = "data/v2/testB_{lang}.jsonl"
        code, _, err = run_main([*args, "--pred_dir", str(self.pred_dir)])
        self.assertEqual(code, 1)
        self.assertIn("--official_test", err)
        self.assertFalse(self.metrics_dir.exists())

    def test_copied_test_gold_detected_by_hash(self):
        source = ROOT / "data" / "v2" / "testB_vi.jsonl"
        copy = self.tmp / "renamed" / "something_vi.jsonl"
        copy.parent.mkdir()
        copy.write_bytes(source.read_bytes().replace(b"\n", b"\r\n"))
        self.assertEqual(evaluate_v2.test_gold_identity(copy), "data/v2/testB_vi.jsonl")
        self.assertEqual(evaluate_v2.test_gold_identity(ROOT / "data" / "en_test.jsonl"),
                         "data/en_test.jsonl")
        self.assertIsNone(evaluate_v2.test_gold_identity(ROOT / "data" / "v2" / "val_vi.jsonl"))
        self.assertIsNone(evaluate_v2.test_gold_identity(self.tmp / "gold" / "vi.jsonl"))

    def test_locked_hashes_cover_test_files(self):
        lock = json.loads((ROOT / "data" / "v2" / "dataset_v2.lock.json").read_text("utf-8"))
        hashes = evaluate_v2.locked_test_hashes()
        for name in ("data/v2/testB_en.jsonl", "data/v2/fingram_test_vi.jsonl",
                     "data/v2/scan_eval_vi.jsonl"):
            self.assertEqual(hashes[lock["files"][name]["sha256"]], name)

    def test_scan_reader(self):
        path = write_jsonl(self.tmp / "scan.jsonl", [
            {"id": "s1", "lang": "vi", "doc_id": "ACB_2024_BCTCKT_VI", "ocr": "tải chỉnh",
             "target": "tài chính"},
        ])
        (row,) = evaluate_v2.read_scan_gold(path, "vi", "scan")
        self.assertEqual((row.source, row.target, row.noise), ("tải chỉnh", "tài chính", "scan"))
        with self.assertRaises(evaluate_v2.EvaluationError):
            evaluate_v2.read_scan_gold(path, "vi", "heavy")

    def test_official_flag_on_val_refused(self):
        code, _, err = run_main(
            [*self.base_args(), "--official_test", "--pred_dir", str(self.pred_dir)]
        )
        self.assertEqual(code, 1)
        self.assertIn("không phải tập test", err)
        self.assertFalse((self.tmp / "test_access.log").exists())
        self.assertFalse(self.metrics_dir.exists())

    def test_defaults_are_v2(self):
        self.assertEqual(evaluate_v2.METRICS_DIR, ROOT / "results" / "v2" / "metrics")
        self.assertEqual(evaluate_v2.SUMMARY, ROOT / "results" / "v2" / "summary.csv")
        self.assertEqual(evaluate_v2.ACCESS_LOG, ROOT / "results" / "v2" / "test_access.log")


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@unittest.skipIf(shutil.which("git") is None, "cần git")
class TestOfficialTest(TempCase):
    def setUp(self):
        super().setUp()
        self.repo = self.tmp / "repo"
        (self.repo / "docs").mkdir(parents=True)
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "test")
        self.protocol = self.repo / "docs" / "eval_protocol_v2.md"
        self.protocol.write_bytes("# Giao thức\nquy tắc\n".encode())
        self.hash_file = self.repo / "docs" / "eval_protocol_v2.sha256"
        self.digest = hashlib.sha256(self.protocol.read_bytes()).hexdigest()
        self.log = self.tmp / "test_access.log"

    def commit(self, push: bool) -> None:
        git(self.repo, "add", "docs")
        git(self.repo, "commit", "-q", "-m", "protocol")
        if push:
            remote = self.tmp / "remote.git"
            git(self.tmp, "init", "-q", "--bare", str(remote))
            git(self.repo, "remote", "add", "origin", str(remote))
            git(self.repo, "push", "-q", "origin", "HEAD:main")
            git(self.repo, "fetch", "-q", "origin")

    def official_args(self) -> list[str]:
        return [
            *self.base_args("test_v1"),
            "--official_test",
            "--protocol_repo",
            str(self.repo),
            "--pred",
            str(self.pred_dir / "sys-val_vi_heavy.jsonl"),
        ]

    def assert_refused(self, message: str) -> None:
        code, _, err = run_main(self.official_args())
        self.assertEqual(code, 1)
        self.assertIn("Từ chối", err)
        self.assertIn(message, err)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.metrics_dir.exists())

    def test_test_split_requires_flag(self):
        args = [*self.base_args("test_v1"), "--pred_dir", str(self.pred_dir)]
        code, _, err = run_main(args)
        self.assertEqual(code, 1)
        self.assertIn("--official_test", err)
        self.assertFalse(self.metrics_dir.exists())

    def test_missing_hash_file_refused(self):
        self.commit(push=True)
        self.assert_refused("eval_protocol_v2.sha256")

    def test_mismatch_refused(self):
        self.hash_file.write_text("0" * 64 + "  docs/eval_protocol_v2.md\n", encoding="utf-8")
        self.commit(push=True)
        self.assert_refused("không chạy test")

    def test_unpushed_protocol_refused(self):
        self.hash_file.write_text(f"{self.digest}  docs/eval_protocol_v2.md\n", encoding="utf-8")
        self.commit(push=False)
        self.assert_refused("remote")

    def test_uncommitted_edit_refused(self):
        self.hash_file.write_text(f"{self.digest}  docs/eval_protocol_v2.md\n", encoding="utf-8")
        self.commit(push=True)
        self.protocol.write_bytes("# Giao thức\nquy tắc khác\n".encode())
        digest = hashlib.sha256(self.protocol.read_bytes()).hexdigest()
        self.hash_file.write_text(f"{digest}  docs/eval_protocol_v2.md\n", encoding="utf-8")
        self.assert_refused("chưa commit")

    def test_match_runs_and_logs(self):
        self.hash_file.write_text(f"{self.digest}  docs/eval_protocol_v2.md\n", encoding="utf-8")
        self.commit(push=True)
        code, _, err = run_main(self.official_args())
        self.assertEqual(code, 0, err)
        record = self.record("sys-val_vi_heavy")
        self.assertTrue(record["official_test"])
        self.assertEqual(record["protocol_sha256"], self.digest)
        self.assertEqual(len(record["protocol_commit"]), 40)
        self.assertEqual(record["split"], "test_v1")
        entries = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["tool"], "evaluate_v2")
        self.assertEqual(entries[0]["split"], "test_v1")
        self.assertEqual(entries[0]["protocol_sha256"], self.digest)
        self.assertEqual(len(entries[0]["pred_files"]), 1)
        self.assertEqual(run_main(self.official_args())[0], 0)
        self.assertEqual(len(self.log.read_text(encoding="utf-8").splitlines()), 2)

    def test_repository_protocol_state(self):
        if (ROOT / "docs" / "eval_protocol_v2.sha256").exists():
            self.skipTest("docs/eval_protocol_v2.sha256 đã được commit")
        with self.assertRaises(evaluate_v2.EvaluationError) as ctx:
            evaluate_v2.check_protocol(ROOT)
        self.assertIn("eval_protocol_v2.sha256", str(ctx.exception))


class TestFrozenV1Lines(TempCase):
    """Vài dòng dự đoán v1 đã khóa, chấm lại bằng v2 trên đúng gold test v1."""

    PRED = ROOT / "results" / "predictions" / "qwen3.5-2b-basic_vi_heavy.jsonl"
    GOLD = ROOT / "data" / "vi_test.jsonl"

    def setUp(self):
        super().setUp()
        with self.PRED.open(encoding="utf-8") as f:
            self.pred_rows = [json.loads(line) for _, line in zip(range(12), f)]
        ids = {row["id"] for row in self.pred_rows}
        with self.GOLD.open(encoding="utf-8") as f:
            self.gold_rows = [row for row in map(json.loads, f) if row["id"] in ids]
        write_jsonl(self.tmp / "frozen" / "vi.jsonl", self.gold_rows)
        self.pred = write_jsonl(self.tmp / "frozen_pred" / "qwen-v1_vi_heavy.jsonl", self.pred_rows)

    def test_v1_lines_score_consistently(self):
        args = self.base_args()
        args[args.index("--gold") + 1] = str(self.tmp / "frozen" / "{lang}.jsonl")
        code, _, err = run_main([*args, "--pred", str(self.pred), "--variants", "raw"])
        self.assertEqual(code, 0, err)
        record = self.record("qwen-v1_vi_heavy")
        self.assertEqual(record["n_lines"], 12)
        by_id = {row["id"]: row["prediction"] for row in self.pred_rows}
        preds = [by_id[row["id"]] for row in self.gold_rows]
        targets = [row["target"] for row in self.gold_rows]
        sources = [row["source"] for row in self.gold_rows]
        verbatim = record["variants"]["verbatim"]["metrics"]
        self.assertAlmostEqual(verbatim["cer"], metrics.corpus_cer(preds, targets))
        self.assertAlmostEqual(verbatim["cer_src"], metrics.corpus_cer(sources, targets))
        self.assertAlmostEqual(
            verbatim["worse_rate"], metrics.worse_rate(preds, sources, targets)
        )
        raw = [clean_output(s, p, "vi").text for s, p in zip(sources, preds)]
        self.assertAlmostEqual(
            record["variants"]["raw"]["metrics"]["cer"], metrics.corpus_cer(raw, targets)
        )
        docs = record["variants"]["verbatim"]["documents"]
        self.assertEqual(sum(d["n_lines"] for d in docs.values()), 12)
        self.assertTrue(all(d["company"] == doc.split("_")[0] for doc, d in docs.items()))
        self.assertFalse(math.isnan(verbatim["der_fixed"]))


if __name__ == "__main__":
    unittest.main()
