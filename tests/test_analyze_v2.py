"""Synthetic scores, protocol decisions and reproducible report artifacts."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analyze_v2 as av
import stats_v2 as st


def dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True) + "\n", encoding="utf-8")


def score_record(system: str, seed: int, split: str, lang: str, noise: str) -> dict:
    """Use evaluate_v2.evaluate_file/score_variant/document_counts field names."""
    companies = {"val": [f"V{i}" for i in range(4)],
                 "test_v1": [f"T{i}" for i in range(8)],
                 "test_b": [f"B{i}" for i in range(4)],
                 "l1": [f"L{i}" for i in range(12)],
                 "scan": ["SCAN1", "SCAN2"], "rq3b": ["R1", "R2"]}[split]
    source_errors = 1000 if noise == "heavy" else 200
    run = f"{system.lower()}-s{seed}-{split.replace('_', '-')}_{lang}_{noise}"
    variants = {}
    for variant in ("verbatim", "raw", "guard", "raw_notrim", "guard_notrim"):
        if system == "S2S-B":
            errors = (200 if variant.startswith("guard") else 300) if noise == "heavy" else 150
        elif system == "LLM-0.8":
            errors = (1000 if variant.startswith("guard") else 400) if noise == "heavy" else 190
        elif system == "A1":
            errors = 500 + 10 * seed
        elif system == "A2":
            errors = 350 + 4 * seed
        else:
            errors = 400
        docs = {}
        for company in companies:
            doc = f"{company}_2024_REPORT_{lang.upper()}"
            counts = {
                "company": company, "n_lines": 100, "target_chars": 10000,
                "errors": errors, "errors_src": source_errors, "lines_worse": 0,
                "lines_clean": 20, "clean_corrupted": 0, "exact_lines": 70,
                "num_n": 100, "num_ok": 95, "num_ok_src": 70,
                "num_broken": 0, "num_repaired": 25, "term_n": 100,
                "term_ok": 90, "term_ok_src": 60, "term_broken": 0,
            }
            if lang == "vi":
                counts.update(syl_n=1000, syl_ok=920, syl_ok_src=800, diac=20,
                              diac_src=100, diac_src_ok=800, diac_harmed=0)
            docs[doc] = counts
        metrics = {
            "n_lines": 100 * len(companies), "cer": errors / 10000,
            "cer_src": source_errors / 10000, "delta_cer": (errors - source_errors) / 10000,
            "worse_rate": 0, "clean_corrupted_rate": 0, "exact_line_rate": 0.7,
            "num_acc": 0.95, "num_acc_src": 0.7, "num_broken_rate": 0,
            "num_repaired_rate": 25 / 30, "num_value_change_introduced": 0,
            "term_recall": 0.9, "term_recall_src": 0.6, "term_broken_rate": 0,
            "term_restored_rate": 0.75, "abbr_broken_rate": 0, "cer_edge": errors / 10000,
        }
        if lang == "vi":
            metrics.update(der_fixed=0.02, der_fixed_src=0.1, syl_er=0.08, syl_er_src=0.2,
                           diac_harm_rate=0, diac_restoration_recall=0.8,
                           diac_harm_rate_diac_only=0, tonepos=0)
        for kind in ("corr", "det"):
            for weight in ("", "_w"):
                metrics.update({f"edit_{kind}_p{weight}": 0.8,
                                f"edit_{kind}_r{weight}": 0.6,
                                f"edit_{kind}_f05{weight}": 0.75})
        variants[variant] = {
            "metrics": metrics, "documents": docs, "wer": 0.1, "wer_src": 0.2,
            "n_changed": 0, "postprocess_flags": {}, "n_postprocess_flagged": 0,
            "guard_fired": {}, "n_guard_fired": 0,
        }
    return {"run": run, "system": run.rsplit(f"_{lang}_{noise}", 1)[0], "split": split,
            "lang": lang, "noise": noise, "n_lines": 100 * len(companies),
            "pred_file": f"results/v2/predictions/{run}.jsonl", "pred_sha256": "0" * 64,
            "gold_file": f"data/v2/{split}_{lang}.jsonl",
            "gold_sha256": hashlib.sha256(f"{split}/{lang}/{noise}".encode()).hexdigest(),
            "official_test": split != "val", "protocol_sha256": "1" * 64,
            "protocol_commit": "2" * 40, "prompt_sha256": [],
            "terms_file": "data/terms.csv", "terms_sha256": "3" * 64,
            "metrics": variants["verbatim"]["metrics"], "variants": variants}


def grammar_report(system: str, split: str, lang: str) -> dict:
    """Match gec_eval.main/evaluate_by_origin aggregate output."""
    block = {"items": 200, "lang": lang,
             "primary": {"metric": "m2_f0.5" if lang == "vi" else "errant_f0.5", "value": 0.8},
             "m2" if lang == "vi" else "errant":
             {"tp": 80, "fp": 20, "fn": 20, "p": 0.8, "r": 0.8, "f0.5": 0.8},
             "detection_span": {"p": 0.8, "r": 0.8, "f0.5": 0.8},
             "detection_sentence": {"p": 0.8, "r": 0.8, "f0.5": 0.8},
             "gleu": {"gleu": 0.8, "std": 0, "iterations": 1},
             "false_alarm": {"correct_sentences": 100, "alarms": 2, "rate": 0.02},
             "L3": {}, "L4": {}}
    return {"gold": f"data/v2/fingram_{split}_{lang}.jsonl",
            "prediction": f"results/v2/predictions/{system}-fingram-{split}_{lang}_gram.jsonl",
            "official_test": split == "test", "protocol_sha256": "1" * 64,
            "protocol_commit": "2" * 40, "overall": block,
            "by_origin": {origin: {**copy.deepcopy(block), "items": count}
                          for origin, count in (("rule", 30), ("llm", 40), ("correct", 100),
                                                ("natural", 30))}}


@pytest.fixture
def metrics_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "metrics"
    for system in av.MAIN_SYSTEMS:
        for seed in (1, 2, 3):
            for split in ("val", *av.TEST_SPLITS):
                for lang, noise in av.CELLS:
                    record = score_record(system, seed, split, lang, noise)
                    dump(directory / (record["run"] + ".json"), record)
    for system in ("A1", "A2"):
        for seed in range(1, 7):
            for split in ("val", *av.TEST_SPLITS):
                record = score_record(system, seed, split, "vi", "heavy")
                # D1 uses raw scores; other arm variants are optional.
                record["variants"] = {"raw": record["variants"]["raw"]}
                dump(directory / (record["run"] + ".json"), record)
    for system in ("A0", "A1-PM", "GR-S2S", "GR-LLM"):
        record = score_record(system, 1, "val", "vi", "heavy")
        dump(directory / (record["run"] + ".json"), record)
    for split, system in (("scan", "S2S-B"), ("rq3b", "rq3b-byt5-small-0.5m")):
        record = score_record(system, 1, split, "vi", "heavy" if split == "rq3b" else "scan")
        dump(directory / (record["run"] + ".json"), record)
    for system in ("gr-s2s", "gr-llm", "baseline"):
        for split in ("dev", "test"):
            for lang in av.LANGS:
                dump(directory / f"grammar-{system}-{split}-{lang}.json",
                     grammar_report(system, split, lang))
    return directory


@pytest.fixture
def no_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(av, "make_figures", lambda *_: None)


@pytest.fixture
def l1_scores() -> list[av.Score]:
    scores = []
    for seed in (1, 2, 3):
        for lang in av.LANGS:
            record = score_record("S2S-B", seed, "l1", lang, "gram")
            block = record["variants"]["guard"]
            for row in block["documents"].values():
                row["lines_changed"] = 0
            scores.append(av.Score("S2S-B", seed, "l1", lang, "gram", "guard",
                                   block, record["gold_sha256"]))
    return scores


def test_all_systems_tables_and_protocol_decisions(metrics_dir: Path, tmp_path: Path,
                                                   no_figures: None) -> None:
    out = tmp_path / "analysis"
    result = av.analyze(metrics_dir, out)
    assert not result["warnings"]
    assert result["selection"]["system"] == "S2S-B"
    assert result["selection"]["application_seed"] == 2
    tests = {t["id"]: t for t in result["hypotheses"] if t["family"] != "C"}
    assert tests["H1"]["decision"] == "reject"
    assert tests["H1"]["statistic"] == pytest.approx(-0.08)
    assert tests["H1"]["p"] == pytest.approx(2**-12)
    assert tests["H3"]["decision"] == "do not reject"
    assert tests["H3"]["p"] == 1
    assert tests["H5"]["alternative"] == "two-sided"
    assert tests["H5"]["p"] == pytest.approx(2**-11)
    assert len(tests["H5"]["seed_effects"]) == 9
    assert tests["H7"]["syllable_condition"] is True
    assert tests["H8"]["cluster"] == "company"
    assert tests["H8"]["n_clusters"] == 12
    assert tests["H9"]["n_clusters"] == 12
    assert tests["D1"]["decision"] == "reject"
    assert tests["D1"]["n_pairs"] == 6
    assert tests["D1"]["df"] == 5
    assert tests["D1"]["robust"] is True
    assert all(tests[g]["decision"] == "not tested" for g in ("G1", "G2", "G3"))
    assert not result["acceptance"]["S2S-B+G"]["recommended_for_auto_apply"]
    expected = {*av.TABLE_METRICS, "grammar_fingram", "hypothesis_results",
                "processing_sensitivity", "prespecified_analyses"}
    for name in expected:
        assert (out / f"{name}.csv").is_file()
        assert (out / f"{name}.md").is_file()
    with (out / "main_comparison.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next(r for r in rows if r["system"] == "S2S-B" and r["variant"] == "guard"
               and r["split"] == "pooled" and r["lang"] == "vi" and r["noise"] == "heavy"
               and r["metric"] == "cer")
    assert float(row["estimate"]) == pytest.approx(0.02)
    assert float(row["ci_low"]) == pytest.approx(0.02)
    assert float(row["ci_high"]) == pytest.approx(0.02)
    assert any(r["system"] == "OCR" for r in rows)
    with (out / "rq3b_learning_curve.csv").open(encoding="utf-8", newline="") as stream:
        curve = list(csv.DictReader(stream))
    assert any(r.get("training_syllables") == "500000" for r in curve)
    assert "NaN" not in (out / "hypotheses.json").read_text(encoding="utf-8")


def test_missing_system_retains_holm_family(metrics_dir: Path) -> None:
    for path in metrics_dir.glob("llm-0.8-*.json"):
        path.unlink()
    scores, _, metadata, warnings = av.read_inputs(metrics_dir)
    study = av.Study(scores)
    main, _ = av.select_main(study, metadata)
    tests = av.h_tests(study, main)
    assert any("Missing system: LLM-0.8" == w for w in warnings)
    assert main is None
    assert len(tests) == 9
    assert tests[0]["decision"] == "reject"
    assert tests[2]["decision"] == "not tested"
    assert "Missing system/seeds" in tests[2]["reason"]
    assert tests[6]["decision"] == "not tested"
    expected = st.holm_adjust([t["p"] if t["p"] is not None else 1 for t in tests])
    assert tests[0]["p_holm"] == expected[0]
    assert tests[2]["p_holm"] is None


def test_holm_adjustment_changes_rejection() -> None:
    tests = [av.new_test("H", f"H{i}", ["A", "B"], "cer", "less", 0.04)
             for i in range(9)]
    for test, p in zip(tests, [0.001, 0.006, 0.02, 0.2, 0.3, 0.4, 0.5, 0.8, None]):
        test["p"] = p
    av.apply_holm(tests, 0.04)
    assert tests[0]["p_holm"] == pytest.approx(0.009)
    assert tests[0]["decision"] == "reject"
    assert tests[1]["p_holm"] == pytest.approx(0.048)
    assert tests[1]["decision"] == "do not reject"
    assert tests[-1]["decision"] == "not tested"


def test_unweighted_effect_and_paired_coverage(metrics_dir: Path) -> None:
    scores, _, _, _ = av.read_inputs(metrics_dir)
    study = av.Study(scores)
    for score in scores:
        if score.system == "S2S-B" and score.variant == "guard" and score.noise == "heavy":
            docs = score.block["documents"]
            first = docs[sorted(docs)[0]]
            first.update(target_chars=100, errors=20, errors_src=10)
    diff = study.pair("S2S-B", "guard", "OCR", "raw", "cer", (("vi", "heavy"),))
    # Two positive small documents and ten negative large ones.
    assert st.unweighted_effect(diff.differences) == pytest.approx((2 * 0.1 - 10 * 0.08) / 12)
    score = next(s for s in scores if s.system == "S2S-B" and s.variant == "guard"
                 and s.split == "test_b" and s.lang == "vi" and s.noise == "heavy")
    score.block["documents"].pop(next(iter(score.block["documents"])))
    with pytest.raises(av.Unavailable, match="coverage"):
        study.pair("S2S-B", "guard", "OCR", "raw", "cer", (("vi", "heavy"),))


def test_h7_syllable_veto_and_seed_robustness(metrics_dir: Path) -> None:
    scores, _, _, _ = av.read_inputs(metrics_dir)
    for score in scores:
        if score.system == "S2S-B" and score.variant == "guard" and score.lang == "vi":
            if score.seed == 3:
                for row in score.block["documents"].values():
                    row["syl_ok"] = 700
    tests = av.h_tests(av.Study(scores), "S2S-B")
    assert tests[6]["p_holm"] < 0.04
    assert tests[6]["decision"] == "not recognized"
    assert not tests[6]["syllable_condition"]
    for score in scores:
        if score.system == "S2S-B" and score.seed == 3 and score.variant == "guard":
            for row in score.block["documents"].values():
                row["errors"] = 2500
    assert av.h_tests(av.Study(scores), "S2S-B")[0]["robust"] is False


def test_acceptance_bounds_and_zero_value_changes(metrics_dir: Path) -> None:
    scores, _, _, _ = av.read_inputs(metrics_dir)
    tests = av.acceptance_tests(av.Study(scores))
    ours = {t["id"]: t for t in tests if t["systems"][0] == "S2S-B+G"}
    assert ours["C1_vi"]["decision"] == "pass"
    assert ours["C1_vi"]["margin"] == pytest.approx(0.002)
    assert ours["C2_vi"]["upper"] == pytest.approx(st.wilson_upper(0, 1200))
    assert ours["C3"]["decision"] == "pass"
    assert ours["C5"]["decision"] == "pass"
    assert ours["C6"]["decision"] == "not tested"
    assert ours["C7"]["decision"] == "pass"
    score = next(s for s in scores if s.system == "S2S-B" and s.variant == "guard"
                 and s.split == "test_b" and s.seed == 3)
    score.block["metrics"]["num_value_change_introduced"] = 1
    assert next(t for t in av.acceptance_tests(av.Study(scores)) if t["id"] == "C4"
                and t["systems"][0] == "S2S-B+G")["decision"] == "fail"


@pytest.mark.parametrize("criterion,numerator,denominator,events,cells", [
    ("C2_vi", "lines_worse", "n_lines", 8, (("vi", "light"),)),
    ("C3", "diac_harmed", "diac_src_ok", 16, (("vi", "light"),)),
    ("C5", "term_broken", "term_ok_src", 1, av.CELLS),
])
def test_acceptance_rates_average_seeds(metrics_dir: Path, criterion: str, numerator: str,
                                       denominator: str, events: int,
                                       cells: tuple[tuple[str, str], ...]) -> None:
    scores, _, _, _ = av.read_inputs(metrics_dir)
    for score in scores:
        if (score.system == "S2S-B" and score.variant == "guard" and
                score.split in av.TEST_SPLITS and (score.lang, score.noise) in cells):
            for row in score.block["documents"].values():
                row[numerator] = events if score.seed == 1 else 0
    study = av.Study(scores)
    test = next(t for t in av.acceptance_tests(study) if t["id"] == criterion and
                t["systems"][0] == "S2S-B+G")
    rows = study.rows("S2S-B", "guard", av.TEST_SPLITS, cells, seed=1)
    n = sum(row[denominator] for row in rows.values())
    k = events * len(rows)
    assert test["statistic"] == pytest.approx(k / (3 * n))
    assert test["deff"] == 1
    assert test["upper"] == pytest.approx(st.wilson_upper(k / 3, n))
    assert st.wilson_upper(k, n) > test["threshold"]
    assert test["decision"] == "pass"


def test_c5_pools_cells_with_document_clusters(metrics_dir: Path) -> None:
    scores, _, _, _ = av.read_inputs(metrics_dir)
    for score in scores:
        if (score.system == "S2S-B" and score.variant == "guard" and
                score.split in av.TEST_SPLITS):
            for row in score.block["documents"].values():
                row["term_ok_src"] = 20 if score.noise == "light" else 200
                row["term_broken"] = 0 if score.noise == "light" else 1
    test = next(t for t in av.acceptance_tests(av.Study(scores)) if t["id"] == "C5" and
                t["systems"][0] == "S2S-B+G")
    assert test["n_clusters"] == 24
    assert test["statistic"] == pytest.approx(24 / 5280)
    assert test["deff"] == 1
    assert test["upper"] == pytest.approx(st.wilson_upper(24, 5280))
    assert st.wilson_upper(0, 240) > test["threshold"]
    assert test["decision"] == "pass"


def test_c6_averages_noise_free_l1_with_company_clusters(l1_scores: list[av.Score]) -> None:
    successes, trials, companies = [], [], []
    for score in l1_scores:
        for index, row in enumerate(score.block["documents"].values()):
            events = 12 if index < 6 else 4
            row["lines_changed"] = events if score.seed == 1 else 0
            if score.seed == 1:
                successes.append(events / 3)
                trials.append(row["n_lines"])
                companies.append(row["company"])
    test = next(t for t in av.acceptance_tests(av.Study(l1_scores))
                if t["id"] == "C6" and t["systems"][0] == "S2S-B+G")
    deff = st.proportion_design_effect(successes, trials, companies)
    assert deff > 1
    assert test["n_clusters"] == 12
    assert test["statistic"] == pytest.approx(sum(successes) / sum(trials))
    assert test["deff"] == pytest.approx(deff)
    assert test["upper"] == pytest.approx(st.wilson_upper(sum(successes), sum(trials), deff=deff))
    assert st.wilson_upper(3 * sum(successes), sum(trials)) > test["threshold"]
    assert test["decision"] == "pass"


@pytest.mark.parametrize("missing", ["language", "seed", "counts"])
def test_c6_requires_both_languages_three_seeds_and_counts(l1_scores: list[av.Score],
                                                          missing: str) -> None:
    if missing == "language":
        l1_scores = [s for s in l1_scores if s.lang == "vi"]
    elif missing == "seed":
        l1_scores = [s for s in l1_scores if not (s.seed == 3 and s.lang == "en")]
    else:
        for row in l1_scores[0].block["documents"].values():
            del row["lines_changed"]
    test = next(t for t in av.acceptance_tests(av.Study(l1_scores))
                if t["id"] == "C6" and t["systems"][0] == "S2S-B+G")
    assert test["decision"] == "not tested"
    assert test["reason"]


def test_ocr_baseline_has_no_changed_lines(l1_scores: list[av.Score]) -> None:
    for score in l1_scores:
        for row in score.block["documents"].values():
            row["lines_changed"] = 8
    baseline = [s for s in av.with_ocr_scores(l1_scores) if s.system == "OCR"]
    assert len(baseline) == 2
    assert all(row["lines_changed"] == 0 for score in baseline
               for row in score.block["documents"].values())


def test_scan_tables_use_available_cell_seeds(metrics_dir: Path) -> None:
    scores, reports, _, _ = av.read_inputs(metrics_dir)
    study = av.Study(scores)
    assert study.seeds("S2S-B", "guard") == [1, 2, 3]
    tables = av.build_tables(study, reports)
    rows = {row["metric"]: row for row in tables["scan_results"]
            if row["system"] == "S2S-B" and row["variant"] == "guard"}
    expected = {"cer": 0.015, "cer_src": 0.02, "delta_cer": -0.005,
                "worse_rate": 0, "num_acc": 0.95, "term_recall": 0.9}
    for metric, estimate in expected.items():
        assert rows[metric]["status"] == "available"
        assert rows[metric]["estimate"] == pytest.approx(estimate)
        assert rows[metric]["n_seeds"] == 1


def test_descriptive_rows_use_common_seeds_across_requested_splits(metrics_dir: Path) -> None:
    scores, reports, _, _ = av.read_inputs(metrics_dir)
    scores = [s for s in scores if not (s.system == "S2S-B" and s.variant == "guard" and
                                      s.split == "test_b" and s.lang == "vi" and
                                      s.noise == "heavy" and s.seed == 3)]
    for score in scores:
        if score.system == "S2S-B" and score.variant == "guard":
            for row in score.block["documents"].values():
                row["errors"] = {1: 100, 2: 300, 3: 900}[score.seed]
    study = av.Study(scores)
    rows = study.rows("S2S-B", "guard", av.TEST_SPLITS, (("vi", "heavy"),))
    assert {key[0] for key in rows} == set(av.TEST_SPLITS)
    assert len(rows) == 12
    assert all(row["errors"] == 200 for row in rows.values())
    pooled = next(row for row in av.build_tables(study, reports)["main_comparison"]
                  if row["system"] == "S2S-B" and row["variant"] == "guard" and
                  row["split"] == "pooled" and row["lang"] == "vi" and
                  row["noise"] == "heavy" and row["metric"] == "cer")
    assert pooled["estimate"] == pytest.approx(0.02)
    assert pooled["n_seeds"] == 2
    with pytest.raises(av.Unavailable, match="Missing S2S-B/guard/s3"):
        study.rows("S2S-B", "guard", av.TEST_SPLITS, (("vi", "heavy"),), required_seeds=3)
    with pytest.raises(av.Unavailable, match="Missing system/seeds"):
        study.rows("S2S-B", "guard", ("scan",), (("en", "scan"),))


def test_grammar_aggregate_limitations_and_g3() -> None:
    reports = [grammar_report(system, "test", lang)
               for system in ("gr-s2s", "baseline") for lang in av.LANGS]
    metadata = {"gram": "GR-S2S", "baselines": {"vi": "baseline", "en": "baseline"},
                "grammar_validated": True}
    tests, _ = av.grammar_tests(reports, metadata)
    assert "aggregate scores only" in tests[0]["reason"]
    assert tests[0]["decision"] == "not tested"
    assert tests[2]["p"] == pytest.approx(st.binomial_p_less(4, 200, 0.15))
    assert tests[2]["decision"] == "reject"
    assert tests[2]["p_holm"] == pytest.approx(3 * tests[2]["p"])
    cut, _ = av.grammar_tests(reports, dict(metadata, g2_cut=True))
    assert cut[2]["family_size"] == 2
    assert cut[2]["p_holm"] == pytest.approx(2 * cut[2]["p"])
    exploratory, _ = av.grammar_tests(reports, dict(metadata, grammar_validated=False))
    assert exploratory[2]["decision"] == "exploratory"


def test_grammar_randomization_uses_prespecified_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    reports = [grammar_report(system, "test", lang)
               for system in ("gr-s2s", "baseline") for lang in av.LANGS]
    for report in reports:
        report["sentence_scores"] = [
            {"id": origin, "origin": origin, "validated": True,
             "correct": origin == "correct", "changed": origin != "correct",
             "tp": 1 if origin != "correct" else 0, "fp": 0, "fn": 0}
            for origin in ("rule", "llm", "correct")]
    calls = []
    original = st.paired_randomization_test

    def fast_randomization(a: np.ndarray, b: np.ndarray, metric: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        # Exercise the shared algorithm; verify production requests the full 100000 draws.
        return original(a, b, metric, **{**kwargs, "draws": 32})

    monkeypatch.setattr(st, "paired_randomization_test", fast_randomization)
    tests, _ = av.grammar_tests(reports, {"gram": "gr-s2s", "baselines": {
        "vi": "baseline", "en": "baseline"}, "grammar_validated": True})
    assert len(calls) == 2
    assert all(c == {"draws": 100_000, "seed": 0, "alternative": "greater"} for c in calls)
    assert tests[0]["p"] == 1
    assert tests[0]["statistical_decision"] == "do not reject"
    assert tests[0]["decision"] == "exploratory"


def test_deterministic_rerun(metrics_dir: Path, tmp_path: Path, no_figures: None) -> None:
    output = tmp_path / "output"
    av.analyze(metrics_dir, output)
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    av.analyze(metrics_dir, output)
    after = {p.name: p.read_bytes() for p in output.iterdir()}
    assert before == after


def test_empty_cli_and_deterministic_pngs(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    directory = tmp_path / "empty"
    directory.mkdir()
    out = tmp_path / "analysis"
    args = ["--metrics_dir", str(directory), "--out", str(out)]
    assert av.main(args) == 0
    before = {p.name: p.read_bytes() for p in out.glob("*.png")}
    assert len(before) == 8
    assert all(blob.startswith(b"\x89PNG\r\n\x1a\n") for blob in before.values())
    assert av.main(args) == 0
    assert before == {p.name: p.read_bytes() for p in out.glob("*.png")}
    result = json.loads((out / "hypotheses.json").read_text(encoding="utf-8"))
    assert all(t["decision"] == "not tested" for t in result["hypotheses"])
    assert "Missing system: S2S-B" in capsys.readouterr().err


@pytest.mark.parametrize("name,split,expected", [
    ("s2s-b-s1-val", "val", ("S2S-B", 1)),
    ("llm-0.8-s3-test-b", "test_b", ("LLM-0.8", 3)),
    ("a1-pm-s6-test_v1", "test_v1", ("A1-PM", 6)),
    ("s2s-b-s1-l1-l1", "l1", ("S2S-B", 1)),
    ("lite-s2s-b-s2-l1", "l1", ("S2S-B", 2)),
    ("lite-llm-0.8-s3-l1", "l1", ("LLM-0.8", 3)),
    ("lite-gr-s2s-s1-l1", "l1", ("GR-S2S", 1)),
])
def test_system_identity(name: str, split: str, expected: tuple[str, int]) -> None:
    assert av.system_identity(name, split) == expected


def test_duplicate_and_v1_output_rejected(metrics_dir: Path) -> None:
    source = next(metrics_dir.glob("s2s-b-*.json"))
    duplicate = metrics_dir / "duplicate.json"
    duplicate.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Duplicate score cell"):
        av.read_inputs(metrics_dir)
    with pytest.raises(ValueError, match="v1"):
        av.analyze(metrics_dir, ROOT / "results" / "figures")
