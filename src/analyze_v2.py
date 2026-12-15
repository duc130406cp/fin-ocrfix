"""Build G7 tables, figures and protocol tests from saved v2 scores.

Evaluator JSON is authoritative; summary.csv contains rounded percentages and is
not used for inference. No predictions are generated or rescored here. Optional
``analysis_inputs.json`` supplies frozen selections and evidence absent from the
evaluator: ``main``, ``gram``, ``baselines`` (language to system), ``g2_cut``,
``grammar_validated`` and ``d1_pairs``. Grammar reports may additionally provide
``sentence_scores``: id, origin, validated, correct, changed, tp, fp, fn. These
are sufficient statistics from the language's official scorer, not OCR edits.
Without that evidence the affected tests remain unavailable or exploratory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import stats_v2 as st
from v2paths import RESULTS_V2, assert_v2_path

TEST_SPLITS = ("test_v1", "test_b")
LANGS = ("vi", "en")
CELLS = tuple((lang, noise) for lang in LANGS for noise in ("light", "heavy"))
MAIN_SYSTEMS = ("S2S-B", "LLM-0.8")
SEED = 0
BOOTSTRAP_DRAWS = 2000
D1_DRAWS = 10_000
GRAMMAR_DRAWS = 100_000

# Numerators and denominators are the additive document counts in evaluate_v2.
RATIOS = {
    "cer": ("errors", "target_chars"),
    "cer_src": ("errors_src", "target_chars"),
    "worse_rate": ("lines_worse", "n_lines"),
    "clean_corrupted_rate": ("clean_corrupted", "lines_clean"),
    "exact_line_rate": ("exact_lines", "n_lines"),
    "num_acc": ("num_ok", "num_n"),
    "num_acc_src": ("num_ok_src", "num_n"),
    "num_broken_rate": ("num_broken", "num_ok_src"),
    "term_recall": ("term_ok", "term_n"),
    "term_recall_src": ("term_ok_src", "term_n"),
    "term_broken_rate": ("term_broken", "term_ok_src"),
    "der_fixed": ("diac", "syl_n"),
    "der_fixed_src": ("diac_src", "syl_n"),
    "syl_er": ("syl_errors", "syl_n"),
    "syl_er_src": ("syl_errors_src", "syl_n"),
    "diac_harm_rate": ("diac_harmed", "diac_src_ok"),
}
DENOMINATORS = {
    "target_chars", "n_lines", "lines_clean", "num_n", "num_ok_src",
    "term_n", "term_ok_src", "syl_n", "diac_src_ok", "errors_src",
    "diac_src", "syl_errors_src",
}
TABLE_METRICS = {
    "main_comparison": ("cer", "cer_src", "delta_cer", "wer", "worse_rate",
                        "clean_corrupted_rate", "exact_line_rate", "cer_edge"),
    "numbers_terms": ("num_acc", "num_acc_src", "num_broken_rate", "num_repaired_rate",
                      "num_value_change_introduced", "term_recall", "term_recall_src",
                      "term_broken_rate", "term_restored_rate", "abbr_broken_rate"),
    "diacritics": ("der_fixed", "der_fixed_src", "syl_er", "syl_er_src",
                   "diac_restoration_recall", "diac_harm_rate", "diac_harm_rate_diac_only",
                   "tonepos"),
    "edit_scores": tuple(f"edit_{kind}_{score}{weight}"
                         for kind in ("corr", "det") for score in ("p", "r", "f05")
                         for weight in ("", "_w")),
    "dsc_arms": ("cer", "delta_cer", "worse_rate", "num_acc"),
    "rq3b_learning_curve": ("exact_line_rate", "syllable_accuracy", "cer"),
    "scan_results": ("cer", "cer_src", "delta_cer", "wer", "worse_rate", "num_acc",
                     "term_recall"),
}
NOTES = [
    "All rates are fractions; effects use unweighted cluster means. Micro rates are descriptive.",
    "Protocol sections 7-10 do not specify an analysis RNG seed or descriptive bootstrap size; "
    "use stats_v2 defaults: seed 0, 2000 descriptive draws, 10000 D1 draws.",
    "H and C1 enumerate every sign assignment, including zero-effect clusters. "
    "Missing H tests retain p=1 placeholders in the nine-test Holm family.",
    "C2/C3/C5/C6 use one-sided 95% Wilson bounds and observed cluster DEFF >= 1. "
    "Rates average document counts across three seeds; C5 pools all four test cells. "
    "C6 uses observed L1 cells in both languages and clusters by company.",
    "Main selection averages CER equally across four validation cells and seeds. "
    "If both candidates violate CleanCorr, minimize the maximum language-specific CleanCorr; "
    "ties favor S2S-B+G. Incomplete validation candidates cannot be selected.",
    "FinGram aggregate reports do not supply sentence statistics, validation provenance or "
    "threshold searches. G1/G2 require official sentence_scores; G confirmation additionally "
    "requires frozen grammar_validated evidence. Missing G2 is not evidence it was cut.",
    "summary.csv is rounded and unused. Saved generation scores are confidences, not outcomes; "
    "they alone cannot establish risk-coverage, template sensitivity or normalization sensitivity.",
    "RQ3b custom splits must retain evaluator document counts; training size is parsed from "
    "a run suffix such as -0.5m. L1 requires per-document source-to-output lines_changed counts; "
    "n_changed in evaluate_v2 measures postprocessing changes, not source-to-output changes.",
]


class Unavailable(ValueError):
    """Required evidence is missing or incompatible."""


@dataclass(frozen=True)
class Score:
    system: str
    seed: int
    split: str
    lang: str
    noise: str
    variant: str
    block: dict[str, Any]
    gold_hash: str | None


def system_identity(name: str, split: str = "") -> tuple[str, int]:
    """Remove split and seed suffixes from evaluator run names."""
    text = name.strip().lower().replace("_", "-")
    for suffix in sorted({split.replace("_", "-"), "test-v1", "test-b", "testb",
                          "test", "rq3b-test", "val", "scan", "scan-app",
                          "fingram-test", "fingram-dev"},
                         key=lambda v: (-len(v), v)):
        if suffix and text.endswith("-" + suffix):
            text = text[:-(len(suffix) + 1)]
            # Lượt niêm phong bổ sung thêm -l1 vào run trước khi runner thêm tên tập lần nữa.
            if re.fullmatch(r"l[1-5]", suffix) and text.endswith("-" + suffix):
                text = text[:-(len(suffix) + 1)]
            break
    text = text.removeprefix("lite-")
    match = re.search(r"-(?:s|seed-?)(\d+)$", text)
    seed = int(match[1]) if match else 1
    if match:
        text = text[:match.start()]
    aliases = {"s2s-b": "S2S-B", "llm-0.8": "LLM-0.8", "ocr": "OCR",
               "gr-s2s": "GR-S2S", "gr-llm": "GR-LLM"}
    return aliases.get(text, text.upper()), seed


def split_name(name: str) -> str:
    return {"test-v1": "test_v1", "test-B": "test_b", "testB": "test_b",
            "test-b": "test_b"}.get(name, name)


def finite(value: Any) -> Any:
    if isinstance(value, np.generic):
        return finite(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [finite(v) for v in value]
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(finite(value), ensure_ascii=False, sort_keys=True,
                               indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def read_inputs(directory: Path) -> tuple[list[Score], list[dict], dict, list[str]]:
    """Read evaluator and gec_eval JSON without relying on filenames for cells."""
    scores, grammar, warnings = [], [], []
    metadata: dict[str, Any] = {}
    seen: set[tuple] = set()
    for path in sorted(directory.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if path.name == "analysis_inputs.json":
            if metadata:
                raise ValueError("Multiple analysis_inputs.json files")
            metadata = data
            continue
        if not isinstance(data, dict):
            continue
        if "overall" in data and "by_origin" in data:
            grammar.append({**data, "_file": path.name})
            continue
        if not {"system", "split", "lang", "noise", "variants"} <= data.keys():
            continue
        split = split_name(data["split"])
        system, seed = system_identity(data["system"], split)
        for variant, block in sorted(data["variants"].items()):
            key = (system, seed, split, data["lang"], data["noise"], variant)
            if key in seen:
                raise ValueError(f"Duplicate score cell: {key}")
            seen.add(key)
            scores.append(Score(system, seed, split, data["lang"], data["noise"], variant,
                                block, data.get("gold_sha256")))
    if not scores:
        warnings.append("No evaluate_v2 score files found")
    for system in (*MAIN_SYSTEMS, "A0", "A1", "A1-PM", "A2", "GR-S2S", "GR-LLM"):
        if not any(s.system == system for s in scores):
            warnings.append(f"Missing system: {system}")
    return scores, grammar, metadata, warnings


def document_values(block: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    docs = block.get("documents")
    if not docs:
        raise Unavailable("Missing additive document counts")
    result = {}
    for doc, counts in sorted(docs.items()):
        row = dict(counts)
        for suffix in ("", "_src"):
            if "syl_n" in row and "syl_ok" + suffix in row:
                row["syl_errors" + suffix] = row["syl_n"] - row["syl_ok" + suffix]
        if not row.get("company"):
            raise Unavailable(f"Missing company for document {doc}")
        result[doc] = row
    return result


def with_ocr_scores(scores: Sequence[Score]) -> list[Score]:
    """Recover the unchanged OCR baseline from saved source counts."""
    result = list(scores)
    cells: dict[tuple, list[Score]] = defaultdict(list)
    for score in scores:
        cells[(score.split, score.lang, score.noise)].append(score)
    for (split, lang, noise), records in sorted(cells.items()):
        if any(s.system == "OCR" for s in records):
            continue
        source = records[0]
        if not source.block.get("documents"):
            continue
        docs = {}
        for doc, original in document_values(source.block).items():
            row = dict(original)
            for target, old in (("errors", "errors_src"), ("num_ok", "num_ok_src"),
                                ("term_ok", "term_ok_src"), ("diac", "diac_src"),
                                ("syl_ok", "syl_ok_src")):
                if old in row:
                    row[target] = row[old]
            for key in ("lines_worse", "clean_corrupted", "num_broken", "num_repaired",
                        "term_broken", "diac_harmed", "lines_changed"):
                if key in row:
                    row[key] = 0
            row["exact_lines"] = row["lines_clean"]
            docs[doc] = row
        metrics = {}
        for key, value in source.block["metrics"].items():
            if key.endswith("_src"):
                metrics[key.removesuffix("_src")] = value
        metrics.update(delta_cer=0, worse_rate=0, clean_corrupted_rate=0,
                       num_value_change_introduced=0, num_broken_rate=0, term_broken_rate=0,
                       diac_harm_rate=0)
        block = {"documents": docs, "metrics": metrics, "wer": source.block.get("wer_src")}
        result.append(Score("OCR", 1, split, lang, noise, "verbatim", block, source.gold_hash))
    return result


class Study:
    """Align seeds and document counts before statistical comparisons."""

    def __init__(self, scores: Sequence[Score]) -> None:
        self.scores = list(scores)
        self._ci_cache: dict[tuple[float, ...], tuple[float, float]] = {}

    def seeds(self, system: str, variant: str) -> list[int]:
        return sorted({s.seed for s in self.scores if s.system == system and s.variant == variant})

    def rows(self, system: str, variant: str, splits: Sequence[str],
             cells: Sequence[tuple[str, str]], seed: int | None = None,
             required_seeds: int | None = None) -> dict[tuple[str, ...], dict[str, Any]]:
        seeds = [seed] if seed is not None else self.seeds(system, variant)
        if seed is None and required_seeds is None:
            available = [{s.seed for s in self.scores if s.system == system and
                          s.variant == variant and s.split == split and
                          (s.lang, s.noise) == cell}
                         for split in splits for cell in cells]
            seeds = sorted(set.intersection(*available)) if available else []
        if not seeds or (required_seeds is not None and len(seeds) != required_seeds):
            raise Unavailable(f"Missing system/seeds: {system}/{variant}; "
                              f"expected {required_seeds or 'at least one'}, found {len(seeds)}")
        result = {}
        for split in splits:
            for lang, noise in cells:
                blocks = []
                hashes = set()
                for item_seed in seeds:
                    matches = [s for s in self.scores if (s.system, s.variant, s.seed,
                               s.split, s.lang, s.noise) ==
                               (system, variant, item_seed, split, lang, noise)]
                    if len(matches) != 1:
                        raise Unavailable(f"Missing {system}/{variant}/s{item_seed}: "
                                          f"{split}/{lang}/{noise}")
                    blocks.append(document_values(matches[0].block))
                    if matches[0].gold_hash:
                        hashes.add(matches[0].gold_hash)
                if len(hashes) > 1:
                    raise Unavailable(f"Gold hash differs across seeds: {system}/{split}/{lang}")
                docs = set(blocks[0])
                if any(set(b) != docs for b in blocks):
                    raise Unavailable(f"Document coverage differs across seeds: {system}")
                for doc in sorted(docs):
                    rows = [b[doc] for b in blocks]
                    if len({r["company"] for r in rows}) != 1:
                        raise Unavailable(f"Company mismatch: {doc}")
                    keys = set.intersection(*(set(r) for r in rows))
                    mean = {"company": rows[0]["company"]}
                    for key in sorted(keys - {"company"}):
                        values = [float(r[key]) for r in rows]
                        if not all(math.isfinite(v) and v >= 0 for v in values):
                            raise Unavailable(f"Invalid count {key}: {doc}")
                        if key in DENOMINATORS and len(set(values)) != 1:
                            raise Unavailable(f"Source/denominator mismatch {key}: {doc}")
                        mean[key] = sum(values) / len(values)
                    result[(split, lang, noise, doc)] = mean
        return result

    def pair(self, system: str, variant: str, control: str, control_variant: str,
             metric: str, cells: Sequence[tuple[str, str]], *,
             splits: Sequence[str] = TEST_SPLITS, seed: int | None = None,
             control_seed: int | None = None, company: bool = False,
             required_seeds: int | None = 3) -> st.ClusterDifferences:
        for split in splits:
            for lang, noise in cells:
                hashes = {s.gold_hash for s in self.scores if s.gold_hash and
                          s.system in (system, control) and s.split == split and
                          s.lang == lang and s.noise == noise}
                if len(hashes) > 1:
                    raise Unavailable(f"Paired gold hashes differ: {split}/{lang}/{noise}")
        a = self.rows(system, variant, splits, cells, seed,
                      required_seeds if seed is None else None)
        if control == "OCR":
            b = a
        else:
            b = self.rows(control, control_variant, splits, cells, control_seed,
                          required_seeds if control_seed is None else None)
        if set(a) != set(b):
            raise Unavailable("Paired systems have different document coverage")
        numerator, denominator = RATIOS[metric]
        nums_a, nums_b, den, labels = [], [], [], []
        for key in sorted(a):
            ra, rb = a[key], b[key]
            source_num = {"errors": "errors_src", "diac": "diac_src",
                          "syl_errors": "syl_errors_src", "term_ok": "term_ok_src",
                          "num_ok": "num_ok_src"}.get(numerator, numerator)
            needed_a = {numerator, denominator}
            needed_b = {source_num if control == "OCR" else numerator, denominator}
            if not needed_a <= ra.keys() or not needed_b <= rb.keys():
                raise Unavailable(f"Missing {metric} document counts")
            if ra[denominator] != rb[denominator] or ra["company"] != rb["company"]:
                raise Unavailable(f"Paired denominator/company mismatch: {key}")
            for shared in sorted(DENOMINATORS & ra.keys() & rb.keys()):
                if ra[shared] != rb[shared]:
                    raise Unavailable(f"Paired source mismatch {shared}: {key}")
            nums_a.append(ra[numerator])
            nums_b.append(rb[source_num if control == "OCR" else numerator])
            den.append(ra[denominator])
            labels.append(ra["company"] if company else document_label(key))
        diff = st.cluster_rate_differences(nums_a, nums_b, den, labels)
        if not diff.differences.size:
            raise Unavailable(f"No eligible {metric} clusters")
        return diff

    def ci(self, values: np.ndarray) -> tuple[float, float]:
        key = tuple(float(v) for v in values)
        if key not in self._ci_cache:
            interval = st.paired_bootstrap(lambda idx: float(values[idx].mean()), len(values),
                                           draws=BOOTSTRAP_DRAWS, seed=SEED)
            self._ci_cache[key] = (interval.low, interval.high)
        return self._ci_cache[key]


def new_test(family: str, hid: str, systems: Sequence[str], metric: str,
             alternative: str, alpha: float) -> dict[str, Any]:
    return {"family": family, "id": hid, "systems": list(systems), "metric": metric,
            "alternative": alternative, "alpha": alpha, "statistic": None, "p": None,
            "p_holm": None, "decision": "not tested", "n_clusters": 0, "notes": []}


def mark_unavailable(test: dict, exc: Exception | str) -> None:
    test["reason"] = str(exc)
    test["decision"] = "not tested"


def select_main(study: Study, metadata: dict) -> tuple[str | None, dict]:
    candidates, unavailable = [], []
    for system in MAIN_SYSTEMS:
        try:
            cer, clean = [], []
            for lang, noise in CELLS:
                rows = study.rows(system, "guard", ("val",), ((lang, noise),),
                                  required_seeds=3)
                cer.append(sum(r["errors"] for r in rows.values()) /
                           sum(r["target_chars"] for r in rows.values()))
                if noise == "light":
                    n = sum(r["lines_clean"] for r in rows.values())
                    if not n:
                        raise Unavailable(f"No clean validation lines: {system}/{lang}")
                    clean.append(sum(r["clean_corrupted"] for r in rows.values()) / n)
            candidates.append({"system": system, "cer": sum(cer) / 4,
                               "clean_max": max(clean), "eligible": max(clean) <= 0.02})
        except (Unavailable, KeyError, ZeroDivisionError) as exc:
            unavailable.append(str(exc))
    details: dict[str, Any] = {"candidates": candidates, "unavailable": unavailable}
    if len(candidates) != 2:
        details["reason"] = "Both main candidates need complete four-cell validation scores"
        return None, details
    eligible = [c for c in candidates if c["eligible"]]
    chosen = min(eligible or candidates,
                 key=lambda c: (c["cer"] if eligible else c["clean_max"],
                                MAIN_SYSTEMS.index(c["system"])))
    if metadata.get("main"):
        frozen = system_identity(re.sub(r"\+g$", "", metadata["main"], flags=re.I))[0]
        if frozen != chosen["system"]:
            details["reason"] = "Frozen main selection conflicts with validation rule"
            return None, details
        details["provenance"] = "Provided frozen selection; commit timing is not verified"
    else:
        details["provenance"] = "Reconstructed from validation only; frozen commit not supplied"
    details["system"] = chosen["system"]
    seed_cer = []
    for seed in study.seeds(chosen["system"], "guard"):
        values = []
        for cell in CELLS:
            rows = study.rows(chosen["system"], "guard", ("val",), (cell,), seed=seed)
            values.append(sum(r["errors"] for r in rows.values()) /
                          sum(r["target_chars"] for r in rows.values()))
        seed_cer.append((sum(values) / 4, seed))
    details["application_seed"] = sorted(seed_cer)[1][1]
    details["val_cer_by_seed"] = {str(seed): value for value, seed in seed_cer}
    return chosen["system"], details


def h_tests(study: Study, main: str | None) -> list[dict]:
    specs = [
        ("H1", "S2S-B", "guard", "OCR", "cer", "vi", "less"),
        ("H2", "S2S-B", "guard", "OCR", "cer", "en", "less"),
        ("H3", "LLM-0.8", "guard", "OCR", "cer", "vi", "less"),
        ("H4", "LLM-0.8", "guard", "OCR", "cer", "en", "less"),
        ("H5", "S2S-B", "raw", "LLM-0.8", "cer", "vi", "two-sided"),
        ("H6", "S2S-B", "raw", "LLM-0.8", "cer", "en", "two-sided"),
        ("H7", main, "guard", "OCR", "der_fixed", "vi", "less"),
        ("H8", main, "guard", "OCR", "term_recall", "both", "greater"),
        ("H9", main, "guard", "OCR", "num_acc", "both", "greater"),
    ]
    tests = []
    for hid, system, variant, control, metric, lang, alternative in specs:
        test = new_test("H", hid, [f"{system or 'MAIN'}:{variant}", control],
                        metric, alternative, st.H_ALPHA)
        test["cell"] = f"{lang}/heavy"
        cells = [(language, "heavy") for language in LANGS if lang in (language, "both")]
        company = hid in ("H8", "H9")
        test["cluster"] = "company" if company else "document"
        try:
            if system is None:
                raise Unavailable("Main system cannot be selected from validation")
            diff = study.pair(system, variant, control, "raw", metric, cells, company=company)
            flip = st.unweighted_sign_flip_test(diff.differences, seed=SEED,
                                               max_exact_clusters=len(diff.keys))
            test.update(statistic=flip.statistic, n_clusters=flip.n_clusters,
                        p={"less": flip.p_less, "greater": flip.p_greater,
                           "two-sided": flip.p_two_sided}[alternative],
                        min_p=2.0 ** ((1 if alternative == "two-sided" else 0) -
                                      flip.n_clusters), exact=True, draws=flip.n_draws)
            per_seed = []
            for seed in study.seeds(system, variant):
                controls = study.seeds(control, "raw") if control != "OCR" else [None]
                for control_seed in controls:
                    d = study.pair(system, variant, control, "raw", metric, cells,
                                   seed=seed, control_seed=control_seed, company=company)
                    if d.keys != diff.keys:
                        raise Unavailable("Eligible clusters differ across seeds")
                    per_seed.append(d.differences)
            consistency = st.unweighted_seed_consistency(
                per_seed, favourable=None if alternative == "two-sided" else alternative)
            test["seed_effects"] = list(consistency.per_seed)
            test["robust"] = consistency.consistent
            if not consistency.consistent:
                test["notes"].append("Not robust across seeds")
            split_effects = {}
            for split in TEST_SPLITS:
                try:
                    d = study.pair(system, variant, control, "raw", metric, cells,
                                   splits=(split,), company=company)
                    split_effects[split] = st.unweighted_effect(d.differences)
                except Unavailable as exc:
                    if not str(exc).startswith("No eligible"):
                        raise
                    split_effects[split] = None
                    test["notes"].append(f"No eligible {metric} clusters in {split}")
            test["split_effects"] = split_effects
            if all(v is not None for v in split_effects.values()) and st.split_disagreement(
                    *split_effects.values()):
                test["notes"].append("Inconsistent between test_v1 and test_b")
            if hid == "H7":
                rows = study.rows(system, variant, TEST_SPLITS, cells, required_seeds=3)
                source = sum(r["syl_errors_src"] for r in rows.values()) / sum(
                    r["syl_n"] for r in rows.values())
                syllable = []
                for seed in study.seeds(system, variant):
                    rows = study.rows(system, variant, TEST_SPLITS, cells, seed=seed)
                    syllable.append(sum(r["syl_errors"] for r in rows.values()) /
                                    sum(r["syl_n"] for r in rows.values()))
                test["syllable_condition"] = st.syllable_condition_met(syllable, source)
            test["notes"].append("Template sensitivity unavailable: evaluator drops line-level "
                                 "overlap scores; no template-independent claim is established")
        except (Unavailable, KeyError, ZeroDivisionError) as exc:
            test.update(p=None, statistic=None)
            mark_unavailable(test, exc)
        tests.append(test)
    apply_holm(tests, st.H_ALPHA)
    for test in tests:
        if test["id"] == "H7" and test["decision"] == "reject" and not test.get(
                "syllable_condition", False):
            test["decision"] = "not recognized"
            test["notes"].append("DER reduction accompanied by syllable loss")
    return tests


def apply_holm(tests: list[dict], alpha: float) -> None:
    """Keep unavailable members in the pre-registered family."""
    adjusted = st.holm_adjust([t["p"] if t["p"] is not None else 1.0 for t in tests])
    for test, p in zip(tests, adjusted):
        if test["p"] is not None:
            test["p_holm"] = p
            test["decision"] = "reject" if p <= alpha else "do not reject"


def d_test(study: Study, metadata: dict) -> dict:
    test = new_test("D", "D1", ["A2:raw", "A1:raw"], "cer", "less", st.D_ALPHA)
    try:
        seeds = study.seeds("A1", "raw")
        if seeds != study.seeds("A2", "raw") or len(seeds) not in st.D1_PAIR_COUNTS:
            raise Unavailable("D1 requires the same 5, 6 or 8 completed paired seeds")
        if metadata.get("d1_pairs", len(seeds)) != len(seeds):
            raise Unavailable("Completed DSC seed pairs conflict with frozen d1_pairs")
        a, b = [], []
        clusters = None
        for seed in seeds:
            diff = study.pair("A2", "raw", "A1", "raw", "cer", (("vi", "heavy"),),
                              seed=seed, control_seed=seed, required_seeds=None)
            if clusters is not None and diff.keys != clusters:
                raise Unavailable("DSC document coverage differs across paired seeds")
            clusters = diff.keys
            a.append(diff.differences)
            b.append(np.zeros_like(diff.differences))
        if len({len(row) for row in a}) != 1:
            raise Unavailable("DSC document coverage differs across paired seeds")
        result = st.paired_t_test(st.seed_differences(a, b), alternative="less")
        interval = st.seed_document_bootstrap(a, b, draws=D1_DRAWS, seed=SEED)
        test.update(statistic=result.t, estimate=result.mean, p=result.p_value,
                    n_clusters=len(a[0]), n_pairs=result.n_pairs, df=result.df,
                    ci_low=interval.low, ci_high=interval.high, robust=interval.high < 0,
                    draws=D1_DRAWS,
                    decision="reject" if result.p_value <= st.D_ALPHA else "do not reject")
        if not test["robust"]:
            test["notes"].append("Not robust: seed by document bootstrap includes zero")
        if "d1_pairs" not in metadata:
            test["notes"].append("Pair count inferred from completed files; "
                                 "val/time stopping provenance not supplied")
        if len(seeds) in (6, 8):
            val_d, val_a1 = [], []
            for seed in seeds[:6]:
                d = study.pair("A2", "raw", "A1", "raw", "cer", (("vi", "heavy"),),
                               splits=("val",), seed=seed, control_seed=seed,
                               required_seeds=None)
                val_d.append(st.unweighted_effect(d.differences))
                rows = study.rows("A1", "raw", ("val",), (("vi", "heavy"),), seed=seed)
                val_a1.append(np.mean([r["errors"] / r["target_chars"]
                                       for r in rows.values()]))
            extra = st.d1_needs_extra_pairs(val_d, float(np.mean(val_a1)))
            test["val_requests_eight_pairs"] = extra
            if extra and len(seeds) == 6 and metadata.get("d1_pairs") != 6:
                raise Unavailable("Val requires eight DSC pairs; no frozen time cut supplied")
    except (Unavailable, ValueError, KeyError, ZeroDivisionError) as exc:
        test.update(p=None, statistic=None)
        mark_unavailable(test, exc)
    return test


def document_label(key: tuple[str, ...]) -> str:
    return "|".join((key[0], key[1], key[-1]))


def criterion_rates(rows: Mapping[tuple, dict], numerator: str, denominator: str,
                    company: bool = False) -> tuple[float, float, float, int]:
    ordered = sorted(rows)
    k = [rows[key][numerator] for key in ordered]
    n = [rows[key][denominator] for key in ordered]
    labels = [rows[key]["company"] if company else document_label(key) for key in ordered]
    if not sum(n):
        raise Unavailable(f"No eligible trials for {numerator}/{denominator}")
    deff = st.proportion_design_effect(k, n, labels)
    upper = st.wilson_upper(sum(k), sum(n), deff=deff)
    return sum(k) / sum(n), upper, deff, len(set(labels))


def acceptance_tests(study: Study) -> list[dict]:
    tests = []
    for system in MAIN_SYSTEMS:
        for criterion in range(1, 8):
            cells = [(language, "light") for language in LANGS] if criterion in (1, 2) else [None]
            for cell in cells:
                label = f"C{criterion}" + (f"_{cell[0]}" if cell else "")
                metric = {1: "cer", 2: "worse_rate", 3: "diac_harm_rate",
                          4: "num_value_change_introduced", 5: "term_broken_rate",
                          6: "L1_changed_rate", 7: "prompt_leak"}[criterion]
                test = new_test("C", label, [system + "+G", "OCR"], metric, "less", 0.05)
                test["notes"].append("Acceptance criteria are not multiplicity-adjusted")
                try:
                    if criterion != 6:
                        study.rows(system, "guard", TEST_SPLITS, CELLS, required_seeds=3)
                    if criterion == 1:
                        assert cell is not None
                        d = study.pair(system, "guard", "OCR", "raw", "cer", (cell,))
                        rows = study.rows(system, "guard", TEST_SPLITS, (cell,), required_seeds=3)
                        margin = st.non_inferiority_margin(
                            [r["errors_src"] / r["target_chars"] for r in rows.values()])
                        result = st.unweighted_non_inferiority_test(
                            d.differences, margin, seed=SEED,
                            max_exact_clusters=len(d.keys))
                        test.update(statistic=result.estimate, margin=margin, p=result.p_value,
                                    n_clusters=result.n_clusters,
                                    decision="pass" if result.reject else "fail")
                        test["notes"].append("Pre-test val power estimate not in score files")
                    elif criterion in (2, 3, 5, 6):
                        use_cells = (cell,) if cell else (
                            (("vi", "light"),) if criterion == 3 else CELLS)
                        splits = ("l1",) if criterion == 6 else TEST_SPLITS
                        if criterion == 6:
                            use_cells = tuple(sorted({(s.lang, s.noise) for s in study.scores
                                                      if s.system == system and
                                                      s.variant == "guard" and s.split == "l1"}))
                            if {lang for lang, _ in use_cells} != set(LANGS):
                                raise Unavailable("L1 requires both vi and en")
                        num, den = {2: ("lines_worse", "n_lines"),
                                    3: ("diac_harmed", "diac_src_ok"),
                                    5: ("term_broken", "term_ok_src"),
                                    6: ("lines_changed", "n_lines")}[criterion]
                        rows = study.rows(system, "guard", splits, use_cells, required_seeds=3)
                        rate, upper, deff, n_clusters = criterion_rates(rows, num, den,
                                                                      criterion == 6)
                        threshold = {2: 0.05, 3: 0.01, 5: 0.01, 6: 0.05}[criterion]
                        passed = upper < threshold if criterion in (2, 3) else upper <= threshold
                        test.update(statistic=rate, upper=upper, deff=deff, threshold=threshold,
                                    n_clusters=n_clusters,
                                    decision="pass" if passed else "fail")
                    else:
                        chosen = [s for s in study.scores if s.system == system and
                                  s.variant == "guard" and s.split in TEST_SPLITS and
                                  (s.lang, s.noise) in CELLS]
                        if criterion == 4:
                            values = [s.block["metrics"]["num_value_change_introduced"]
                                      for s in chosen]
                        else:
                            study.rows(system, "guard", ("val",), CELLS, required_seeds=3)
                            chosen += [s for s in study.scores if s.system == system and
                                       s.variant == "guard" and s.split == "val" and
                                       (s.lang, s.noise) in CELLS]
                            if any("postprocess_flags" not in s.block for s in chosen):
                                raise Unavailable("Prompt leak flags were not saved")
                            values = [s.block["postprocess_flags"].get("prompt_leak", 0)
                                      for s in chosen]
                        if any(v is None for v in values):
                            raise Unavailable(f"Missing {metric} counts")
                        test.update(statistic=sum(values), decision="pass" if not any(values)
                                    else "fail", n_clusters=len({(s.split, s.lang, doc)
                                         for s in chosen for doc in s.block.get("documents", {})}))
                        test["notes"].append("Counts summed across all seeds; zero must hold "
                                             "in every cell and seed")
                except (Unavailable, KeyError, ZeroDivisionError) as exc:
                    mark_unavailable(test, exc)
                tests.append(test)
    return tests


def grammar_identity(report: dict) -> tuple[str, str, str]:
    lang = report["overall"]["lang"]
    gold = str(report.get("gold", "")).replace("\\", "/")
    split = "fingram_dev" if re.search(r"fingram_dev_", gold) else "fingram_test"
    if not re.search(r"fingram_(dev|test)_", gold):
        raise Unavailable("FinGram report gold path does not identify dev/test")
    pred = Path(str(report["prediction"]).replace("\\", "/")).stem
    pred = re.sub(r"_(vi|en)_gram$", "", pred)
    return system_identity(pred, split)[0], split, lang


def grammar_f05(counts: np.ndarray) -> float:
    """Match gec_eval.prf without importing training or language-model libraries."""
    tp, fp, fn = (float(v) for v in counts)
    p = tp / (tp + fp) if fp else 1.0
    r = tp / (tp + fn) if fn else 1.0
    return 1.25 * p * r / (0.25 * p + r) if p + r else 0.0


def grammar_tests(reports: Sequence[dict], metadata: dict) -> tuple[list[dict], dict]:
    indexed = {}
    for report in reports:
        key = grammar_identity(report)
        if key in indexed:
            raise ValueError(f"Duplicate FinGram report: {key}")
        indexed[key] = report
    details: dict[str, Any] = {}
    gram = metadata.get("gram")
    if gram:
        gram = system_identity(gram)[0]
        details["selection"] = "Provided frozen GRAM and deployment threshold reports"
    else:
        details["reason"] = ("Frozen GRAM/common-threshold selection not supplied; aggregate "
                             "dev reports cannot reconstruct a threshold search")
    baselines = metadata.get("baselines", {})
    g2_cut = metadata.get("g2_cut") is True
    complete_components = True
    if gram:
        for lang in (("vi",) if g2_cut else LANGS):
            report = indexed.get((gram, "fingram_test", lang), {})
            strata = report.get("by_origin", {})
            if any(strata.get(origin, {}).get("items") != n
                   for origin, n in (("rule", 30), ("llm", 40), ("correct", 100))):
                complete_components = False
    tests = []
    for number, lang in enumerate(LANGS, 1):
        baseline = baselines.get(lang)
        if baseline:
            baseline = system_identity(baseline)[0]
        test = new_test("G", f"G{number}", [gram or "GRAM", baseline or "BASELINE"],
                        "m2_f0.5" if lang == "vi" else "errant_f0.5", "greater", st.G_ALPHA)
        test["cell"] = f"fingram_test/{lang}"
        test["cluster"] = "sentence"
        test["notes"].append("Natural errors are exploratory and excluded")
        if number == 2 and g2_cut:
            mark_unavailable(test, "G2 explicitly cut in frozen analysis_inputs.json")
            tests.append(test)
            continue
        try:
            if not gram or not baseline:
                raise Unavailable("Frozen GRAM and language-specific dev-selected baseline required")
            left = indexed.get((gram, "fingram_test", lang))
            right = indexed.get((baseline, "fingram_test", lang))
            if left is None or right is None:
                raise Unavailable(f"Missing FinGram system report: {gram} or {baseline}/{lang}")
            if not left.get("sentence_scores") or not right.get("sentence_scores"):
                raise Unavailable("gec_eval saves aggregate scores only; paired G tests require "
                                  "official per-sentence tp/fp/fn and validated origin labels")
            a = {r["id"]: r for r in left["sentence_scores"]}
            b = {r["id"]: r for r in right["sentence_scores"]}
            if len(a) != len(left["sentence_scores"]) or len(b) != len(right["sentence_scores"]):
                raise Unavailable("Duplicate grammar sentence ids")
            if a.keys() != b.keys():
                raise Unavailable("FinGram sentence ids differ between paired systems")
            ids = []
            for rid in sorted(a):
                if any(a[rid][k] != b[rid][k] for k in ("origin", "validated", "correct")):
                    raise Unavailable(f"FinGram sentence metadata differs: {rid}")
                if a[rid]["origin"] in ("rule", "llm", "correct") and a[rid]["validated"]:
                    ids.append(rid)
            if {a[rid]["origin"] for rid in ids} != {"rule", "llm", "correct"}:
                raise Unavailable("FinGram rule, LLM and correct strata all required")
            counts = {origin: sum(a[rid]["origin"] == origin for rid in ids)
                      for origin in ("rule", "llm", "correct")}
            test["eligible_strata_counts"] = counts
            if counts != {"rule": 30, "llm": 40, "correct": 100}:
                complete_components = False
            arrays = [np.array([[side[rid][k] for k in ("tp", "fp", "fn")]
                                for rid in ids], dtype=float) for side in (a, b)]
            if any(np.any(v < 0) or not np.all(np.isfinite(v)) for v in arrays):
                raise Unavailable("Invalid grammar sentence counts")
            result = st.paired_randomization_test(*arrays, grammar_f05, draws=GRAMMAR_DRAWS,
                                                   seed=SEED, alternative="greater")
            test.update(statistic=result.statistic, p=result.p_value, n_clusters=len(ids),
                        draws=result.draws)
        except (Unavailable, KeyError) as exc:
            mark_unavailable(test, exc)
        tests.append(test)
    test = new_test("G", "G3", [gram or "GRAM"], "false_alarm_rate", "less", st.G_ALPHA)
    try:
        if not gram:
            raise Unavailable("Frozen GRAM selection and deployment threshold not supplied")
        alarms, total = 0, 0
        for lang in LANGS:
            report = indexed.get((gram, "fingram_test", lang))
            if report is None:
                raise Unavailable(f"Missing selected GRAM report: {lang}")
            counts = report["overall"]["false_alarm"]
            alarms += counts["alarms"]
            total += counts["correct_sentences"]
        if total != 200:
            raise Unavailable(f"G3 requires 200 correct sentences; found {total}")
        test.update(statistic=alarms / total, p=st.binomial_p_less(alarms, total, st.G3_NULL_RATE),
                    n_clusters=total, alarms=alarms, null_rate=st.G3_NULL_RATE)
    except (Unavailable, KeyError) as exc:
        mark_unavailable(test, exc)
    tests.append(test)
    apply_holm([t for t in tests if not (g2_cut and t["id"] == "G2")], st.G_ALPHA)
    for test in tests:
        test["family_size"] = 2 if g2_cut else 3
        if test["p"] is not None and (metadata.get("grammar_validated") is not True or
                                      not complete_components):
            test["statistical_decision"] = test["decision"]
            test["decision"] = "exploratory"
            test["notes"].append("Required FinGram validation provenance or registered "
                                 "stratum composition is incomplete")
    return tests, details


def table_row(system: str, variant: str, split: str, lang: str, noise: str,
              metric: str, **values: Any) -> dict[str, Any]:
    return {"system": system, "variant": variant, "split": split, "lang": lang,
            "noise": noise, "metric": metric, "estimate": None, "cluster_mean": None,
            "ci_low": None, "ci_high": None, "n_clusters": None, "n_seeds": None,
            "status": "available", "notes": "", **values}


def describe_metric(study: Study, rows: dict, metric: str) -> dict[str, Any]:
    if metric == "delta_cer":
        num, den = "errors", "target_chars"
    elif metric == "syllable_accuracy":
        num, den = "syl_ok", "syl_n"
    else:
        num, den = RATIOS[metric]
    if any(num not in r or den not in r for r in rows.values()):
        raise Unavailable(f"No document counts for {metric}")
    labels, numerators, denominators = [], [], []
    for key, row in sorted(rows.items()):
        labels.append(document_label(key))
        numerators.append(row[num] - row["errors_src"] if metric == "delta_cer" else row[num])
        denominators.append(row[den])
    _, rates, lengths = st.cluster_rates(numerators, denominators, labels)
    rates = rates[np.isfinite(rates)]
    if not rates.size or not sum(denominators):
        raise Unavailable(f"No eligible denominator for {metric}")
    result = {"estimate": sum(numerators) / sum(denominators),
              "cluster_mean": float(rates.mean()), "n_clusters": len(rates)}
    if metric in ("cer", "delta_cer", "exact_line_rate", "syllable_accuracy"):
        result["ci_low"], result["ci_high"] = study.ci(rates)
        result["notes"] = "95% document bootstrap of unweighted mean; micro estimate descriptive"
    if len(lengths) < 2:
        result["notes"] = "Single document: descriptive interval only"
    return result


def mean_scalar(records: Sequence[Score], metric: str) -> float:
    """Average seed scores within a cell; never average rates across unequal splits."""
    values = []
    for score in records:
        value = score.block.get(metric) if metric == "wer" else score.block["metrics"].get(metric)
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise Unavailable(f"Scalar {metric} not saved")
        values.append(value)
    if not values:
        raise Unavailable(f"No scalar scores for {metric}")
    return sum(values) / len(values)


def build_tables(study: Study, reports: Sequence[dict]) -> dict[str, list[dict]]:
    tables: dict[str, list[dict]] = {name: [] for name in TABLE_METRICS}
    groups: dict[tuple, list[Score]] = defaultdict(list)
    for score in study.scores:
        groups[(score.system, score.variant, score.split, score.lang, score.noise)].append(score)
    pooled = {(s.system, s.variant, "pooled", s.lang, s.noise)
              for s in study.scores if s.split in TEST_SPLITS}
    for key in sorted(set(groups) | pooled):
        system, variant, split, lang, noise = key
        records = groups.get(key, [])
        splits = TEST_SPLITS if split == "pooled" else (split,)
        is_rq3b = "rq3b" in split.lower() or "RQ3B" in system
        is_scan = split.startswith("scan")
        is_ocr = noise in ("light", "heavy", "rand") and not is_scan and not is_rq3b
        selected = []
        if is_ocr:
            selected.extend(("main_comparison", "numbers_terms", "edit_scores"))
            if lang == "vi":
                selected.append("diacritics")
            if re.match(r"^(A[012]|B[0-3])(?:-|$)", system):
                selected.append("dsc_arms")
        if is_scan:
            selected.append("scan_results")
        if is_rq3b:
            selected.append("rq3b_learning_curve")
        cell_seeds = set.intersection(*(
            {s.seed for s in groups.get((system, variant, part, lang, noise), [])}
            for part in splits))
        try:
            docs = study.rows(system, variant, splits, ((lang, noise),))
            error = None
        except Unavailable as exc:
            docs, error = {}, str(exc)
        for name in selected:
            for metric in TABLE_METRICS[name]:
                row = table_row(system, variant, split, lang, noise, metric,
                                n_seeds=len(cell_seeds))
                try:
                    if metric in RATIOS or metric in ("delta_cer", "syllable_accuracy"):
                        if error:
                            raise Unavailable(error)
                        row.update(describe_metric(study, docs, metric))
                    elif split != "pooled":
                        row["estimate"] = mean_scalar(records, metric)
                        row["notes"] = "Mean across seeds; no document-level sufficient statistics"
                    elif metric == "num_value_change_introduced":
                        row["estimate"] = sum(mean_scalar(groups[(system, variant, part,
                                                               lang, noise)], metric)
                                              for part in TEST_SPLITS)
                    else:
                        raise Unavailable("Pooled sufficient statistics absent; see per-split rows")
                except (Unavailable, KeyError) as exc:
                    row.update(status="not available", notes=str(exc))
                if is_rq3b:
                    match = re.search(r"(\d+(?:\.\d+)?)M(?:-|$)", system)
                    row["training_syllables"] = int(float(match[1]) * 1_000_000) if match else None
                tables[name].append(row)
    grammar = []
    for report in reports:
        system, split, lang = grammar_identity(report)
        for origin, block in [("overall", report["overall"]),
                              *sorted(report["by_origin"].items())]:
            primary = "m2" if lang == "vi" else "errant"
            for category in (primary, "detection_span", "detection_sentence", "false_alarm", "gleu"):
                for metric, value in sorted(block.get(category, {}).items()):
                    if not isinstance(value, (int, float)):
                        continue
                    grammar.append(table_row(system, "grammar", split, lang, origin,
                                             category + ":" + metric, estimate=value,
                                             notes="Natural stratum exploratory" if origin in
                                             ("natural", "llm_fill") else "Aggregate gec_eval score"))
    tables["grammar_fingram"] = grammar
    for name, rows in tables.items():
        if not rows:
            rows.append(table_row("", "", "", "", "", "", status="not available",
                                  notes=f"No scores for {name.replace('_', ' ')}"))
    return tables


def auxiliary_tables(study: Study, tests: list[dict]) -> dict[str, list[dict]]:
    sensitivity = []
    for score in study.scores:
        if score.variant not in ("raw", "guard", "raw_notrim", "guard_notrim"):
            continue
        sensitivity.append(table_row(score.system, score.variant, score.split, score.lang,
                                     score.noise, "cer", estimate=score.block["metrics"].get("cer"),
                                     n_seeds=1, seed=score.seed,
                                     notes="Trimming and guard sensitivity; exploratory"))
    diagnostics = [
        {"analysis": "Template sensitivity", "status": "not available",
         "reason": "Per-line overlap scores and outcomes are not saved by evaluate_v2"},
        {"analysis": "Four-level normalization sensitivity", "status": "not available",
         "reason": "Only normalized metrics are saved; raw text edit counts are absent"},
        {"analysis": "Risk-coverage and AURC with/without OCR confidence", "status": "not available",
         "reason": "Saved token confidences lack aligned edit correctness and frozen review decisions"},
        {"analysis": "Guard component ablations on val", "status": "not available",
         "reason": "Evaluator variants compare whole guards; component ablation scores need separate runs"},
        {"analysis": "GR-S2S application replacement", "status": "not available",
         "reason": "Stratified line bootstrap requires per-line counts discarded by evaluate_v2"},
    ]
    return {"hypothesis_results": [dict(t, notes="; ".join(t["notes"])) for t in tests],
            "processing_sensitivity": sensitivity or [{"status": "not available"}],
            "prespecified_analyses": diagnostics}


def write_table(directory: Path, name: str, rows: Sequence[dict]) -> None:
    """Write matching CSV and Markdown with stable column order and full precision."""
    columns = list(dict.fromkeys(key for row in rows for key in row))

    def cell(value: Any) -> str:
        value = finite(value)
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        return str(value)

    with (directory / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: cell(row.get(k)) for k in columns} for row in rows)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        values = [cell(row.get(k)).replace("|", "\\|").replace("\n", " ") for k in columns]
        lines.append("| " + " | ".join(values) + " |")
    (directory / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def make_figures(directory: Path, tables: Mapping[str, list[dict]]) -> None:
    """Plot cell panels with grayscale lines and explicit unavailable panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen_metrics = {"main_comparison": "cer", "numbers_terms": "num_acc",
                      "diacritics": "der_fixed", "edit_scores": "edit_corr_f05",
                      "dsc_arms": "cer", "grammar_fingram": None,
                      "rq3b_learning_curve": "exact_line_rate", "scan_results": "cer"}
    labels = {"cer": "Character error rate (%)", "num_acc": "Number accuracy (%)",
              "der_fixed": "Diacritic error rate (%)", "edit_corr_f05": "Edit F0.5 (%)",
              "exact_line_rate": "Exact line accuracy (%)"}
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180, "figure.facecolor": "white"}):
        for name, metric in chosen_metrics.items():
            rows = [r for r in tables[name] if r["estimate"] is not None and
                    (r["metric"] == metric if metric else r["metric"] in
                     ("m2:f0.5", "errant:f0.5")) and r.get("status") == "available"]
            if name == "grammar_fingram":
                rows = [r for r in rows if r["noise"] == "overall"]
            else:
                processed = {(r["system"], r["split"], r["lang"], r["noise"]) for r in rows
                             if r["variant"] in ("raw", "guard")}
                rows = [r for r in rows if r["variant"] in ("raw", "guard") or
                        (r["variant"] == "verbatim" and
                         (r["system"], r["split"], r["lang"], r["noise"]) not in processed)]
            if name == "rq3b_learning_curve" and any(r.get("training_syllables") for r in rows):
                rows = [r for r in rows if r.get("training_syllables")]
            panels = sorted({(r["split"], r["lang"], r["noise"]) for r in rows})
            n = max(1, len(panels))
            cols = min(3, n)
            largest = max((sum((r["split"], r["lang"], r["noise"]) == panel for r in rows)
                           for panel in panels), default=0)
            panel_height = max(3.8, 0.26 * largest + 1.2)
            fig, axes = plt.subplots(math.ceil(n / cols), cols, squeeze=False,
                                     figsize=(6 * cols, panel_height * math.ceil(n / cols)))
            title = "RQ3b learning curve" if name == "rq3b_learning_curve" else (
                "DSC arms" if name == "dsc_arms" else name.replace("_", " ").capitalize())
            fig.suptitle(title)
            if not rows:
                axes.flat[0].text(0.5, 0.5, "Scores not available", ha="center", va="center",
                                  transform=axes.flat[0].transAxes)
                axes.flat[0].set_axis_off()
            for ax, panel in zip(axes.flat, panels):
                selected = [r for r in rows if (r["split"], r["lang"], r["noise"]) == panel]
                selected.sort(key=lambda r: (r["system"], r["variant"]))
                ax.set_title(" / ".join(panel))
                ax.set_ylabel("System and processing variant")
                ax.set_xlabel(labels.get(metric, "Grammar F0.5 (%)"))
                if name == "rq3b_learning_curve" and all(
                        r.get("training_syllables") is not None for r in selected):
                    curves: dict[tuple, list[dict]] = defaultdict(list)
                    for row in selected:
                        model = re.sub(r"-\d+(?:\.\d+)?M(?=-|$)", "", row["system"])
                        curves[(model, row["variant"])].append(row)
                    for index, (label, curve) in enumerate(sorted(curves.items())):
                        curve.sort(key=lambda r: r["training_syllables"])
                        means = [100 * r["cluster_mean"] for r in curve]
                        errors = [[max(0.0, 100 * (r["cluster_mean"] - r["ci_low"])) for r in curve],
                                  [max(0.0, 100 * (r["ci_high"] - r["cluster_mean"])) for r in curve]]
                        ax.errorbar([r["training_syllables"] / 1_000_000 for r in curve],
                                    means, yerr=errors, color="black", capsize=2,
                                    linestyle=("-", "--", ":", "-.")[index % 4],
                                    marker=("o", "s", "^", "D")[index % 4],
                                    markerfacecolor="white", label=":".join(label))
                    ax.set_xlabel("Training syllables (millions)")
                    ax.set_ylabel(labels["exact_line_rate"])
                    ax.legend(fontsize=7)
                    ax.grid(axis="y", color="0.85", linewidth=0.5)
                    continue
                for index, row in enumerate(selected):
                    value = row["cluster_mean"] if row["cluster_mean"] is not None else row["estimate"]
                    x = 100 * value
                    ax.plot(x, index, marker=("o", "s", "^", "D")[index % 4], color="black",
                            markerfacecolor="white" if index % 2 else "black", linestyle="none")
                    if row.get("ci_low") is not None:
                        ax.hlines(index, 100 * row["ci_low"], 100 * row["ci_high"], color="0.4")
                ax.set_yticks(range(len(selected)))
                ax.set_yticklabels([r["system"] + ":" + r["variant"] for r in selected], fontsize=8)
                ax.invert_yaxis()
                ax.grid(axis="x", color="0.85", linewidth=0.5)
            for ax in list(axes.flat)[max(1, len(panels)):]:
                ax.set_axis_off()
            fig.text(0.5, 0.005, "Document means where counts exist; intervals are 95% bootstrap CIs",
                     ha="center", fontsize=8)
            fig.tight_layout(rect=(0, 0.03, 1, 0.96))
            fig.savefig(directory / f"{name}.png", metadata={"Software": "fin-ocrfix analyze_v2"})
            plt.close(fig)


def analyze(metrics_dir: Path, out: Path) -> dict[str, Any]:
    """Run the sealed analysis without changing input scores."""
    metrics_dir, out = Path(metrics_dir).resolve(), Path(out).resolve()
    assert_v2_path(out)
    if out == metrics_dir or metrics_dir.is_relative_to(out):
        raise ValueError("Output directory must not contain the input metrics directory")
    scores, grammar, metadata, warnings = read_inputs(metrics_dir)
    study = Study(with_ocr_scores(scores))
    main, selection = select_main(study, metadata)
    tests = h_tests(study, main)
    tests.append(d_test(study, metadata))
    grammar_results, grammar_selection = grammar_tests(grammar, metadata)
    tests.extend(grammar_results)
    tests.extend(acceptance_tests(study))
    acceptance = {}
    for system in MAIN_SYSTEMS:
        relevant = [t for t in tests if t["family"] == "C" and t["systems"][0] == system + "+G"]
        acceptance[system + "+G"] = {
            "recommended_for_auto_apply": all(t["decision"] == "pass" for t in relevant),
            "status": "pass" if all(t["decision"] == "pass" for t in relevant) else
                      "fail" if any(t["decision"] == "fail" for t in relevant) else "not established",
        }
    result = {"protocol": "docs/eval_protocol_v2.md", "seed": SEED,
              "bootstrap_draws": BOOTSTRAP_DRAWS, "notes": NOTES, "warnings": warnings,
              "selection": selection, "grammar_selection": grammar_selection,
              "acceptance": acceptance, "hypotheses": tests}
    tables = build_tables(study, grammar)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in {**tables, **auxiliary_tables(study, tests)}.items():
        write_table(out, name, rows)
    write_json(out / "hypotheses.json", result)
    make_figures(out, tables)
    return finite(result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metrics_dir", type=Path, default=RESULTS_V2 / "metrics")
    parser.add_argument("--out", type=Path, default=RESULTS_V2 / "analysis")
    args = parser.parse_args(argv)
    try:
        result = analyze(args.metrics_dir, args.out)
    except (ValueError, OSError, TypeError) as exc:
        print(f"Analysis error: {exc}", file=sys.stderr)
        return 1
    for warning in result["warnings"]:
        print(warning, file=sys.stderr)
    print(f"Wrote G7 analysis to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
