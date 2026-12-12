"""Reproducible, post-hoc diagnostics without changing the frozen C5 results."""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

import evaluate
import metrics
from correction_policy import POLICY_VERSION, review_correction
from provenance import file_hash


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cluster_interval(
    errors: np.ndarray,
    comparator: np.ndarray,
    lengths: np.ndarray,
    documents: list[str],
    draws: int,
    seed: int,
) -> tuple[float, float, float]:
    unique = sorted(set(documents))
    indices = np.array([unique.index(doc) for doc in documents])
    delta = np.bincount(indices, weights=errors - comparator, minlength=len(unique))
    denominators = np.bincount(indices, weights=lengths, minlength=len(unique))
    weights = np.random.default_rng(seed).multinomial(
        len(unique), [1 / len(unique)] * len(unique), size=draws
    )
    values = 100 * (weights @ delta) / (weights @ denominators)
    low, high = np.quantile(values, [0.025, 0.975])
    return tuple(
        round(float(value), 4) for value in (100 * delta.sum() / denominators.sum(), low, high)
    )


def formatting_view(text: str) -> str:
    return metrics.normalize_text(
        "".join(
            " " if unicodedata.category(char).startswith("P") else char
            for char in metrics.normalize_text(text).casefold()
        )
    )


def describe_run(rows: list[dict], predictions: list[str]) -> tuple[dict, dict[str, np.ndarray]]:
    sources = [metrics.normalize_text(row["source"]) for row in rows]
    targets = [metrics.normalize_text(row["target"]) for row in rows]
    preds = [metrics.normalize_text(pred) for pred in predictions]
    char_lengths = np.array([len(text) for text in targets])
    word_lengths = np.array([len(text.split()) for text in targets])
    source_char = np.array([Levenshtein.distance(t, s) for t, s in zip(targets, sources)])
    pred_char = np.array([Levenshtein.distance(t, p) for t, p in zip(targets, preds)])
    source_word = np.array(
        [Levenshtein.distance(t.split(), s.split()) for t, s in zip(targets, sources)]
    )
    pred_word = np.array(
        [Levenshtein.distance(t.split(), p.split()) for t, p in zip(targets, preds)]
    )
    clean = source_char == 0
    delta = pred_char - source_char
    added = np.maximum(delta, 0)
    numeric = [
        i
        for i, row in enumerate(rows)
        if row.get("has_number") and metrics.extract_numbers(targets[i])
    ]
    numbers = [metrics.number_diagnostics(s, p, t) for s, p, t in zip(sources, preds, targets)]
    restored = [rows[i]["id"] for i in numeric if numbers[i]["numbers_restored"]]
    lost = [
        rows[i]["id"]
        for i in numeric
        if set(metrics.extract_numbers(sources[i])) == set(metrics.extract_numbers(targets[i]))
        and not numbers[i]["number_set_match"]
    ]
    empty_source = [row["id"] for row in rows if not metrics.normalize_text(row["source"])]
    length_ratios = np.array([len(p) / len(t) for p, t in zip(preds, targets)])
    diagnostics = {
        "n_lines": len(rows),
        "cer_pct": round(float(100 * pred_char.sum() / char_lengths.sum()), 4),
        "wer_pct": round(float(100 * pred_word.sum() / word_lengths.sum()), 4),
        "better": int(sum(delta < 0)),
        "tied": int(sum(delta == 0)),
        "worse": int(sum(delta > 0)),
        "n_clean": int(sum(clean)),
        "clean_corrupted": int(sum(pred_char[clean] > 0)),
        "n_dirty": int(sum(~clean)),
        "dirty_exact_fixed": int(sum(pred_char[~clean] == 0)),
        "exact_lines": int(sum(pred_char == 0)),
        "n_number_lines": len(numeric),
        "number_set_pass": sum(numbers[i]["number_set_match"] for i in numeric),
        "number_ordered_pass": sum(numbers[i]["number_sequence_match"] for i in numeric),
        "number_multiset_pass": sum(
            Counter(metrics.extract_numbers(preds[i]))
            == Counter(metrics.extract_numbers(targets[i]))
            for i in numeric
        ),
        "number_restored_ids": restored,
        "number_correct_to_wrong_ids": lost,
        "broken_valid_number_lines": sum(numbers[i]["broken_valid_numbers"] for i in numeric),
        "new_values_on_nonnumeric_ids": [
            rows[i]["id"]
            for i in range(len(rows))
            if not metrics.extract_numbers(targets[i]) and numbers[i]["new_number_values"]
        ],
        "empty_source_ids": empty_source,
        "empty_prediction_count": sum(not pred for pred in preds),
        "length_ratio_median": round(float(np.median(length_ratios)), 4),
        "length_ratio_p95": round(float(np.quantile(length_ratios, 0.95)), 4),
        "long_output_ids": [rows[i]["id"] for i in range(len(rows)) if length_ratios[i] > 3],
        "top10_added_error_share": round(float(np.sort(added)[-10:].sum() / added.sum()), 4)
        if added.sum()
        else None,
        "formatting_insensitive_cer_pct": round(
            100
            * metrics.corpus_cer(
                [formatting_view(p) for p in preds], [formatting_view(t) for t in targets]
            ),
            4,
        ),
    }
    if rows[0]["lang"] == "vi":
        diacritics = metrics.diacritic_error_rate(preds, targets)
        target_syllables = sum(len(metrics.vi_syllables(t)) for t in targets)
        diagnostics.update(
            diacritic_pairs=diacritics["n_pairs"],
            target_syllables=target_syllables,
            diacritic_coverage=round(diacritics["n_pairs"] / target_syllables, 4),
        )
    arrays = {
        "char": pred_char,
        "source_char": source_char,
        "word": pred_word,
        "source_word": source_word,
        "char_lengths": char_lengths,
        "word_lengths": word_lengths,
    }
    return diagnostics, arrays


def generate(
    data_dir: Path, pred_dir: Path, summary_path: Path, out: Path, draws: int, seed: int
) -> dict:
    if draws < 100:
        raise ValueError("Use at least 100 bootstrap draws.")
    out.mkdir(parents=True, exist_ok=True)
    terms = metrics.load_terms(data_dir / "terms.csv")
    official = {
        (r["model"], r["lang"], r["noise"]): r
        for r in csv.DictReader(summary_path.open(encoding="utf-8-sig"))
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "method": {
            "analysis": "post-hoc; no model rerun or test-set tuning",
            "seed": seed,
            "draws": draws,
            "bootstrap": "paired percentile cluster bootstrap by doc_id, separately by language/noise",
            "interval_scope": "exploratory, 10 document clusters; no multiple-comparison adjustment",
            "policy": POLICY_VERSION,
            "policy_scope": "exploratory; thresholds not optimized on test",
            "hash_normalization": "UTF-8 file bytes with CRLF replaced by LF",
        },
        "input_hashes": {},
        "runs": {},
        "prompt_comparisons": [],
        "near_duplicates": {},
    }
    behavior, transitions, intervals, documents, guarded, formatting = [], [], [], [], [], []
    cache: dict[str, tuple[list[dict], dict[str, np.ndarray]]] = {}
    for path in sorted(pred_dir.glob("*.jsonl")):
        name = evaluate.parse_pred_filename(path)
        rows = evaluate.load_gold(data_dir / f"{name.lang}_test.jsonl", name.lang, name.noise)
        preds = evaluate.validate_and_align(rows, evaluate.read_jsonl(path), path)
        record = evaluate.evaluate_file(
            path, terms_by_lang=terms, data_dir=data_dir, log_dir=pred_dir.parent / "logs"
        )
        current_row = evaluate.summary_row(record, path)
        if current_row != official.get((name.model, name.lang, name.noise)):
            raise ValueError(f"Official summary does not match recalculation: {path}")
        report["input_hashes"][path.as_posix()] = file_hash(path)
        detail, arrays = describe_run(rows, preds)
        report["runs"][path.stem] = detail
        cache[path.stem] = rows, arrays
        key = {"model": name.model, "lang": name.lang, "noise": name.noise}
        behavior.append(
            {
                **key,
                **{
                    k: detail[k]
                    for k in [
                        "n_lines",
                        "n_clean",
                        "clean_corrupted",
                        "n_dirty",
                        "dirty_exact_fixed",
                        "exact_lines",
                        "better",
                        "tied",
                        "worse",
                    ]
                },
            }
        )
        transitions.append(
            {
                **key,
                "n_number_lines": detail["n_number_lines"],
                "restored": len(detail["number_restored_ids"]),
                "correct_to_wrong": len(detail["number_correct_to_wrong_ids"]),
                "broken_valid": detail["broken_valid_number_lines"],
                "set_pass": detail["number_set_pass"],
                "ordered_pass": detail["number_ordered_pass"],
                "new_values_on_nonnumeric": len(detail["new_values_on_nonnumeric_ids"]),
            }
        )
        formatting.append(
            {
                **key,
                "cer_pct": detail["cer_pct"],
                "formatting_insensitive_cer_pct": detail["formatting_insensitive_cer_pct"],
                "length_ratio_p95": detail["length_ratio_p95"],
                "long_output_count": len(detail["long_output_ids"]),
                "top10_added_error_share": detail["top10_added_error_share"],
            }
        )
        docs = [row["doc_id"] for row in rows]
        for doc in sorted(set(docs)):
            indices = np.array([i for i, value in enumerate(docs) if value == doc])
            documents.append(
                {
                    **key,
                    "doc_id": doc,
                    "n": len(indices),
                    "cer_pct": round(
                        float(
                            100
                            * arrays["char"][indices].sum()
                            / arrays["char_lengths"][indices].sum()
                        ),
                        4,
                    ),
                    "source_cer_pct": round(
                        float(
                            100
                            * arrays["source_char"][indices].sum()
                            / arrays["char_lengths"][indices].sum()
                        ),
                        4,
                    ),
                }
            )
        if name.model == "baseline":
            continue
        for metric, length_key in [("char", "char_lengths"), ("word", "word_lengths")]:
            delta, low, high = cluster_interval(
                arrays[metric], arrays[f"source_{metric}"], arrays[length_key], docs, draws, seed
            )
            intervals.append(
                {
                    **key,
                    "comparator": "baseline",
                    "metric": "CER" if metric == "char" else "WER",
                    "delta_pp": delta,
                    "low95_pp": low,
                    "high95_pp": high,
                }
            )
        decisions = [review_correction(row["source"], pred) for row, pred in zip(rows, preds)]
        guarded_preds = [decision.text for decision in decisions]
        guard_rates, guard_counts = evaluate.compute_metrics(
            rows, guarded_preds, terms[name.lang], name.lang
        )
        attempts = [
            i
            for i, (row, pred) in enumerate(zip(rows, preds))
            if metrics.normalize_text(row["source"]) != metrics.normalize_text(pred)
        ]
        accepted_edits = [i for i in attempts if decisions[i].accepted]
        correct_edits = sum(
            metrics.normalize_text(guarded_preds[i]) == metrics.normalize_text(rows[i]["target"])
            for i in accepted_edits
        )
        guarded.append(
            {
                **key,
                "policy": POLICY_VERSION,
                "n": len(rows),
                "raw_edit_attempts": len(attempts),
                "accepted_edits": len(accepted_edits),
                "edit_coverage_pct": round(100 * len(accepted_edits) / len(rows), 4),
                "accepted_edit_exact_pct": round(100 * correct_edits / len(accepted_edits), 4)
                if accepted_edits
                else None,
                "cer_pct": round(100 * guard_rates["cer"], 4),
                "wer_pct": round(100 * guard_rates["wer"], 4),
                "clean_bad_pct": round(100 * guard_rates["clean_corrupted_rate"], 4),
                "number_preservation_pct": round(100 * guard_rates["number_preservation"], 4),
                "broken_valid_numbers": guard_counts["broken_valid_numbers"],
            }
        )
    for lang in ("vi", "en"):
        dev = evaluate.read_jsonl(data_dir / f"{lang}_dev.jsonl")
        test = evaluate.read_jsonl(data_dir / f"{lang}_test.jsonl")
        targets = sorted({row["target"] for row in test})
        near = []
        for target in sorted({row["target"] for row in dev}):
            hit = process.extractOne(target, targets, scorer=fuzz.ratio)
            if hit and hit[1] >= 90:
                near.append(
                    {"dev_target": target, "test_target": hit[0], "ratio": round(hit[1], 4)}
                )
        report["near_duplicates"][lang] = near
        for split in ("dev", "test"):
            path = data_dir / f"{lang}_{split}.jsonl"
            report["input_hashes"][path.as_posix()] = file_hash(path)
        for noise in ("light", "heavy"):
            strict_key, basic_key = (
                f"qwen3.5-2b-strict_{lang}_{noise}",
                f"qwen3.5-2b-basic_{lang}_{noise}",
            )
            if strict_key not in cache or basic_key not in cache:
                continue
            rows, strict = cache[strict_key]
            basic = cache[basic_key][1]
            for metric, lengths in [("char", "char_lengths"), ("word", "word_lengths")]:
                delta, low, high = cluster_interval(
                    strict[metric],
                    basic[metric],
                    strict[lengths],
                    [r["doc_id"] for r in rows],
                    draws,
                    seed,
                )
                report["prompt_comparisons"].append(
                    {
                        "lang": lang,
                        "noise": noise,
                        "metric": "CER" if metric == "char" else "WER",
                        "delta_strict_minus_basic_pp": delta,
                        "low95_pp": low,
                        "high95_pp": high,
                    }
                )
    report["input_hashes"][summary_path.as_posix()] = file_hash(summary_path)
    for path in sorted((data_dir.parent / "prompts").glob("*.txt")):
        report["input_hashes"][path.as_posix()] = file_hash(path)
    for name, values in [
        ("behavior", behavior),
        ("number_transitions", transitions),
        ("uncertainty", intervals),
        ("by_document", documents),
        ("conservative_policy", guarded),
        ("output_diagnostics", formatting),
        ("prompt_comparisons", report["prompt_comparisons"]),
    ]:
        write_csv(out / f"{name}.csv", values)
    write_json(out / "analysis.json", report)
    render_plots(out, intervals, guarded)
    return report


def render_plots(out: Path, intervals: list[dict], guarded: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for lang in ("vi", "en"):
        subset = [row for row in intervals if row["lang"] == lang and row["metric"] == "CER"]
        fig, ax = plt.subplots(figsize=(9, 5))
        labels = [f"{row['model']} / {row['noise']}" for row in subset]
        for i, row in enumerate(subset):
            ax.plot([row["low95_pp"], row["high95_pp"]], [i, i], color="#2c5bbf")
            ax.scatter(row["delta_pp"], i, color="#1c2a3a", s=25)
        ax.axvline(0, color="#c4291c", linestyle="--", linewidth=1)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("CER difference from OCR (percentage points; lower is better)")
        ax.set_title(f"{lang.upper()}: paired document bootstrap, exploratory 95% intervals")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"cer_uncertainty_{lang}.{ext}", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for lang, marker in [("vi", "o"), ("en", "s")]:
        subset = [r for r in guarded if r["lang"] == lang]
        ax.scatter(
            [r["edit_coverage_pct"] for r in subset],
            [r["clean_bad_pct"] for r in subset],
            marker=marker,
            label=lang.upper(),
            alpha=0.8,
        )
    ax.set_xlabel("Accepted edits / all lines (%)")
    ax.set_ylabel("Corrupted clean lines (%)")
    ax.set_title(f"{POLICY_VERSION}: exploratory coverage and over-correction")
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"policy_coverage.{ext}", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--pred_dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--summary", type=Path, default=Path("results/summary.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/extended"))
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = generate(args.data_dir, args.pred_dir, args.summary, args.out, args.draws, args.seed)
    print(f"Verified {len(report['runs'])} runs; diagnostics written to {args.out}")


if __name__ == "__main__":
    main()
