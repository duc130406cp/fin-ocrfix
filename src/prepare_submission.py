"""Build dataset provenance and explicitly labelled replay examples."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import demo
import evaluate
from analyze_extended import write_json
from provenance import file_hash

ROOT = Path(__file__).resolve().parents[1]
PRE_QA_COMMIT = "f08e437"


def dataset_manifest(root: Path = ROOT) -> dict:
    original = json.loads((root / "data/dataset.lock.json").read_text(encoding="utf-8"))
    annotations = {}
    for lang in ("vi", "en"):
        relative = f"data/{lang}_test.jsonl"
        before = subprocess.check_output(["git", "show", f"{PRE_QA_COMMIT}:{relative}"], cwd=root)
        if hashlib.sha256(before).hexdigest() != original["files"][f"{lang}_test.jsonl"]:
            raise ValueError(f"Original snapshot does not match lock: {relative}")
        old = [json.loads(line) for line in before.decode("utf-8").splitlines()]
        current = evaluate.read_jsonl(root / relative)
        if len(old) != len(current):
            raise ValueError(f"Frozen dataset size changed: {relative}")
        changed = 0
        for previous, now in zip(old, current):
            keys = {
                key for key in previous.keys() | now.keys() if previous.get(key) != now.get(key)
            }
            if keys - {"error_types"}:
                raise ValueError(f"Frozen content changed: {relative}, {now['id']}")
            changed += bool(keys)
        annotations[relative] = {
            "records": len(current),
            "rows_with_updated_labels": changed,
            "source_target_and_ids_unchanged": True,
        }
    files = [
        *sorted((root / "data").glob("*_test.jsonl")),
        *sorted((root / "data").glob("*_dev.jsonl")),
        root / "data/qa/adjudication.csv",
        root / "data/qa/qa_summary.json",
        root / "data/terms.csv",
        root / "data/sources.csv",
    ]
    manifest = {
        "version": "r1-postqa-v1",
        "status": "qa_completed_consensus_applied",
        "parent_lock": "data/dataset.lock.json",
        "parent_snapshot_commit": PRE_QA_COMMIT,
        "hash_normalization": "CRLF replaced by LF before SHA-256; UTF-8 otherwise unchanged",
        "annotation_changes": annotations,
        "files_sha256_lf": {p.relative_to(root).as_posix(): file_hash(p) for p in files},
    }
    write_json(root / "data/dataset.postqa.json", manifest)
    return manifest


def export_replays(root: Path = ROOT) -> None:
    gold = {
        row["id"]: row
        for lang in ("vi", "en")
        for row in evaluate.read_jsonl(root / f"data/{lang}_test.jsonl")
    }
    model_map = {
        "vietnamese-correction-v2": "bmd1905/vietnamese-correction-v2",
        "vn-spell-correction-small": "nrl-ai/vn-spell-correction-small",
        "coedit-large": "grammarly/coedit-large",
        "qwen3.5-2b-basic": "Qwen/Qwen3.5-2B (basic)",
        "qwen3.5-2b-strict": "Qwen/Qwen3.5-2B (strict)",
    }
    predictions = {
        path.stem: {row["id"]: row for row in evaluate.read_jsonl(path)}
        for path in sorted((root / "results/predictions").glob("*.jsonl"))
    }
    clean_en = next(
        row["id"]
        for row in sorted(gold.values(), key=lambda r: r["id"])
        if row["lang"] == "en"
        and row["noise"] == "light"
        and row["source"] == row["target"]
        and predictions["coedit-large_en_light"][row["id"]]["prediction"] != row["target"]
    )
    samples = [
        ("vi_8a5413b452e4c8ed_heavy", "VI · Khôi phục số nhưng còn lỗi dấu câu"),
        ("en_d4f8ed182332646c_heavy", "EN · Khôi phục dòng OCR nhiễu nặng"),
        (clean_en, "EN · Sửa quá tay trên dòng đã đúng"),
        ("vi_48361ccb53648aaf_heavy", "VI · Basic/strict và lỗi sinh lặp"),
    ]
    cases = []
    for rid, title in samples:
        row = gold[rid]
        results = [
            {
                "model": "baseline",
                "name": "Không sửa",
                "predictions": [row["source"]],
                "stats": [demo.line_stats(row["source"], row["source"], row["target"])],
                "error": None,
                "seconds": 0,
            }
        ]
        for stem, label in model_map.items():
            key = f"{stem}_{row['lang']}_{row['noise']}"
            if key not in predictions:
                continue
            pred = predictions[key][rid]["prediction"]
            results.append(
                {
                    "model": label,
                    "name": demo.MODEL_INFO[label]["name"],
                    "predictions": [pred],
                    "stats": [demo.line_stats(row["source"], pred, row["target"])],
                    "error": None,
                    "seconds": 0,
                }
            )
        cases.append(
            {
                "id": rid,
                "title": title,
                "split": "test",
                "response": {
                    "mode": "replay",
                    "sample_ids": [rid],
                    "lang": row["lang"],
                    "lines": [row["source"]],
                    "targets": [row["target"]],
                    "results": results,
                    "warnings": [],
                },
            }
        )
    write_json(root / "demo/web/public/replay.json", {"version": 1, "cases": cases})


def experiment_inventory(root: Path = ROOT) -> None:
    records = []
    for path in sorted((root / "results/logs").glob("*.meta.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        stem = path.name.removesuffix(".meta.json")
        pred = root / "results/predictions" / f"{stem}.jsonl"
        records.append(
            {
                "run": stem,
                "prediction_sha256_lf": file_hash(pred),
                "historical_environment": {
                    key: meta.get(key)
                    for key in (
                        "model_id",
                        "gpu",
                        "dtype",
                        "torch_version",
                        "transformers_version",
                        "batch_size",
                        "seed",
                        "max_new_tokens",
                        "timestamp_utc",
                    )
                },
                "historical_model_revision": meta.get("model_revision"),
                "historical_prompt_hash": meta.get("run_config", {}).get("prompt_sha256_lf"),
                "revision_note": "Unrecorded historical revisions cannot be inferred from today's Hub state.",
            }
        )
    write_json(root / "results/extended/experiment_inventory.json", {"runs": records})


def main() -> None:
    dataset_manifest()
    export_replays()
    experiment_inventory()
    print(
        "Prepared post-QA manifest, historical experiment inventory and labelled replay examples."
    )


if __name__ == "__main__":
    main()
