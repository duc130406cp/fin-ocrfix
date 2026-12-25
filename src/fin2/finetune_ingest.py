# Nhận results.zip của notebook fine-tune ByT5 và áp quy tắc chấp nhận đã đăng ký trước

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT
CONFIG = ROOT / "results/v3/finetune_byt5_config.json"
BEFORE = ROOT / "results/v3/byt5_decision_b.json"
VAL_TOLERANCE = 0.002
CLEAN = ("grammar_val_clean_vi", "grammar_val_clean_en")
COMPARED = ("val_vi", "val_en", *CLEAN, "grammar_val_err_vi", "grammar_val_err_en")
REQUIRED = ("byt5_decision_b_base.json", "byt5_decision_b_finetuned.json", "training_manifest.json",
            "prep_manifest.json", "finetune_byt5_config.json", "timing.json")


def read_zip(path: Path) -> dict[str, dict]:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        missing = [name for name in REQUIRED if name not in names]
        if missing:
            raise SystemExit(f"results.zip thiếu {missing}")
        return {name: json.loads(archive.read(name).decode("utf-8")) for name in REQUIRED}


def provenance(files: dict[str, dict], config: dict) -> dict:
    commit = files["prep_manifest.json"]["commit"]
    known = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, "HEAD"],
                           capture_output=True).returncode == 0
    manifest = files["training_manifest.json"]
    train, val = manifest["train_data"], manifest["val_data"]
    trained = {row["name"]: row["sha256"] for row in train["files"]}
    expected = config["data"]["sha256"]
    recipe, training = manifest["recipe"], config["training"]
    val_files = [DATA_ROOT / name for name in training["val"]]
    return {
        "commit": commit,
        "commit_in_history": known,
        "config_matches": files["finetune_byt5_config.json"] == config,
        "train_data_matches": trained.get("train_mix.jsonl") == expected["train_mix.jsonl"],
        "full_train_set": train["fraction"] is None and train["splits"] is None
        and manifest["args"].get("limit_train") is None
        and manifest["args"].get("max_source") is None and manifest["args"].get("max_target") is None
        and train["examples_before_filter"] == count_lines(DATA_ROOT / "data/v3/finetune/train_mix.jsonl"),
        "val_data_matches": [(row["name"], row["sha256"]) for row in val["files"]]
        == [(path.name, sha256(path)) for path in val_files]
        and val["records"] == sum(count_lines(path) for path in val_files)
        and manifest["args"].get("limit_val") is None,
        "recipe_matches": recipe["max_examples"] is None
        and recipe["effective_batch"] == training["batch_size"] * training["grad_accum"]
        and all(recipe[key] == training[key] for key in ("lr", "epochs", "seed", "precision", "eval_every",
                                                          "early_stopping_patience")),
        "base_revision": files["prep_manifest.json"]["model"]["revision"],
        "base_revision_matches": files["prep_manifest.json"]["model"]["revision"] == config["base_model"]["revision"],
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def count_lines(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def guarded(report: dict, name: str) -> dict:
    return report["slices"][name]["byt5_guarded"]


def clean_edits(report: dict) -> tuple[int, int]:
    # Số câu đúng bị sửa trên toàn grammar_val (gộp hai ngôn ngữ) và tổng số câu đúng
    rows = [guarded(report, name) for name in CLEAN]
    return sum(round(row["changed_rate"] * row["n"]) for row in rows), sum(row["n"] for row in rows)


def decide(base: dict, tuned: dict) -> dict:
    # CER có bảo vệ giảm trên lát cắt quyết định
    decision = base["summary"]["decision_slice"]
    (edits_before, n_before), (edits_after, n_after) = clean_edits(base), clean_edits(tuned)
    checks = {
        "decision_slice_cer_lower": guarded(tuned, decision)["cer"] < guarded(base, decision)["cer"],
        **{f"{name}_within_tolerance":
           round(guarded(tuned, name)["cer"] - guarded(base, name)["cer"], 6) <= VAL_TOLERANCE
           for name in ("val_vi", "val_en")},
        "grammar_val_clean_not_more_edits": edits_after * n_before <= edits_before * n_after,
    }
    rows = {name: {"base": guarded(base, name), "finetuned": guarded(tuned, name)} for name in (decision, *COMPARED)}
    return {"checks": checks, "adopted": all(checks.values()), "slices": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Nhận results.zip của notebook fine-tune ByT5 và áp quy tắc chấp nhận đã đăng ký trước')
    parser.add_argument("zip", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/v3/finetune_byt5_result.json")
    args = parser.parse_args(argv)

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    files = read_zip(args.zip)
    origin = provenance(files, config)
    if not all(value for key, value in origin.items() if key not in ("commit", "base_revision")):
        print(json.dumps(origin, indent=1), file=sys.stderr)
        raise SystemExit("results.zip không khớp cấu hình đã đăng ký")
    base, tuned = files["byt5_decision_b_base.json"], files["byt5_decision_b_finetuned.json"]
    before = json.loads(BEFORE.read_text(encoding="utf-8"))
    result = {
        "config": "results/v3/finetune_byt5_config.json",
        "before": "results/v3/byt5_decision_b.json",
        "provenance": origin,
        "base_reproduces_before": all(guarded(base, name) == guarded(before, name)
                                      for name in (before["summary"]["decision_slice"], *COMPARED)),
        "same_hardware_comparison": decide(base, tuned)["checks"],
        "timing_minutes": files["timing.json"],
        "selection": files["training_manifest.json"]["selection"],
        **decide(before, tuned),
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"adopted": result["adopted"], **result["checks"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
