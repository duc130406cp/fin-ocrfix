from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import demo
import metrics
import provenance
import r1_qa_and_stats as qa
import run_llm
from analyze_extended import cluster_interval
from correction_policy import review_correction


@pytest.mark.parametrize(
    "source,prediction,target,restored,broken,remaining,sequence",
    [
        ("2024", "2024 2024", "2024", False, False, False, False),
        ("2023 2024", "2024 2023", "2023 2024", False, False, False, False),
        ("2O24 15", "2024 15", "2024 15", True, False, False, True),
        ("2O24 15", "2024 16", "2024 15", False, True, True, False),
        ("2O24 1O", "2024 1O", "2024 10", False, False, True, False),
        ("2O24", "2O24", "2024", False, False, True, False),
    ],
)
def test_number_diagnostics_match_official_set_metric(
    source, prediction, target, restored, broken, remaining, sequence
):
    stats = demo.line_stats(source, prediction, target)
    official = metrics.number_preservation([prediction], [source], [target], [True])
    assert stats["number_set_match"] == bool(official["rate"])
    assert stats["numbers_restored"] == restored
    assert stats["broken_valid_numbers"] == broken
    assert stats["numbers_remaining_wrong"] == remaining
    assert stats["number_sequence_match"] == sequence


def test_no_target_does_not_assign_correctness():
    stats = demo.line_stats("2O24", "2024")
    assert stats["numbers_changed"]
    assert stats["number_set_match"] is None
    assert stats["broken_valid_numbers"] is None


def test_postqa_manifest_matches_frozen_data_and_consensus():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data/dataset.postqa.json").read_text(encoding="utf-8"))
    for relative, expected_hash in manifest["files_sha256_lf"].items():
        assert provenance.file_hash(root / relative) == expected_hash, relative


def test_kappa_degenerate_and_nonconstant_agreement():
    assert qa.cohen_kappa([False] * 10, [False] * 10) is None
    assert qa.cohen_kappa([True] * 10, [True] * 10) is None
    assert qa.cohen_kappa([True, False], [True, False]) == 1
    assert qa.cohen_kappa([True, False], [False, True]) == -1


@pytest.mark.parametrize(
    "source,prediction,accepted",
    [
        ("Doanh thu thuan", "Doanh thu thuần", True),
        ("2024", "2025", False),
        ("2O24", "2024", False),
        ("", "Cash comprises cash balances", False),
        ("Doanh thu", "", False),
        ("Revenue grew", "Revenue grew " * 20, False),
    ],
)
def test_conservative_policy_uses_only_available_input(source, prediction, accepted):
    decision = review_correction(source, prediction)
    assert decision.accepted == accepted
    assert decision.text == metrics.normalize_text(prediction if accepted else source)


def test_cluster_resampling_keeps_pairs_and_corpus_weighting():
    delta, low, high = cluster_interval(
        np.array([1, 3]), np.array([0, 0]), np.array([10, 30]), ["A", "B"], 1000, 42
    )
    assert (delta, low, high) == (10, 10, 10)
    assert cluster_interval(
        np.array([1, 3]), np.array([1, 3]), np.array([10, 30]), ["A", "B"], 1000, 42
    ) == (0, 0, 0)


def test_lf_hash_and_resume_config_guard(tmp_path):
    data = tmp_path / "input.jsonl"
    data.write_bytes(b"one\r\ntwo\r\n")
    first = provenance.file_hash(data)
    data.write_bytes(b"one\ntwo\n")
    assert provenance.file_hash(data) == first
    group = [{"id": "a", "source": "text"}]
    existing = {"a": {"id": "a", "source": "text", "prediction": "text"}}
    current = {"run_fingerprint": "same"}
    provenance.validate_resume(existing, group, current, current)
    with pytest.raises(ValueError):
        provenance.validate_resume(existing, group, {"run_fingerprint": "changed"}, current)
    with pytest.raises(ValueError):
        provenance.validate_resume(existing, group, {}, current)


def test_llm_resume_rejects_changed_prompt_and_keeps_cumulative_diagnostics(tmp_path):
    data = tmp_path / "vi_test.jsonl"
    data.write_text(
        json.dumps({"id": "a", "lang": "vi", "noise": "light", "source": "Corrected line: text"})
        + "\n"
    )
    prompt = tmp_path / "vi_basic.txt"
    prompt.write_text("OCR: {source}")
    argv = [
        "--data",
        str(data),
        "--prompt",
        str(prompt),
        "--out_dir",
        str(tmp_path / "pred"),
        "--log_dir",
        str(tmp_path / "logs"),
        "--dry_run",
    ]
    run_llm.main(argv)
    meta_path = tmp_path / "logs/qwen3.5-2b-basic_vi_light.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["format_error_count"] = 0
    meta["format_error_rate"] = 0.0
    meta_path.write_text(json.dumps(meta))
    run_llm.main(argv)
    assert json.loads(meta_path.read_text())["format_error_count"] == 1
    prompt.write_text("Changed instructions: {source}")
    with pytest.raises(ValueError):
        run_llm.main(argv)


def test_duplicate_resume_ids_are_rejected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    row = json.dumps({"id": "a", "source": "original", "prediction": "corrected"})
    path.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate resume ID"):
        provenance.load_predictions(path)
