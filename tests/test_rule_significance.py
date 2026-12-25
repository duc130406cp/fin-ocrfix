from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import analyze_v2 as av
from fin2 import rule_significance as rs
from test_analyze_v2 import dump, score_record


def write_scores(tmp_path: Path, rule_errors: int | None) -> tuple[Path, Path]:
    main, rule = tmp_path / "main", tmp_path / "rule"
    for split in av.TEST_SPLITS:
        for lang, noise in av.CELLS:
            for seed in (1, 2, 3):
                record = score_record("S2S-B", seed, split, lang, noise)
                dump(main / (record["run"] + ".json"), record)
            record = score_record("RULE", 1, split, lang, noise)
            for block in record["variants"].values():
                for doc in block["documents"].values():
                    if rule_errors is not None:
                        doc["errors"] = rule_errors
                    elif "diac" in doc:
                        doc["diac"] = 60
            dump(rule / (record["run"] + ".json"), record)
    return main, rule


def test_byt5_below_rule_is_rejected_with_holm(tmp_path: Path) -> None:
    tests = rs.run(rs.load(*write_scores(tmp_path, None)))
    assert [t["id"] for t in tests] == ["R1", "R2", "R3", "R4", "R5"]
    for t in tests:
        assert t["n_clusters"] == 12
        assert t["effect_pp"] < 0
        assert t["p_holm"] >= t["p"]
        assert t["decision"] == "reject H0"
        assert t["robust_across_seeds"]
        assert t["p"] == pytest.approx(2.0 ** -12)
        assert t["p_holm"] == pytest.approx(5 * 2.0 ** -12)


def test_equal_systems_are_not_rejected(tmp_path: Path) -> None:
    tests = rs.run(rs.load(*write_scores(tmp_path, 200)))
    r1 = next(t for t in tests if t["id"] == "R1")
    assert r1["effect_pp"] == pytest.approx(0)
    assert r1["decision"] == "not rejected"


def test_byt5_files_in_rule_folder_are_ignored(tmp_path: Path) -> None:
    main, rule = write_scores(tmp_path, None)
    before = rs.run(rs.load(main, rule))
    for path in main.glob("s2s-b-s3-*.json"):
        text = path.read_text(encoding="utf-8").replace('"errors": 200', '"errors": 900')
        (rule / path.name).write_text(text, encoding="utf-8")
    assert rs.run(rs.load(main, rule)) == before
