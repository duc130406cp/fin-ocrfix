"""Bộ đo L1: lọc nguồn lỗi, dựng dòng xác định và đăng ký test niêm phong."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evaluate_v2 as ev  # noqa: E402
import l1_build as l1  # noqa: E402


def fingram_rows(lang: str) -> list[dict]:
    rows = [{"id": f"{lang}_{index}", "lang": lang, "doc_id": f"ABC_2024_BCTN_{lang.upper()}",
             "source": f"Câu lỗi {index}.", "references": [f"Câu sửa {index}."],
             "types": ["word_order"], "origin": origin}
            for index, origin in enumerate(("llm", "natural", "llm_fill", "rule", "correct"))]
    rows[2]["source"] = "Dòng lỗi một.\r\n\n  Dòng lỗi hai.  "
    rows[4].update(types=[], references=[rows[4]["source"]])
    rows += [{**rows[0], "id": f"{lang}_correct_llm", "types": []},
             {**rows[1], "id": f"{lang}_identity", "references": [rows[1]["source"]]}]
    return rows


@pytest.fixture
def fingram(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    for lang in l1.LANGS:
        l1.write_jsonl(data / f"fingram_test_{lang}.jsonl", fingram_rows(lang))
    return data


def test_build_filters_splits_and_preserves_source(fingram: Path, tmp_path: Path) -> None:
    out = tmp_path / "l1"
    meta = l1.build_l1(fingram, out)
    for lang in l1.LANGS:
        rows = l1.read_jsonl(out / f"l1_{lang}.jsonl")
        assert [r["id"] for r in rows] == [f"{lang}_0", f"{lang}_1",
                                          f"{lang}_2_l1", f"{lang}_2_l3"]
        assert {r["origin"] for r in rows} == set(l1.L1_ORIGINS)
        assert all(r["source"] == r["target"] and r["noise"] == "gram" for r in rows)
        assert rows[2]["source"] == "Dòng lỗi một."
        assert rows[3]["source"] == "  Dòng lỗi hai.  "
        assert rows[3]["fingram_id"] == f"{lang}_2"
        assert all(r["company"] == "ABC" and r["lang"] == lang for r in rows)
        assert meta["counts"][lang] == {
            "sentences": 3, "origins": {"llm": 1, "llm_fill": 1, "natural": 1},
            "total": 4, "documents": 1, "companies": 1}
        assert meta["inputs"][f"fingram_test_{lang}.jsonl"] == l1.file_sha256(
            fingram / f"fingram_test_{lang}.jsonl")
        assert meta["files"][f"l1_{lang}.jsonl"] == l1.file_sha256(out / f"l1_{lang}.jsonl")
    assert json.loads((out / "l1_meta.json").read_text(encoding="utf-8")) == meta
    assert {p.name for p in out.iterdir()} == {"l1_vi.jsonl", "l1_en.jsonl", "l1_meta.json"}


def test_builder_deterministic_and_cli(fingram: Path, tmp_path: Path) -> None:
    out = tmp_path / "l1"
    inputs = {p.name: p.read_bytes() for p in fingram.iterdir()}
    args = ["build", "--data_dir", str(fingram), "--out_dir", str(out)]
    assert l1.main(args) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert l1.main(args) == 0
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert {p.name: p.read_bytes() for p in fingram.iterdir()} == inputs
    for path in fingram.iterdir():
        l1.write_jsonl(path, list(reversed(l1.read_jsonl(path))))
    again = tmp_path / "again"
    l1.build_l1(fingram, again)
    for lang in l1.LANGS:
        assert (again / f"l1_{lang}.jsonl").read_bytes() == before[f"l1_{lang}.jsonl"]


def test_l1_registered_as_sealed_test(fingram: Path, tmp_path: Path,
                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    out = tmp_path / "data" / "v2"
    l1.build_l1(fingram, out)
    split = ev.GOLD_SPLITS["l1"]
    assert split.is_test and split.reader is ev.read_ocr_gold
    for lang in l1.LANGS:
        gold = out / f"l1_{lang}.jsonl"
        assert split.gold_path(lang) == gold
        assert ev.is_test_gold(gold)
        rows = split.reader(gold, lang, "gram")
        assert len(rows) == 4 and all(r.source == r.target for r in rows)
        assert {ev.company_of(r.doc_id) for r in rows} == {"ABC"}
        with pytest.raises(ev.EvaluationError, match="--official_test"):
            ev.require_access(split, {lang: gold}, False)
        ev.require_access(split, {lang: gold}, True)
        copied = tmp_path / f"renamed_{lang}.jsonl"
        copied.write_bytes(gold.read_bytes().replace(b"\n", b"\r\n"))
        assert ev.is_test_gold(copied)
