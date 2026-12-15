"""Dự đoán tổng hợp qua bộ chấm và bảng phân tích."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analyze_v2 as av  # noqa: E402
import evaluate_v2 as ev  # noqa: E402
import runner_v2 as runner  # noqa: E402
from metrics import strip_vi_diacritics  # noqa: E402


TABLES = {
    "main_comparison", "numbers_terms", "diacritics", "edit_scores", "dsc_arms",
    "rq3b_learning_curve", "scan_results", "grammar_fingram", "hypothesis_results",
    "processing_sensitivity", "prespecified_analyses",
}
CRITERIA = {"C1_vi", "C1_en", "C2_vi", "C2_en", "C3", "C4", "C5", "C6", "C7"}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8", newline="\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def gold_rows(split: str, lang: str) -> list[dict]:
    companies = {"val": ("VAA", "VBB"), "test_v1": ("AAA", "BBB"),
                 "test_b": ("CCC", "DDD"), "scan": ("SAA", "SBB"),
                 "fingram_dev": ("FAA", "FBB"), "fingram_test": ("GAA", "GBB"),
                 "l1": ("LAA", "LBB")}[split]
    targets = (("Doanh thu thuần đạt 1.250 tỷ đồng", "Tổng tài sản năm 2024") if lang == "vi"
               else ("Net revenue reached 1,250 billion", "Total assets in 2024"))
    broken = ("Doanh thu thuàn đạt 1.250 tỷ đồng" if lang == "vi"
              else "Net revenue reached 1,250 bi11ion")
    noises = ("light", "heavy") if split in ("val", "test_v1", "test_b") else ("gram",)
    rows = []
    for company in companies:
        for noise in noises:
            for index, target in enumerate(targets):
                row = {"id": f"{company}_{lang}_{index}_{noise}", "lang": lang,
                       "doc_id": f"{company}_2024_REPORT_{lang.upper()}",
                       "source": broken if index == 0 else target, "target": target}
                if split == "scan":
                    row["ocr"] = row.pop("source")
                elif split.startswith("fingram"):
                    row["references"] = [row.pop("target")]
                else:
                    row["noise"] = noise
                if split == "l1":
                    row["target"] = row["source"]
                rows.append(row)
    return rows


def synthetic_output(run: str, row: dict, gold: dict) -> str:
    target = gold.get("target", gold.get("references", [None])[0])
    if run.startswith("llm-0.8-"):
        return row["source"]
    if run.startswith("lite-s2s-b-") and "LAA_" in row["id"]:
        return row["source"] + " x"
    if run.startswith("a1-s"):
        seed = int(run.rsplit("-s", 1)[1])
        return target.replace("thuần", "x" * seed)
    return target


def test_g7_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     capsys: pytest.CaptureFixture) -> None:
    gold_dir, metrics_dir = tmp_path / "gold", tmp_path / "metrics"
    summary, access_log = tmp_path / "summary.csv", tmp_path / "test_access.log"
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "locked_test_hashes", lambda: {})
    monkeypatch.setattr(ev, "GOLD_SPLITS", dict(ev.GOLD_SPLITS))
    monkeypatch.setattr(av, "make_figures", lambda *_: None)
    protocol = {"protocol_sha256": "1" * 64, "protocol_commit": "2" * 40}
    monkeypatch.setattr(ev, "check_protocol", lambda _: protocol)
    original_reader = ev.read_jsonl
    original_log = ev.provenance.log_test_access

    def read_temp_gold(path: Path) -> list[dict]:
        assert path.resolve().is_relative_to(tmp_path.resolve())
        return original_reader(path)

    def log_temp_access(event: dict, path: Path | None = None) -> None:
        assert path == access_log
        original_log(event, path)

    monkeypatch.setattr(ev, "read_jsonl", read_temp_gold)
    monkeypatch.setattr(ev.provenance, "log_test_access", log_temp_access)
    names = {"val": "val_{lang}", "test_v1": "{lang}_test", "test_b": "testB_{lang}",
             "scan": "scan_eval_{lang}", "fingram_dev": "fingram_dev_{lang}",
             "fingram_test": "fingram_test_{lang}", "l1": "l1_{lang}"}
    paths, gold_by_id = {}, {}
    for split, name in names.items():
        for lang in ("vi", "en"):
            path = gold_dir / (name.format(lang=lang) + ".jsonl")
            rows = gold_rows(split, lang)
            write_jsonl(path, rows)
            paths[split, lang] = path
            gold_by_id[split, lang] = {row["id"]: row for row in rows}

    eval_dir = tmp_path / "eval"
    stems = {"val": "val", "test_v1": "test", "test_b": "test_b", "scan": "scan",
             "fingram_dev": "fingram_dev", "fingram_test": "fingram_test", "l1": "l1",
             "rq3b": "rq3b_test"}
    for (split, lang), path in paths.items():
        records = []
        for row in read_jsonl(path):
            row = dict(row)
            if split == "scan":
                row.update(source=row["ocr"], noise="scan")
            elif split.startswith("fingram"):
                row["noise"] = "gram"
            if split not in ("val", "fingram_dev"):
                row = {key: row[key] for key in ("id", "lang", "source", "noise", "doc_id")}
            records.append(row)
        write_jsonl(eval_dir / f"{lang}_{stems[split]}.jsonl", records)
    write_jsonl(eval_dir / "val.jsonl", [row for lang in ("vi", "en")
                                        for row in read_jsonl(eval_dir / f"{lang}_val.jsonl")])
    predictions: dict[str, list[Path]] = {}

    def emit(run: str, splits: tuple[str, ...], producer: str,
             data_dir: Path = eval_dir, langs: tuple[str, ...] = ("vi", "en")) -> None:
        for split in splits:
            for lang in langs:
                data_path = data_dir / f"{lang}_{stems[split]}.jsonl"
                tag = runner.dataset_tag(data_path)
                grouped = runner.group_by_lang(read_jsonl(data_path), lang, tag)
                for (record_lang, _), records in grouped.items():
                    rows = [{"id": row["id"], "source": row["source"],
                             "prediction": synthetic_output(
                                 run, row, gold_by_id[split, record_lang][row["id"]])}
                            for row in records]
                    system = runner.system_tag(run, tag)
                    out = tmp_path / producer / "predictions"
                    write_jsonl(out / "by_lang" / f"{system}_{record_lang}.jsonl", rows)
                    cell_paths = runner.write_cell_views(rows, records, out, system, record_lang)
                    assert cell_paths, (run, data_path)
                    predictions.setdefault(split, []).extend(cell_paths)

    pass1 = ("val", "test_v1", "test_b", "scan")
    for family in ("s2s-b", "llm-0.8"):
        for seed in (1, 2, 3):
            emit(f"{family}-s{seed}", pass1, "main")
    for arm in ("a1", "a2"):
        for seed in range(1, 7):
            emit(f"{arm}-s{seed}", pass1, "main")
    for run in ("a0-s1", "a1-pm-s1"):
        emit(run, pass1, "main")
    emit("gr-s2s-s1", (*pass1, "fingram_dev", "fingram_test", "l1"), "main")
    emit("gr-llm-s1", ("fingram_dev", "fingram_test"), "main")
    for family in ("s2s-b", "llm-0.8"):
        for seed in (1, 2, 3):
            emit(f"lite-{family}-s{seed}", ("l1",), "replica")
    for lr in ("1e-5", "3e-5", "1e-4"):
        emit(f"mbart-50-lr{lr}", ("val",), "replica")

    dia_dir = tmp_path / "dia_eval"

    def dia_rows(splits: tuple[str, ...]) -> list[dict]:
        return [{"id": row["id"].rsplit("_", 1)[0], "lang": "vi",
                 "doc_id": row["doc_id"], "noise": "dia",
                 "source": strip_vi_diacritics(row["target"]), "target": row["target"]}
                for split in splits for row in read_jsonl(paths[split, "vi"])
                if row["noise"] == "light"]

    val, test = dia_rows(("val",)), dia_rows(("test_v1", "test_b"))
    write_jsonl(dia_dir / "vi_val.jsonl", val)
    write_jsonl(dia_dir / "vi_rq3b_test.jsonl", test)
    rq3b_gold = gold_dir / "rq3b_vi.jsonl"
    write_jsonl(rq3b_gold, test)
    paths["rq3b", "vi"] = rq3b_gold
    gold_by_id["rq3b", "vi"] = {row["id"]: row for row in test}
    gold_by_id["val", "vi"].update({row["id"]: row for row in val})
    for suffix in ("0.25m-lr1e-4", "0.25m-lr2e-4", "0.25m-lr4e-4", "0.5m", "1m"):
        emit(f"rq3b-byt5-small-{suffix}", ("val", "rq3b"), "replica", dia_dir, ("vi",))

    all_names = {path.name for files in predictions.values() for path in files}
    assert {"s2s-b-s3-test_vi_heavy.jsonl", "llm-0.8-s2-test-b_en_light.jsonl",
            "lite-s2s-b-s3-l1_vi_gram.jsonl", "a1-s6-test_vi_heavy.jsonl",
            "gr-s2s-s1-fingram-test_en_gram.jsonl", "s2s-b-s1-scan_vi_scan.jsonl",
            "mbart-50-lr1e-5-val_en_light.jsonl",
            "rq3b-byt5-small-0.25m-lr2e-4-rq3b-test_vi_dia.jsonl",
            "rq3b-byt5-small-0.5m-rq3b-test_vi_dia.jsonl"} <= all_names
    terms = tmp_path / "terms.csv"
    terms.write_text("term,lang,group\nthuần,vi,tài chính\nrevenue,en,finance\n",
                     encoding="utf-8", newline="\n")
    # Val RQ3b có gold khác; cùng split val nhưng phải chấm bằng file gold riêng.
    for split, files in predictions.items():
        groups = [files]
        if split == "val":
            groups = [[p for p in files if "_dia" not in p.stem],
                      [p for p in files if "_dia" in p.stem]]
        for files in groups:
            if not files:
                continue
            template = str(gold_dir / (names[split] + ".jsonl")) if split in names else str(
                gold_dir / "rq3b_{lang}.jsonl")
            if split == "val" and files[0].stem.endswith("_dia"):
                template = str(dia_dir / "vi_val.jsonl")
            args = ["--split", split, "--pred", *(str(p) for p in files),
                    "--gold", template, "--terms", str(terms), "--variants",
                    "raw", "guard", "raw_notrim", "guard_notrim",
                    "--metrics_dir", str(metrics_dir), "--summary", str(summary),
                    "--access_log", str(access_log)]
            if ev.GOLD_SPLITS[split].is_test:
                args.append("--official_test")
            assert ev.main(args) == 0, capsys.readouterr().err

    records = [json.loads(p.read_text(encoding="utf-8")) for p in metrics_dir.glob("*.json")]
    assert len(records) == sum(len(files) for files in predictions.values())
    assert len(read_csv(summary)) == 5 * len(records)
    for record in records:
        assert record["gold_sha256"] == ev.provenance.file_hash(Path(record["gold_file"]))
        assert record["pred_sha256"] == ev.provenance.file_hash(Path(record["pred_file"]))
        if record["official_test"]:
            assert record["protocol_sha256"] == protocol["protocol_sha256"]
        for block in record["variants"].values():
            docs = block["documents"]
            assert sum(row["n_lines"] for row in docs.values()) == record["n_lines"]
            assert all({"company", "errors", "errors_src", "target_chars", "lines_changed",
                        "num_n", "num_ok_src", "term_n", "term_ok_src"} <= row.keys()
                       for row in docs.values())
    l1_record = next(r for r in records if r["system"] == "lite-s2s-b-s1-l1" and r["lang"] == "vi")
    assert l1_record["variants"]["raw"]["n_changed"] == 0
    assert sum(row["lines_changed"] for row in l1_record["variants"]["raw"]["documents"].values()) > 0
    assert {event["split"] for event in read_jsonl(access_log)} == {
        "test_v1", "test_b", "scan", "fingram_test", "l1", "rq3b"}

    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in metrics_dir.glob("*.json")}
    out = tmp_path / "analysis"
    assert av.main(["--metrics_dir", str(metrics_dir), "--out", str(out)]) == 0
    result = json.loads((out / "hypotheses.json").read_text(encoding="utf-8"))
    assert not result["warnings"]
    assert result["selection"]["system"] == "S2S-B"
    assert result["selection"]["application_seed"] == 2
    tests = {t["id"]: t for t in result["hypotheses"] if t["family"] != "C"}
    assert set(tests) == {*(f"H{i}" for i in range(1, 10)), "D1", "G1", "G2", "G3"}
    for hid in [*(f"H{i}" for i in range(1, 10)), "D1"]:
        assert tests[hid]["p"] is not None, tests[hid]
        assert tests[hid]["decision"] != "not tested"
    assert tests["H1"]["n_clusters"] == 4
    assert tests["H8"]["cluster"] == "company"
    assert tests["H8"]["n_clusters"] == 4
    assert len(tests["H5"]["seed_effects"]) == 9
    assert tests["D1"]["n_pairs"] == 6
    for hid in ("G1", "G2", "G3"):
        assert tests[hid]["decision"] == "not tested"
        assert "Frozen GRAM" in tests[hid]["reason"]
    for system in ("S2S-B", "LLM-0.8"):
        criteria = {t["id"]: t for t in result["hypotheses"]
                    if t["family"] == "C" and t["systems"][0] == system + "+G"}
        assert set(criteria) == CRITERIA
        assert all(t["decision"] in ("pass", "fail") for t in criteria.values()), criteria
        assert criteria["C6"]["n_clusters"] == 2
    for name in TABLES:
        assert (out / f"{name}.md").is_file()
        rows = read_csv(out / f"{name}.csv")
        assert rows
        for row in rows:
            if row.get("status") == "not available":
                assert row.get("notes") or row.get("reason"), (name, row)
    diagnostics = read_csv(out / "prespecified_analyses.csv")
    assert {row["analysis"] for row in diagnostics} == {
        "Template sensitivity", "Four-level normalization sensitivity",
        "Risk-coverage and AURC with/without OCR confidence", "Guard component ablations on val",
        "GR-S2S application replacement"}
    assert all(row["status"] == "not available" for row in read_csv(out / "grammar_fingram.csv"))
    curve = read_csv(out / "rq3b_learning_curve.csv")
    assert {row["training_syllables"] for row in curve
            if row["system"].startswith("RQ3B-") and row["status"] == "available"} == {
        "250000", "500000", "1000000"}
    assert all("RQ3B-TEST" not in row["system"] for row in curve)
    for name in ("scan_results", "diacritics", "main_comparison"):
        assert any(row["status"] == "available" and row["system"] == "S2S-B"
                   for row in read_csv(out / f"{name}.csv"))
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in metrics_dir.glob("*.json")}

    for record in records:
        system = av.system_identity(record["system"], record["split"])[0]
        if system in ("LLM-0.8", "A0", "A1", "A1-PM", "A2"):
            (metrics_dir / f"{record['run']}.json").unlink()
    missing_out = tmp_path / "missing_analysis"
    missing = av.analyze(metrics_dir, missing_out)
    assert "Missing system: LLM-0.8" in missing["warnings"]
    missing_h = {t["id"]: t for t in missing["hypotheses"] if t["family"] == "H"}
    assert missing_h["H1"]["p"] is not None
    for hid in ("H3", "H4", "H5", "H6", "H7", "H8", "H9"):
        assert missing_h[hid]["decision"] == "not tested"
        assert missing_h[hid]["reason"]
    for test in missing["hypotheses"]:
        if test["decision"] == "not tested":
            assert test["reason"]
    dsc = read_csv(missing_out / "dsc_arms.csv")
    assert all(row["status"] == "not available" and row["notes"] for row in dsc)
    for name in TABLES:
        assert (missing_out / f"{name}.csv").is_file()
        assert (missing_out / f"{name}.md").is_file()
