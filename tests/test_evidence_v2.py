"""Evidence dùng dữ liệu giả nhỏ, không truy cập gold test của kho mã."""

import dataclasses
import difflib
import hashlib
import json
import math
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evaluate_v2 as ev
import evidence_v2 as evidence
import gec_eval as ge
import select_v2 as select


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    return path


def score_row(rid, text, probability):
    return {"id": rid, "text": text, "char_end": list(range(1, len(text) + 1)),
            "logprobs": [math.log(probability)] * len(text)}


class TinyAnnotator:
    def parse(self, text, tokenise=True):
        return text.split()

    def annotate(self, source, corrected):
        return [SimpleNamespace(o_start=a, o_end=b, c_str=" ".join(corrected[c:d]),
                                type="R:OTHER")
                for tag, a, b, c, d in difflib.SequenceMatcher(
                    None, source, corrected, autojunk=False).get_opcodes() if tag != "equal"]


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "V1_LOCK", tmp_path / "data/dataset.lock.json")
    monkeypatch.setattr(ev, "V2_LOCK", tmp_path / "data/v2/dataset_v2.lock.json")
    monkeypatch.setattr(ge, "load_errant", TinyAnnotator)
    collected = tmp_path / "collected"
    selections = write_json(tmp_path / "selections_v2.json", {
        "main": {"system": "LLM-0.8"}, "application_seed": {"seed": 1},
        "application": {"status": "computed", "system": "S2S-B", "seed": 2},
        "systems": {"S2S-B": {lang: {
            "status": "computed",
            "postprocess_config": dataclasses.asdict(evidence.PostprocessConfig()),
            "guard_config": {key: getattr(evidence.review.DEFAULT_CONFIG, key)
                             for key in ("theta_sim", "theta_len", "k_abs", "k_rel")},
        } for lang in ("vi", "en")}},
    })
    baseline_dir = tmp_path / "results/v2/grammar_baselines/dev/predictions"
    for lang in ("vi", "en"):
        source, target, clean, alarm = (("thu nhap tang .", "thu nhập tang .",
                                        "doanh thu tang .", "doanh thu giam .") if lang == "vi"
                                       else ("net revenve rose .", "net revenue rose .",
                                             "net income rose .", "net income fell ."))
        gold = [{"id": "error", "lang": lang, "source": source, "references": [target]},
                {"id": "clean", "lang": lang, "source": clean, "references": [clean]}]
        write_jsonl(tmp_path / f"data/v2/fingram_dev_{lang}.jsonl", gold)
        write_jsonl(collected / f"fingram_dev/gr-s2s-s1-fingram-dev_{lang}_gram.jsonl",
                    [{"id": "clean", "prediction": alarm}, {"id": "error", "prediction": target}])
        write_jsonl(collected / f"artifacts/gr-s2s-s1/val/logs/gr-s2s-s1-fingram-dev_{lang}.scores.jsonl",
                    [score_row("error", target, 0.8), score_row("clean", alarm, 0.4)])
        for system, language in evidence.BASELINES:
            if lang == language:
                write_jsonl(baseline_dir / f"{system.lower()}-fingram-dev_{lang}_gram.jsonl",
                            [{"id": r["id"], "prediction": r["references"][0]} for r in gold])
        rows, scores = [], []
        examples = [("thuan", "thuần", "thuần", 0.9, 20),
                    ("toan", "toàn", "toan", 0.8, 20),
                    ("2O24", "2024", "2024", 0.99, 20),
                    ("phong", "phòng", "phòng", 0.99, None),
                    ("thanh", "thành", "thành", 0.99, 95)]
        for noise in ("light", "heavy"):
            predictions = []
            for index, (source, pred, target, probability, ocr) in enumerate(examples):
                rid = f"{lang}-{noise}-{index}"
                row = {"id": rid, "lang": lang, "noise": noise, "doc_id": f"D-{lang}",
                       "source": source, "target": target, "split": "test"}
                if ocr is not None:
                    row["words"] = [{"text": source, "conf": ocr}]
                rows.append(row)
                predictions.append({"id": rid, "source": source, "prediction": pred})
                scores.append(score_row(rid, pred, probability))
            write_jsonl(collected / f"val/s2s-b-s2-val_{lang}_{noise}.jsonl", predictions[::-1])
        write_jsonl(tmp_path / f"data/v2/val_{lang}.jsonl", rows)
        write_jsonl(collected / f"artifacts/s2s-b-s2/val/logs/lite-s2s-b-s2-val_{lang}.scores.jsonl",
                    scores[::-1])
    write_jsonl(tmp_path / "data/v2/val_ocr_features.jsonl", [
        {"id": f"{lang}-{noise}-3", "ocr_match": False}
        for lang in ("vi", "en") for noise in ("light", "heavy")])
    return SimpleNamespace(root=tmp_path, collected=collected, selections=selections,
                           baselines=baseline_dir)


def build(inputs):
    return evidence.build_evidence(inputs.collected, inputs.selections,
                                   gram_thresholds=(0.0, 0.5, 0.9), taus=(0.5, 0.85, 0.95))


def test_builds_all_parts_and_select_consumes_them(inputs):
    result = build(inputs)
    assert set(result) == {"rq6", "grammar", "baseline_dev"}
    assert {(r["system"], r["lang"]) for r in result["baseline_dev"]} == set(evidence.BASELINES)
    assert all(r["f05"] == 1.0 and r["zero_shot"] for r in result["baseline_dev"])
    assert all(r["split"] == "fingram_dev" for r in result["baseline_dev"] + result["grammar"])
    for row in result["grammar"]:
        expected = {0.0: (1, 1, 0, 1), 0.5: (1, 0, 0, 0), 0.9: (0, 0, 1, 0)}[row["threshold"]]
        assert tuple(row[k] for k in ("tp", "fp", "fn", "false_alarms")) == expected
        assert row["correct_sentences"] == 1
    assert select.select_grammar(result["grammar"])["threshold"] == 0.5
    assert select.select_baselines(result["baseline_dev"])["status"] == "computed"
    assert select.select_tau(result["rq6"], "S2S-B", 2)["status"] == "not_computable"


def test_rq6_counts_edits_by_document_and_selected_application(inputs, capsys):
    rows = build(inputs)["rq6"]
    for row in rows:
        assert (row["system"], row["seed"], row["split"]) == ("S2S-B", 2, "val")
        successes, trials = {0.5: (2, 4), 0.85: (2, 2), 0.95: (0, 0)}[row["tau"]]
        assert row["documents"] == ({f"D-{lang}": {"successes": successes, "trials": trials}
                                      for lang in ("vi", "en")} if trials else {})
    assert "thiếu độ tin cậy OCR" in capsys.readouterr().err


def test_replicas_are_deduplicated_and_other_seeds_ignored(inputs):
    for path in list(inputs.collected.glob("val/*.jsonl")):
        replica = inputs.collected / "artifacts/s2s-b-s2/val/predictions" / path.name
        replica.parent.mkdir(parents=True, exist_ok=True)
        replica.write_bytes(path.read_bytes())
    write_jsonl(inputs.collected / "val/s2s-b-s1-val_vi_light.jsonl", [{"id": "wrong"}])
    write_jsonl(inputs.collected / "fingram_dev/gr-s2s-s2-fingram-dev_vi_gram.jsonl",
                [{"id": "wrong"}])
    result = build(inputs)
    assert len(result["rq6"]) == 3 and len(result["grammar"]) == 6


@pytest.mark.parametrize("directory", ["val", "artifacts/gr-s2s-s1/val/predictions"])
def test_finds_grammar_predictions_in_collector_layouts(inputs, directory):
    for path in list((inputs.collected / "fingram_dev").glob("*.jsonl")):
        destination = inputs.collected / directory / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)
    assert len(build(inputs)["grammar"]) == 6


@pytest.mark.parametrize("part", ["baseline_dev", "grammar", "rq6"])
def test_missing_part_does_not_discard_other_parts(inputs, capsys, part):
    path = {"baseline_dev": inputs.baselines / "zs-coedit-large-fingram-dev_en_gram.jsonl",
            "grammar": (inputs.collected / "artifacts/gr-s2s-s1/val/logs"
                        / "gr-s2s-s1-fingram-dev_vi.scores.jsonl"),
            "rq6": inputs.selections}[part]
    if part == "baseline_dev":
        for baseline in inputs.baselines.glob("*.jsonl"):
            baseline.unlink()
    else:
        path.unlink()
    result = build(inputs)
    assert result[part] == []
    assert all(value for key, value in result.items() if key != part)
    assert f"Cảnh báo: {part}" in capsys.readouterr().err


def test_conflicting_replica_is_fatal(inputs):
    write_jsonl(inputs.collected / "artifacts/another/val/s2s-b-s2-val_vi_light.jsonl",
                [{"id": "different", "prediction": "different"}])
    with pytest.raises(ValueError, match="nhiều bản khác nhau"):
        build(inputs)


@pytest.mark.parametrize("kind", ["duplicate", "missing", "extra", "source"])
def test_prediction_alignment_is_strict(inputs, kind):
    path = inputs.collected / "fingram_dev/gr-s2s-s1-fingram-dev_vi_gram.jsonl"
    rows = ge.read_jsonl(path)
    if kind == "duplicate":
        rows.append(rows[0])
    elif kind == "missing":
        rows.pop()
    elif kind == "extra":
        rows.append({"id": "extra", "prediction": "x"})
    else:
        rows[0]["source"] = "nguồn khác"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="trùng id|id dự đoán|source"):
        build(inputs)


def test_duplicate_score_ids_are_rejected(inputs):
    path = inputs.collected / "artifacts/s2s-b-s2/val/logs/lite-s2s-b-s2-val_vi.scores.jsonl"
    rows = ge.read_jsonl(path)
    write_jsonl(path, [*rows, rows[0]])
    with pytest.raises(ValueError, match="trùng id"):
        build(inputs)


def test_grammar_counts_corrections_instead_of_sentence_detection(inputs):
    pred = inputs.collected / "fingram_dev/gr-s2s-s1-fingram-dev_vi_gram.jsonl"
    scores = inputs.collected / "artifacts/gr-s2s-s1/val/logs/gr-s2s-s1-fingram-dev_vi.scores.jsonl"
    write_jsonl(pred, [{"id": "error", "prediction": "thu nhep tang ."},
                       {"id": "clean", "prediction": "doanh thu tang ."}])
    write_jsonl(scores, [score_row("error", "thu nhep tang .", 0.8),
                         score_row("clean", "doanh thu tang .", 0.8)])
    row = next(r for r in build(inputs)["grammar"] if r["lang"] == "vi" and r["threshold"] == 0.5)
    assert (row["tp"], row["fp"], row["fn"], row["false_alarms"]) == (0, 1, 1, 0)


def test_grammar_uses_edit_confidence_and_multiple_references(inputs):
    gold = inputs.root / "data/v2/fingram_dev_vi.jsonl"
    pred = inputs.collected / "fingram_dev/gr-s2s-s1-fingram-dev_vi_gram.jsonl"
    scores = inputs.collected / "artifacts/gr-s2s-s1/val/logs/gr-s2s-s1-fingram-dev_vi.scores.jsonl"
    source, target = "thu nhap va loi nhuan .", "thu nhập va lợi nhuan ."
    write_jsonl(gold, [{"id": "x", "lang": "vi", "source": source,
                       "references": ["thu nhập va loi nhuan .", target]}])
    write_jsonl(pred, [{"id": "x", "prediction": target}])
    score = score_row("x", target, 0.9)
    left = target.index("lợi")
    score["logprobs"][left:left + 3] = [math.log(0.4)] * 3
    write_jsonl(scores, [score])
    result = evidence.grammar_evidence(evidence.collected_files(inputs.collected), (0.5, 0.95))
    vi = [row for row in result if row["lang"] == "vi"]
    assert [(r["tp"], r["fp"], r["fn"]) for r in vi] == [(1, 0, 0), (0, 0, 1)]


def test_placeholder_score_alignment_for_grammar_and_rq6(inputs):
    source, target = "thu nhap 2024 .", "thu nhập 2024 ."
    gold = inputs.root / "data/v2/fingram_dev_vi.jsonl"
    pred = inputs.collected / "fingram_dev/gr-s2s-s1-fingram-dev_vi_gram.jsonl"
    scores = inputs.collected / "artifacts/gr-s2s-s1/val/logs/gr-s2s-s1-fingram-dev_vi.scores.jsonl"
    score = score_row("x", "thu nhập <N0> .", 0.8)
    write_jsonl(gold, [{"id": "x", "lang": "vi", "source": source, "references": [target]}])
    write_jsonl(pred, [{"id": "x", "prediction": target}])
    write_jsonl(scores, [score])
    result = evidence.grammar_evidence(evidence.collected_files(inputs.collected), (0.5, 0.9))
    assert [r["tp"] for r in result if r["lang"] == "vi"] == [1, 0]
    assert evidence.edit_scores(source, target, score) == [pytest.approx(0.8)]
    after_number = score_row("y", "<N0> thu nhập .", 0.8)
    assert evidence.edit_scores("2024 thu nhap .", "2024 thu nhập .", after_number) == [pytest.approx(0.8)]


def test_rq6_multiple_edits_in_a_line_and_exact_gold_match(inputs):
    for lang in ("vi", "en"):
        gold_path = inputs.root / f"data/v2/val_{lang}.jsonl"
        gold = ge.read_jsonl(gold_path)
        scores_path = inputs.collected / f"artifacts/s2s-b-s2/val/logs/lite-s2s-b-s2-val_{lang}.scores.jsonl"
        scores = ge.read_jsonl(scores_path)
        for noise in ("light", "heavy"):
            rid = f"{lang}-{noise}-0"
            row = next(r for r in gold if r["id"] == rid)
            row.update(source="thuan va toan", target="thuần va toan",
                       words=[{"text": word, "conf": 20} for word in "thuan va toan".split()])
            pred_path = inputs.collected / f"val/s2s-b-s2-val_{lang}_{noise}.jsonl"
            preds = ge.read_jsonl(pred_path)
            next(r for r in preds if r["id"] == rid).update(source=row["source"], prediction="thuần va toàn")
            write_jsonl(pred_path, preds)
            scores = [r for r in scores if r["id"] != rid]
            scores.append(score_row(rid, "thuần va toàn", 0.9))
        write_jsonl(gold_path, gold)
        write_jsonl(scores_path, scores)
    result = build(inputs)["rq6"]
    assert result[1]["documents"] == {f"D-{lang}": {"successes": 2, "trials": 4}
                                       for lang in ("vi", "en")}


def test_ocr_sidecar_accepts_w_and_respects_ocr_match(inputs):
    write_jsonl(inputs.root / "data/v2/val_ocr_features.jsonl", [
        {"id": "vi-light-3", "ocr_match": True, "words": [{"w": "phong", "conf": 20}]},
        {"id": "vi-heavy-0", "ocr_match": False, "words": [{"w": "thuan", "conf": 20}]},
    ])
    result = build(inputs)["rq6"]
    assert result[2]["documents"]["D-vi"] == {"successes": 1, "trials": 1}
    assert "D-en" not in result[2]["documents"]


def test_all_rows_without_usable_ocr_confidence_are_fatal(inputs):
    for lang in ("vi", "en"):
        path = inputs.root / f"data/v2/val_{lang}.jsonl"
        rows = ge.read_jsonl(path)
        for row in rows:
            row.pop("words", None)
        write_jsonl(path, rows)
    with pytest.raises(ValueError, match="không có dòng val nào"):
        build(inputs)


def test_saved_review_guard_is_forwarded(inputs, monkeypatch):
    selected = json.loads(inputs.selections.read_text(encoding="utf-8"))
    for choice in selected["systems"]["S2S-B"].values():
        choice["guard_config"]["theta_sim"] = 1.0
    write_json(inputs.selections, selected)
    original, configs = evidence.review.review_edits, []

    def review_edits(*args, **kwargs):
        configs.append(kwargs["config"])
        return original(*args, **kwargs)

    monkeypatch.setattr(evidence.review, "review_edits", review_edits)
    assert build(inputs)["rq6"]
    assert configs and all(config.theta_sim == 1.0 for config in configs)


def test_does_not_read_test_tree_or_by_lang(inputs, monkeypatch):
    for relative in ("test/fingram_test/gr-s2s-s1-fingram-dev_vi_gram.jsonl",
                     "artifacts/gr-s2s-s1/sealed/val/gr-s2s-s1-fingram-dev_vi_gram.jsonl",
                     "val/by_lang/s2s-b-s2-val_vi_light.jsonl"):
        path = inputs.collected / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("không được đọc", encoding="utf-8")
    original = ge.read_jsonl

    def read(path):
        assert not {"test", "sealed", "by_lang"} & set(Path(path).relative_to(inputs.root).parts)
        return original(path)

    monkeypatch.setattr(ge, "read_jsonl", read)
    assert all(build(inputs).values())


@pytest.mark.parametrize("destination", [
    "data/v2/fingram_dev_vi.jsonl",
    "collected/val/s2s-b-s2-val_vi_light.jsonl",
    "collected/artifacts/gr-s2s-s1/val/logs/gr-s2s-s1-fingram-dev_vi.scores.jsonl",
    "selections_v2.json",
])
def test_copied_test_gold_is_refused_before_json_loading(inputs, monkeypatch, destination):
    payload = b'{"id":"test-only","source":"gold secret","target":"gold secret"}\n'
    path = inputs.root / destination
    path.write_bytes(payload)
    write_json(ev.V2_LOCK, {"files": {"data/v2/testB_vi.jsonl": {
        "sha256": hashlib.sha256(payload).hexdigest()}}})
    original = ge.read_jsonl

    def read(candidate):
        assert Path(candidate) != path
        return original(candidate)

    monkeypatch.setattr(ge, "read_jsonl", read)
    with pytest.raises(ValueError, match="Từ chối đọc gold test"):
        build(inputs)


def test_registered_test_gold_mislabelled_as_val_is_refused(inputs, monkeypatch):
    splits = dict(ev.GOLD_SPLITS)
    splits["val"] = ev.GoldSplit("val", "data/v2/testB_{lang}.jsonl", False, ev.read_ocr_gold)
    monkeypatch.setattr(ev, "GOLD_SPLITS", splits)
    with pytest.raises(ValueError, match="Từ chối đọc gold test"):
        build(inputs)


def test_cli_writes_json_and_normalizes_grids(inputs, capsys):
    out = inputs.root / "out/evidence.json"
    assert evidence.main(["--collected", str(inputs.collected), "--selections", str(inputs.selections),
                          "--out", str(out), "--gram_thresholds", "0.9", "0.5", "0.5",
                          "--taus", "0.95", "0.85"]) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [row["tau"] for row in saved["rq6"]] == [0.85, 0.95]
    assert [row["threshold"] for row in saved["grammar"]] == [0.5, 0.9, 0.5, 0.9]
    assert "Đã ghi evidence" in capsys.readouterr().out
    assert b"\r\n" not in out.read_bytes()


def test_cli_all_missing_writes_empty_lists(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "V1_LOCK", tmp_path / "data/dataset.lock.json")
    monkeypatch.setattr(ev, "V2_LOCK", tmp_path / "data/v2/dataset_v2.lock.json")
    out = tmp_path / "evidence.json"
    assert evidence.main(["--collected", str(tmp_path / "missing"),
                          "--selections", str(tmp_path / "missing.json"), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {"baseline_dev": [], "grammar": [], "rq6": []}
    assert capsys.readouterr().err.count("Cảnh báo:") == 3


@pytest.mark.parametrize("value", ["nan", "inf", "-0.1", "1.1", "0", "0.1"])
def test_cli_invalid_grid_does_not_write(tmp_path, value):
    out = tmp_path / "evidence.json"
    assert evidence.main(["--collected", str(tmp_path), "--selections", str(tmp_path / "x.json"),
                          "--out", str(out), "--taus", value]) == 1
    assert not out.exists()


def test_cli_protects_input_and_v1_paths(inputs):
    for out in (inputs.selections, inputs.root / "data/v2/val_vi.jsonl",
                inputs.root / "data/v2/fingram_dev_vi.jsonl",
                inputs.root / "data/v2/testB_vi.jsonl",
                Path(ev.__file__).resolve().parents[1] / "results/metrics/evidence.json"):
        assert evidence.main(["--collected", str(inputs.collected), "--selections", str(inputs.selections),
                              "--out", str(out)]) == 1


@pytest.mark.parametrize("part", ["baseline_evidence", "grammar_evidence", "rq6_evidence"])
@pytest.mark.parametrize("error_type", [
    ValueError, KeyError, TypeError, RuntimeError, ImportError, PermissionError,
    FileNotFoundError, ev.EvaluationError,
])
def test_unexpected_errors_propagate_and_cli_fails(inputs, monkeypatch, part, error_type):
    def fail(*args, **kwargs):
        raise error_type("lỗi giả")

    monkeypatch.setattr(evidence, part, fail)
    with pytest.raises(error_type, match="lỗi giả"):
        build(inputs)
    out = inputs.root / "evidence.json"
    out.write_text("giữ nguyên", encoding="utf-8")
    assert evidence.main(["--collected", str(inputs.collected), "--selections", str(inputs.selections),
                          "--out", str(out)]) == 1
    assert out.read_text(encoding="utf-8") == "giữ nguyên"


def test_missing_one_baseline_keeps_the_others(inputs, capsys):
    (inputs.baselines / "zs-coedit-large-fingram-dev_en_gram.jsonl").unlink()
    result = build(inputs)
    assert len(result["baseline_dev"]) == 3
    assert result["grammar"] and result["rq6"]
    assert "baseline_dev: bỏ qua ZS-COEDIT-LARGE/en" in capsys.readouterr().err


def test_baselines_are_discovered_locally_and_in_collected(inputs):
    for path in inputs.baselines.glob("*.jsonl"):
        destination = inputs.collected / "fingram_dev" / path.name
        destination.write_bytes(path.read_bytes())
        path.unlink()
    gold = ge.read_jsonl(inputs.root / "data/v2/fingram_dev_vi.jsonl")
    predictions = [{"id": row["id"], "prediction": row["references"][0]} for row in gold]
    write_jsonl(inputs.baselines / "zs-extra-fingram-dev_vi_gram.jsonl", predictions)
    write_jsonl(inputs.collected / "fingram_dev/gr-llm-fingram-dev_vi_gram.jsonl", predictions)
    rows = build(inputs)["baseline_dev"]
    assert {(r["system"], r["lang"]) for r in rows} == set(evidence.BASELINES) | {("ZS-EXTRA", "vi")}


@pytest.mark.parametrize("kind", ["system", "language", "status", "postprocess", "guard", "guard_key"])
def test_rq6_requires_computed_selection_and_configs(inputs, kind):
    selected = json.loads(inputs.selections.read_text(encoding="utf-8"))
    choice = selected["systems"]["S2S-B"]["vi"]
    if kind == "system":
        selected["systems"].pop("S2S-B")
    elif kind == "language":
        selected["systems"]["S2S-B"].pop("vi")
    elif kind == "status":
        choice["status"] = "not_computable"
    elif kind == "postprocess":
        choice.pop("postprocess_config")
    elif kind == "guard":
        choice.pop("guard_config")
    else:
        choice["guard_config"].pop("k_rel")
    write_json(inputs.selections, selected)
    with pytest.raises(ValueError, match="Thiếu cấu hình đã chọn"):
        build(inputs)


def test_gr_s2s_replacement_requires_its_own_selection(inputs):
    selected = json.loads(inputs.selections.read_text(encoding="utf-8"))
    selected["application"]["system"] = "GR-S2S"
    write_json(inputs.selections, selected)
    with pytest.raises(ValueError, match="GR-S2S"):
        build(inputs)


def test_selected_postprocess_config_and_prompt_are_forwarded(inputs, monkeypatch):
    selected = json.loads(inputs.selections.read_text(encoding="utf-8"))
    for choice in selected["systems"]["S2S-B"].values():
        choice["postprocess_config"].update(trim_k=0, leak_markers=["nhãn riêng"])
    write_json(inputs.selections, selected)
    original, configs = evidence.clean_output, []

    def clean(*args, **kwargs):
        configs.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(evidence, "clean_output", clean)
    evidence.build_evidence(inputs.collected, inputs.selections, prompt_texts=("nhãn prompt",))
    assert configs
    assert all(row["prompt_texts"] == ("nhãn prompt",) and row["config"].trim_k == 0
               and row["config"].leak_markers == ("nhãn riêng",) for row in configs)


def test_missing_feature_file_only_disables_rq6_when_inline_words_are_missing(inputs, capsys):
    (inputs.root / "data/v2/val_ocr_features.jsonl").unlink()
    result = build(inputs)
    assert result["rq6"] == [] and result["baseline_dev"] and result["grammar"]
    assert "Thiếu đặc trưng OCR" in capsys.readouterr().err


def test_complete_inline_words_do_not_require_feature_file(inputs):
    (inputs.root / "data/v2/val_ocr_features.jsonl").unlink()
    for lang in ("vi", "en"):
        path = inputs.root / f"data/v2/val_{lang}.jsonl"
        rows = ge.read_jsonl(path)
        for row in rows:
            row.setdefault("words", [{"text": row["source"], "conf": 95}])
        write_jsonl(path, rows)
    assert build(inputs)["rq6"]


@pytest.mark.parametrize("confidence", [None, -1, 101, float("nan")])
def test_words_without_valid_confidences_cannot_make_rq6_computable(inputs, confidence):
    for lang in ("vi", "en"):
        path = inputs.root / f"data/v2/val_{lang}.jsonl"
        rows = ge.read_jsonl(path)
        for row in rows:
            row["words"] = [{"text": row["source"], "conf": confidence}]
        write_jsonl(path, rows)
    with pytest.raises(ValueError, match="không có dòng val nào"):
        build(inputs)


def test_cli_uses_alternate_ocr_features_and_prompt(inputs):
    features = write_jsonl(inputs.root / "custom_features.jsonl", [
        {"id": "vi-light-3", "words": [{"text": None, "w": "phong", "conf": 20}]},
    ])
    prompt = inputs.root / "prompt.txt"
    prompt.write_text("Correct OCR errors [vi]:\n{source}", encoding="utf-8")
    path = inputs.collected / "val/s2s-b-s2-val_vi_light.jsonl"
    rows = ge.read_jsonl(path)
    next(row for row in rows if row["id"] == "vi-light-0")["prediction"] = (
        "Correct OCR errors [vi]: thuần")
    write_jsonl(path, rows)
    out = inputs.root / "evidence.json"
    assert evidence.main(["--collected", str(inputs.collected), "--selections", str(inputs.selections),
                          "--out", str(out), "--ocr_features", str(features), "--prompt", str(prompt),
                          "--taus", "0.5", "0.95"]) == 0
    rows = json.loads(out.read_text(encoding="utf-8"))["rq6"]
    assert rows[0]["documents"]["D-vi"] == {"successes": 2, "trials": 4}
    assert rows[1]["documents"] == {"D-vi": {"successes": 1, "trials": 1}}
    for protected in (features, prompt):
        original = protected.read_bytes()
        assert evidence.main(["--collected", str(inputs.collected), "--selections", str(inputs.selections),
                              "--out", str(protected), "--ocr_features", str(features),
                              "--prompt", str(prompt)]) == 1
        assert protected.read_bytes() == original


@pytest.mark.parametrize("raw", [
    "thu  nhập 2024 .", "\nthu\nnhập 2024 .\n", 'OCR vi: "thu  nhập 2024 ."',
    unicodedata.normalize("NFD", "thu nhập 2024 ."),
])
def test_ocr_scores_align_normalized_formatting_without_placeholder_fallback(monkeypatch, raw):
    def fail(*args):
        raise AssertionError("Không dùng placeholder cho điểm OCR")

    monkeypatch.setattr(evidence.tc, "number_placeholders", fail)
    assert evidence.edit_scores("thu nhap 2024 .", "thu nhập 2024 .", score_row("x", raw, 0.8)) == [
        pytest.approx(0.8)]


def test_normalized_score_spans_keep_original_token_probabilities():
    source, prediction = "thuan va toan", "thuần va toàn"
    raw = unicodedata.normalize("NFD", "thuần  va  toàn")
    score = score_row("x", raw, 0.9)
    first = raw.index("to")
    score["logprobs"][first:] = [math.log(0.4)] * (len(raw) - first)
    assert evidence.edit_scores(source, prediction, score) == [pytest.approx(0.9), pytest.approx(0.4)]


def test_repeated_trimmed_output_uses_conservative_edit_scores():
    prediction = "thuần"
    score = score_row("x", "thuần thuần", 0.9)
    score["logprobs"][6:] = [math.log(0.4)] * 5
    assert evidence.edit_scores("thuan", prediction, score) == [pytest.approx(0.4)]


def test_deletions_and_unaligned_outputs_have_no_invented_confidence():
    assert evidence.edit_scores("thu va nhap", "thu nhap", score_row("x", "thu nhap", 0.9)) == [None]
    assert evidence.edit_scores("thuan", "thuần", score_row("x", "khác", 0.9)) == [None]


@pytest.mark.parametrize("field,value", [
    ("logprobs", []), ("logprobs", [0.1]), ("logprobs", [float("nan")]),
    ("char_end", [-1]), ("char_end", [20]),
])
def test_invalid_token_scores_are_fatal_even_when_text_cannot_align(field, value):
    score = {"text": "x", "char_end": [1], "logprobs": [math.log(0.9)], field: value}
    with pytest.raises(ValueError):
        evidence.edit_scores("thuan", "thuần", score)


def test_rq6_normalizes_gold_source_target_and_ocr_tokens(inputs):
    expected = build(inputs)["rq6"]
    for lang in ("vi", "en"):
        path = inputs.root / f"data/v2/val_{lang}.jsonl"
        rows = ge.read_jsonl(path)
        for row in rows:
            row["source"] = "  " + unicodedata.normalize("NFD", row["source"]) + "  "
            row["target"] = "  " + unicodedata.normalize("NFD", row["target"]) + "  "
            for word in row.get("words", []):
                word["text"] = unicodedata.normalize("NFD", word["text"])
        write_jsonl(path, rows)
    assert build(inputs)["rq6"] == expected
    assert evidence.ocr_words("thu nhập", {"words": [{"w": "thu", "conf": 20},
                                                     {"w": "nha\u0323\u0302p", "conf": 20}]}) == [
        {"w": "thu", "text": "thu", "conf": 20},
        {"w": "nha\u0323\u0302p", "text": "nhập", "conf": 20}]


def test_collector_skips_symlink_files_and_directories(inputs, monkeypatch):
    file = inputs.collected / "val/s2s-b-s2-val_vi_light.jsonl"
    directory = inputs.collected / "artifacts/s2s-b-s2"
    original = Path.is_symlink

    def is_symlink(path):
        return path in (file, directory) or original(path)

    monkeypatch.setattr(Path, "is_symlink", is_symlink)
    paths = evidence.collected_files(inputs.collected)
    assert file not in paths
    assert not any(directory in path.parents for path in paths)
    assert paths


@pytest.mark.parametrize("error_type", [ImportError, FileNotFoundError])
def test_missing_errant_dependencies_are_fatal(inputs, monkeypatch, error_type):
    def fail():
        raise error_type("Thiếu tài nguyên ERRANT")

    monkeypatch.setattr(ge, "load_errant", fail)
    with pytest.raises(error_type, match="ERRANT"):
        build(inputs)
    out = inputs.root / "evidence.json"
    assert evidence.main(["--collected", str(inputs.collected), "--selections", str(inputs.selections),
                          "--out", str(out)]) == 1
    assert not out.exists()


def test_collector_directory_errors_are_not_silenced(inputs, monkeypatch):
    def walk(path, *, followlinks, onerror):
        onerror(PermissionError("Không đọc được thư mục"))
        return iter(())

    monkeypatch.setattr(evidence.os, "walk", walk)
    with pytest.raises(PermissionError, match="Không đọc được thư mục"):
        build(inputs)


def test_rq6_drops_only_documents_without_trials(inputs):
    for lang in ("vi", "en"):
        path = inputs.root / f"data/v2/val_{lang}.jsonl"
        rows = ge.read_jsonl(path)
        for row in rows:
            row["doc_id"] = row["id"]
        write_jsonl(path, rows)
    rows = build(inputs)["rq6"]
    assert len(rows[0]["documents"]) == 8
    assert len(rows[1]["documents"]) == 4
    assert rows[2]["documents"] == {}
    assert all(counts["trials"] > 0 for row in rows for counts in row["documents"].values())


def test_rq6_nfd_source_offsets_match_nfc_gold_edits(inputs):
    expected = build(inputs)["rq6"]
    gold_path = inputs.root / "data/v2/val_vi.jsonl"
    gold = ge.read_jsonl(gold_path)
    score_path = inputs.collected / "artifacts/s2s-b-s2/val/logs/lite-s2s-b-s2-val_vi.scores.jsonl"
    scores = ge.read_jsonl(score_path)
    for noise in ("light", "heavy"):
        rid = f"vi-{noise}-0"
        row = next(r for r in gold if r["id"] == rid)
        row.update(source=unicodedata.normalize("NFD", "lẽ thuan"),
                   target=unicodedata.normalize("NFD", "lẽ thuần"),
                   words=[{"text": unicodedata.normalize("NFD", word), "conf": 20}
                          for word in ("lẽ", "thuan")])
        path = inputs.collected / f"val/s2s-b-s2-val_vi_{noise}.jsonl"
        preds = ge.read_jsonl(path)
        next(r for r in preds if r["id"] == rid).update(source=row["source"], prediction="lẽ thuần")
        write_jsonl(path, preds)
        scores = [score for score in scores if score["id"] != rid]
        scores.append(score_row(rid, unicodedata.normalize("NFD", "lẽ thuần"), 0.9))
    write_jsonl(gold_path, gold)
    write_jsonl(score_path, scores)
    assert build(inputs)["rq6"] == expected
