"""Lựa chọn chỉ dùng val/dev và cấu hình đưa lại được vào bộ chấm."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evaluate_v2 as ev
import gec_eval as ge
import select_v2 as sv
import stats_v2 as stats
from guardrails import GuardConfig
from postprocess import PostprocessConfig


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def lock_val(root, lang, path):
    lock_path = root / "data/v2/dataset_v2.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {"files": {}}
    lock["files"][f"data/v2/val_{lang}.jsonl"] = {"sha256": ev.provenance.file_hash(path)}
    write_json(lock_path, lock)


def tiny_grid():
    return {**{key: [values[0]] for key, values in sv.DEFAULT_GRID.items()},
            "theta_sim": [0.7, 1.0], "trim_k": [0, 8]}


@pytest.mark.parametrize("a,b,expected", [
    ((0.1, 0.01), (0.2, 0.01), "S2S-B"),
    ((0.2, 0.01), (0.1, 0.01), "LLM-0.8"),
    ((0.1, 0.01), (0.1, 0.01), "S2S-B"),
    ((0.1, 0.03), (0.2, 0.02), "LLM-0.8"),
    ((0.1, 0.04), (0.2, 0.03), "LLM-0.8"),
    ((0.2, 0.03), (0.1, 0.03), "S2S-B"),
])
def test_main_ties_and_violations(a, b, expected):
    candidates = {"S2S-B": dict(zip(("cer", "clean_max"), a)),
                  "LLM-0.8": dict(zip(("cer", "clean_max"), b))}
    assert sv.select_main(candidates)["system"] == expected
    assert sv.select_main({"S2S-B": candidates["S2S-B"]})["status"] == "not_computable"


def test_median_seed_and_missing():
    assert sv.application_seed({1: 0.3, 2: 0.1, 3: 0.2})["seed"] == 3
    assert sv.application_seed({1: 0.2, 2: 0.2, 3: 0.2})["seed"] == 2
    assert sv.application_seed({1: 0.1})["status"] == "not_computable"


def rq6(tau, docs, system="S2S-B", seed=2, split="val"):
    return {"tau": tau, "system": system, "seed": seed, "split": split, "documents": docs}


def test_tau_smallest_passing_effective_n_and_val_only():
    entries = [rq6(0.1, {"A": {"successes": 50, "trials": 50}}),
               rq6(0.2, {"A": {"successes": 50, "trials": 50},
                          "B": {"successes": 50, "trials": 50}}),
               rq6(0.3, {"A": {"successes": 200, "trials": 200}}),
               rq6(0.0, {"A": {"successes": 1000, "trials": 1000}}, split="test_v1"),
               rq6(0.0, {"A": {"successes": 1000, "trials": 1000}}, seed=1)]
    result = sv.select_tau(entries, "S2S-B", 2)
    assert result["tau"] == 0.2
    assert result["lower_95"] == pytest.approx(0.05 ** (1 / 100))
    assert result["effective_n"] == 100
    assert len(result["trials"]) == 3
    clustered = rq6(0.1, {"A": {"successes": 50, "trials": 50},
                          "B": {"successes": 40, "trials": 50}})
    result = sv.select_tau([clustered], "S2S-B", 2)
    trial = result["trials"][0]
    assert trial["deff"] > 1
    assert trial["lower_95"] == stats.clopper_pearson_lower(90, 100, deff=trial["deff"])
    assert result["status"] == "not_computable"
    assert sv.select_tau([], "S2S-B", 2)["reason"]


def grammar(threshold, tp, fp, fn, alarms, lang, system="GR-S2S", split="fingram_dev"):
    return {"split": split, "system": system, "lang": lang, "threshold": threshold,
            "tp": tp, "fp": fp, "fn": fn, "false_alarms": alarms, "correct_sentences": 50}


def test_grammar_pooling_common_threshold_and_false_alarm_limit():
    entries = [grammar(t, tp, fp, fn, alarm, lang)
               for lang in ("vi", "en") for t, tp, fp, fn, alarm in (
                   (0.2, 20, 1, 10, 3), (0.5, 15, 1, 15, 1), (0.8, 5, 0, 25, 0))]
    entries += [grammar(0.0, 30, 0, 0, 0, lang, system="GR-LLM") for lang in ("vi", "en")]
    entries += [grammar(0.0, 30, 0, 0, 0, lang, split="fingram_test") for lang in ("vi", "en")]
    result = sv.select_grammar(entries)
    assert result["system"] == "GR-S2S"
    assert result["threshold"] == 0.5
    assert result["f05"] == pytest.approx(37.5 / (37.5 + 2 + 7.5))
    assert result["false_alarm_rate"] == 0.02
    assert sv.select_grammar(entries[:1])["status"] == "not_computable"
    # Đúng 5/100 vẫn đạt; gộp số đếm, không lấy trung bình F0.5 theo ngôn ngữ.
    result = sv.select_grammar([grammar(0.5, 1, 1, 0, 5, "vi"),
                                grammar(0.5, 20, 0, 0, 0, "en")])
    assert result["f05"] == pytest.approx(26.25 / 27.25)
    assert result["false_alarm_rate"] == 0.05


def test_baselines_use_dev_zero_shot_and_choose_per_language():
    entries = [{"split": "fingram_dev", "zero_shot": True, "system": system,
                "lang": lang, "f05": f05}
               for system, lang, f05 in (("X", "vi", 0.5), ("Y", "vi", 0.6),
                                         ("X", "en", 0.7), ("Y", "en", 0.6))]
    entries.append({"split": "fingram_test", "zero_shot": True, "system": "Z",
                    "lang": "vi", "f05": 1.0})
    assert sv.select_baselines(entries)["systems"] == {"vi": "Y", "en": "X"}
    assert sv.select_baselines([])["status"] == "not_computable"


def val_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "GOLD_SPLITS", dict(ev.GOLD_SPLITS))
    template = str(tmp_path / "gold/val_{lang}.jsonl")
    ev.register_split(ev.GoldSplit("val", template, False, ev.read_ocr_gold))
    metrics_dir = tmp_path / "metrics"
    all_rows = {}
    for lang in ("vi", "en"):
        target = "Doanh thu thuần" if lang == "vi" else "Net revenue"
        source = "Doanh thu thuàn" if lang == "vi" else "Net revenve"
        rows = [{"id": f"{lang}-{noise}-{index}", "lang": lang, "noise": noise,
                 "doc_id": f"{company}_2024_{lang}", "source": source if index == 0 else target,
                 "target": target}
                for noise in ("light", "heavy") for index, company in enumerate(("AAA", "BBB"))]
        write_jsonl(Path(template.format(lang=lang)), rows)
        lock_val(tmp_path, lang, Path(template.format(lang=lang)))
        all_rows[lang] = rows
        for family in ("s2s-b", "llm-0.8"):
            for seed in (1, 2, 3):
                for noise in ("light", "heavy"):
                    predictions = [{"id": r["id"], "prediction": r["target"] if family == "s2s-b" else r["source"]}
                                   for r in rows if r["noise"] == noise]
                    path = tmp_path / f"predictions/{family}-s{seed}-val_{lang}_{noise}.jsonl"
                    write_jsonl(path, predictions)
                    record = ev.evaluate_file(ev.parse_pred_file(path), ev.GOLD_SPLITS["val"],
                                             processing=ev.Processing(variants=("raw",)),
                                             terms_path=None)
                    ev.write_record(record, metrics_dir)
    return metrics_dir, all_rows


def test_select_pipeline_and_language_config_compatibility(tmp_path, monkeypatch):
    metrics_dir, _ = val_fixture(tmp_path, monkeypatch)
    # JSON test không được góp vào lựa chọn, kể cả CER có vẻ tốt hơn.
    write_json(metrics_dir / "poison-test.json", {"split": "test_v1", "system": "S2S-B",
                                               "official_test": True})
    collected = tmp_path / "collected"
    write_jsonl(collected / "test/test_v1/s2s-b-s1-test_vi_light.jsonl", [])
    original_reader = ev.read_jsonl

    def only_val(path):
        assert path.name.startswith("val_") or "-val_" in path.name
        return original_reader(path)

    monkeypatch.setattr(ev, "read_jsonl", only_val)
    out = tmp_path / "selected"
    result = sv.select(metrics_dir, out, tiny_grid(), {}, ev.Processing(), collected, draws=50)
    assert result["main"]["system"] == "S2S-B"
    assert result["application_seed"]["seed"] == 2
    assert result["rq6"]["status"] == "not_computable"
    assert result["gram"]["status"] == "not_computable"
    assert result["gr_s2s_replacement"]["status"] == "not_computable"
    assert "confidence_threshold" not in result["grid"] and "lm_margin" not in result["grid"]
    assert "confidence_threshold" in result["requested_grid"]
    for system in ("s2s-b", "llm-0.8"):
        for lang in ("vi", "en"):
            config = ev._load_config(out / f"guards/{system}.json", GuardConfig, lang)
            assert isinstance(config, GuardConfig)
            post = ev._load_config(out / f"postprocess/{system}.json", PostprocessConfig, lang)
            assert post.trim_k in (0, 8)
    assert result["systems"]["S2S-B"]["vi"]["cer"] == 0
    assert result["systems"]["S2S-B"]["en"]["cer"] == 0
    assert len(list((out / "metrics/selected").glob("*-val_*.json"))) == 24
    assert len(ev.build_summary(out / "metrics/selected", out / "rebuilt.csv")) == 120
    assert not (out / "test_access.log").exists()
    command = result["official_test_commands"][0]
    assert "--official_test" in command and "--guard_config" in command
    saved = json.loads((out / "selections_v2.json").read_text(encoding="utf-8"))
    assert saved["main"] == result["main"]
    guard_file = out / "guards/s2s-b.json"
    configs = json.loads(guard_file.read_text(encoding="utf-8"))
    configs["en"]["theta_sim"] = 1.0
    write_json(guard_file, configs)
    # Gọi CLI thật của bộ chấm với một cấu hình có hai ngôn ngữ.
    assert ev.main(["--split", "val", "--pred_dir", str(tmp_path / "predictions"),
                    "--glob", "s2s-b-*.jsonl", "--no_terms", "--variants", "raw", "guard",
                    "--guard_config", str(out / "guards/s2s-b.json"),
                    "--postprocess_config", str(out / "postprocess/s2s-b.json"),
                    "--metrics_dir", str(tmp_path / "checked"),
                    "--summary", str(tmp_path / "checked.csv")]) == 0
    checked = json.loads((tmp_path / "checked/s2s-b-s1-val_en_light.json").read_text(encoding="utf-8"))
    assert checked["variants"]["guard"]["guard_config"]["theta_sim"] == 1.0
    assert checked["variants"]["guard"]["metrics"]["cer"] > 0


def test_guard_clean_constraint_can_override_better_cer(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "GOLD_SPLITS", dict(ev.GOLD_SPLITS))
    gold_path = tmp_path / "val_en.jsonl"
    ev.register_split(ev.GoldSplit("val", str(gold_path), False, ev.read_ocr_gold))
    rows = [{"id": f"{noise}-{index}", "lang": "en", "noise": noise,
             "doc_id": "AAA_2024", "source": source, "target": "Net revenue"}
            for noise in ("light", "heavy")
            for index, source in enumerate(("Net ravanva", "Net revenue"))]
    write_jsonl(gold_path, rows)
    lock_val(tmp_path, "en", gold_path)
    records = {}
    for noise in ("light", "heavy"):
        path = tmp_path / f"probe-s1-val_en_{noise}.jsonl"
        write_jsonl(path, [{"id": r["id"], "prediction": "Net revenue" if r["source"] != r["target"] else "Net xrevenue"}
                          for r in rows if r["noise"] == noise])
        records["PROBE", 1, "en", noise] = ev.evaluate_file(
            ev.parse_pred_file(path), ev.GOLD_SPLITS["val"],
            processing=ev.Processing(variants=("raw", "guard")), terms_path=None)
    grid = {**tiny_grid(), "theta_sim": [0.0, 0.99], "k_abs": [10], "trim_k": [8]}
    candidates, _ = sv.grid_configs(grid, False)
    choice, _ = sv.select_language(records, "PROBE", "en", candidates, ev.Processing(), {})
    assert choice["status"] == "computed"
    assert choice["guard_config"]["theta_sim"] == 0.99
    assert choice["clean_light"] == 0
    assert min(t["cer"] for t in choice["trials"]) < choice["cer"]


def test_missing_seeds_missing_metric_and_forged_gold(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    rows = sv.load_val(directory)
    data = {}
    incomplete = {k: r for k, r in rows.items() if k[1] != 3}
    candidates, _ = sv.grid_configs(tiny_grid(), False)
    choice, _ = sv.select_language(incomplete, "S2S-B", "vi", candidates, ev.Processing(), data)
    assert choice["status"] == "not_computable" and "seed" in choice["reason"]
    broken = copy.deepcopy(rows)
    del broken["S2S-B", 1, "vi", "light"]["variants"]["raw"]["metrics"]["cer"]
    choice, _ = sv.select_language(broken, "S2S-B", "vi", candidates, ev.Processing(), {})
    assert choice["status"] == "not_computable"
    forged = copy.deepcopy(rows["S2S-B", 1, "vi", "light"])
    forged["gold_file"] = str(tmp_path / "data/vi_test.jsonl")
    with pytest.raises(ValueError, match="không phải file val"):
        sv.val_data(forged, ())
    pred = Path(rows["S2S-B", 1, "vi", "light"]["pred_file"])
    pred.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="hash khác"):
        sv.val_data(rows["S2S-B", 1, "vi", "light"], ())


def test_grid_records_lexical_skip_and_language_config_missing(tmp_path):
    grid = tiny_grid()
    grid["lexicon_gate"] = [False, True]
    without, skipped = sv.grid_configs(grid, False)
    with_lexical, _ = sv.grid_configs(grid, True)
    assert skipped and len(with_lexical) == 2 * len(without)
    assert all(not c.lexicon_gate for c, _ in without)
    path = tmp_path / "guard.json"
    write_json(path, {"vi": {"theta_sim": 0.8}})
    with pytest.raises(ev.EvaluationError, match="thiếu cấu hình"):
        ev._load_config(path, GuardConfig, "en")
    write_json(path, {"theta_sim": 0.9})
    assert ev._load_config(path, GuardConfig).theta_sim == 0.9


def test_replacement_all_four_cells_stratified_bootstrap():
    data, texts = {}, {}
    for lang, noise in sv.CELLS:
        gold = [ev.GoldRow(f"{lang}-{i}", lang, noise, f"{company}_2024", source, target)
                for i, (company, source, target) in enumerate([
                    ("AAA", "Doanh thu 2024", "Doanh thu 2024"),
                    ("AAA", "Doanh thv 2024", "Doanh thu 2024"),
                    ("BBB", "Doanh thu 2024", "Doanh thu 2024"),
                    ("BBB", "Doanh thv 2024", "Doanh thu 2024")])]
        for system in ("S2S-B", "GR-S2S"):
            key = system, 1, lang, noise
            data[key] = gold, [g.target for g in gold]
            texts[key] = [g.target for g in gold]
    result = sv.replacement(data, texts, draws=100)
    assert result["replace"] is True
    assert set(result["cells"]) == {f"{lang}/{noise}" for lang, noise in sv.CELLS}
    assert all(c["upper_95"] == 0 and c["margin"] >= 0.0005 for c in result["cells"].values())
    texts["GR-S2S", 1, "en", "heavy"][0] = "Doanh thu 2025"
    result = sv.replacement(data, texts, draws=100)
    assert result["replace"] is False
    assert result["cells"]["en/heavy"]["checks"]["value_change"] is False
    assert result["cells"]["en/heavy"]["checks"]["num_broken"] is False
    del texts["GR-S2S", 1, "vi", "light"]
    assert sv.replacement(data, texts)["status"] == "not_computable"


def test_cli_empty_metrics_records_unavailable(tmp_path):
    out = tmp_path / "out"
    assert sv.main(["--metrics_dir", str(tmp_path / "missing"), "--out", str(out),
                    "--collected", str(tmp_path / "collected")]) == 0
    result = json.loads((out / "selections_v2.json").read_text(encoding="utf-8"))
    assert result["main"]["status"] == "not_computable"
    assert result["official_test_commands"] == []
    assert result["application"]["status"] == "not_computable"


def test_clean_constraint_fallback_still_writes_guards_and_scores(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(sv, "apply_guard", lambda source, *args, **kwargs: SimpleNamespace(text=source + "x"))
    out = tmp_path / "selected"
    result = sv.select(directory, out, tiny_grid(), {}, ev.Processing(), tmp_path / "collected", draws=2)
    assert result["main"]["status"] == "computed"
    assert result["application"]["status"] == "computed"
    for system in ("S2S-B", "LLM-0.8"):
        for lang in ("vi", "en"):
            choice = result["systems"][system][lang]
            assert choice["status"] == "computed" and choice["constraint_met"] is False
            assert choice["clean_light"] == 1
            assert choice["trials"].index(next(t for t in choice["trials"] if t["guard_config"] == choice["guard_config"]
                                                    and t["trim_k"] == choice["trim_k"])) == 0
        assert (out / f"guards/{system.lower()}.json").is_file()
    scores = list((out / "metrics/selected").glob("*-val_*.json"))
    assert len(scores) == 24
    assert all("guard" in json.loads(p.read_text(encoding="utf-8"))["variants"] for p in scores)


def test_prompts_resolved_per_system_language_and_forwarded(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    prompts = {lang: tmp_path / f"{lang}.txt" for lang in ("vi", "en")}
    for lang, path in prompts.items():
        path.write_text("Prompt " + lang, encoding="utf-8")
    texts = tuple(p.read_text(encoding="utf-8") for p in prompts.values())
    for path in directory.glob("llm*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["prompt_sha256"] = [ev.text_hash("Prompt " + row["lang"])]
        write_json(path, row)
    collected = tmp_path / "collected"
    for system in ("s2s-b", "llm-0.8"):
        for lang in ("vi", "en"):
            write_jsonl(collected / f"test/test_v1/{system}-s1-test_{lang}_light.jsonl", [])
    result = sv.select(directory, tmp_path / "out", tiny_grid(), {}, ev.Processing(prompt_texts=texts),
                       collected, draws=2, prompt_files=tuple(prompts.values()))
    assert result["main"]["status"] == "computed"
    for command in result["official_test_commands"]:
        prediction = command[command.index("--pred") + 1]
        if "s2s-b" in prediction:
            assert "--prompt" not in command
        else:
            lang = "vi" if "_vi_" in prediction else "en"
            assert command[command.index("--prompt") + 1] == str(prompts[lang])
    row = sv.load_val(directory)["LLM-0.8", 1, "vi", "light"]
    with pytest.raises(ValueError, match="prompt"):
        sv.val_data(row, (texts[1],))


def test_locked_val_and_copied_test_gold_are_rejected(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    row = sv.load_val(directory)["S2S-B", 1, "vi", "light"]
    gold = Path(row["gold_file"])
    gold.write_bytes(gold.read_bytes() + b"\n")
    row["gold_sha256"] = ev.provenance.file_hash(gold)
    with pytest.raises(ValueError, match="khóa dữ liệu val"):
        sv.val_data(row, ())
    lock_val(tmp_path, "vi", gold)
    pred = Path(row["pred_file"])
    monkeypatch.setattr(ev, "TEST_GOLD_FILES", ())
    monkeypatch.setattr(ev, "locked_test_hashes", lambda: {ev.provenance.file_hash(pred): "copied_test"})
    with pytest.raises(ValueError, match="gold test"):
        sv.val_data(row, ())


def test_seeds_are_local_to_language_and_standard_noise(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    rows = sv.load_val(directory)
    rows["S2S-B", 6, "en", "light"] = rows["S2S-B", 1, "en", "light"]
    rows["S2S-B", 9, "vi", "dia"] = rows["S2S-B", 1, "vi", "light"]
    candidates, _ = sv.grid_configs(tiny_grid(), False)
    choice, _ = sv.select_language(rows, "S2S-B", "vi", candidates, ev.Processing(), {})
    assert choice["status"] == "computed" and choice["seeds"] == [1, 2, 3]
    choice, _ = sv.select_language(rows, "S2S-B", "en", candidates, ev.Processing(), {})
    assert choice["status"] == "not_computable"


def test_load_val_skips_selected_selection_and_gec(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    row = next(iter(sv.load_val(directory).values()))
    write_json(directory / "selected/copy.json", row)
    write_json(directory / "selection/analysis_inputs.json", row)
    write_json(directory / "other.gec.json", row)
    assert len(sv.load_val(directory)) == 24
    write_json(directory / "nested/duplicate.json", row)
    with pytest.raises(ValueError, match="Trùng ô val"):
        sv.load_val(directory)


def test_inactive_grid_axes_are_dropped():
    grid = {**tiny_grid(), "lexicon_gate": [True], "confidence_threshold": [40.0, 60.0, 80.0],
            "lm_margin": [0.0, 1.0]}
    no_lm, skipped = sv.grid_configs(grid, True)
    with_lm, _ = sv.grid_configs(grid, True, True)
    assert len(no_lm) == 4 and len(with_lm) == 8
    assert {c.confidence_threshold for c, _ in with_lm} == {60.0}
    assert {c.lm_margin for c, _ in no_lm} == {0.0}
    assert any("confidence_threshold" in note for note in skipped)
    assert sv.grid_configs(grid, False, True)[0] == []


def test_raw_reduction_uses_selected_trim(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    rows = sv.load_val(directory)
    for row in rows.values():
        row["variants"]["raw"]["metrics"]["cer"] = 0.75
    candidates, _ = sv.grid_configs({**tiny_grid(), "trim_k": [0]}, False)
    choice, _ = sv.select_language(rows, "S2S-B", "vi", candidates, ev.Processing(), {})
    assert choice["trim_k"] == 0 and choice["raw_cer_default"] == 0.75
    assert choice["raw_cer"] == 0 and choice["cer_reduction"] == 0


@pytest.mark.parametrize("name", ["s2s-b", "S2S-B+G"])
def test_tau_normalizes_system(name):
    entry = rq6(0.2, {"A": {"successes": 100, "trials": 100}}, system=name)
    assert sv.select_tau([entry], "S2S-B", 2)["status"] == "computed"


@pytest.mark.parametrize("name", ["gr-s2s", "gr-s2s-s1"])
def test_grammar_normalizes_system(name):
    entries = [grammar(0.5, 10, 0, 0, 0, lang, system=name) for lang in ("vi", "en")]
    assert sv.select_grammar(entries)["status"] == "computed"


@pytest.mark.parametrize("name", [None, "", " ", 7])
def test_baseline_requires_name(name):
    with pytest.raises(ValueError, match="tên hệ thống"):
        sv.select_baselines([{"split": "fingram_dev", "zero_shot": True,
                             "lang": "vi", "system": name, "f05": 0.5}])


def test_baseline_rejects_duplicate_language_system():
    row = {"split": "fingram_dev", "zero_shot": True, "lang": "vi", "system": "X", "f05": 0.5}
    with pytest.raises(ValueError, match="Trùng baseline"):
        sv.select_baselines([row, dict(row, system="x")])


def test_l1_current_replaces_old_prediction_without_adding_a_split(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    collected = tmp_path / "collected"
    name = "s2s-b-s1-l1_vi_gram.jsonl"
    for folder in ("l1", "l1_current"):
        write_jsonl(collected / "test" / folder / name, [])
    result = sv.select(directory, tmp_path / "out", tiny_grid(), {}, ev.Processing(), collected, draws=2)
    command, = result["official_test_commands"]
    assert command[command.index("--split") + 1] == "l1"
    assert Path(command[command.index("--pred") + 1]) == collected / "test/l1_current" / name


@pytest.mark.parametrize("prefix", ["", "lite-"])
def test_fingram_commands_use_gec_threshold_and_never_route_rq3b_to_ocr(tmp_path, monkeypatch, prefix):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    collected = tmp_path / "collected"
    for lang in ("vi", "en"):
        for system in ("gr-s2s-s1", "zs-demo"):
            write_jsonl(collected / f"test/fingram_test/{system}-fingram-test_{lang}_gram.jsonl", [])
        write_jsonl(collected / f"test/rq3b/rq3b-probe-rq3b-test_{lang}_dia.jsonl", [])
        write_jsonl(collected / f"artifacts/gr-s2s-s1/sealed/logs/{prefix}gr-s2s-s1-fingram-test_{lang}.scores.jsonl", [])
    write_jsonl(collected / "test/test_v1/s2s-b-s1-test_vi_light.jsonl", [])
    evidence = {"grammar": [grammar(0.6, 10, 0, 0, 0, lang) for lang in ("vi", "en")],
                "baseline_dev": [{"split": "fingram_dev", "zero_shot": True, "system": "ZS-DEMO",
                                  "lang": lang, "f05": 0.5} for lang in ("vi", "en")]}
    original_reader = ev.read_jsonl

    def only_val(path):
        assert "-val_" in path.name or path.name.startswith("val_")
        return original_reader(path)

    monkeypatch.setattr(ev, "read_jsonl", only_val)
    result = sv.select(directory, tmp_path / "out", tiny_grid(), evidence, ev.Processing(), collected, draws=2)
    commands = result["official_test_commands"]
    ocr = [c for c in commands if "src/evaluate_v2.py" in c]
    gec = [c for c in commands if "src/gec_eval.py" in c]
    assert len(ocr) == 1 and len(gec) == 4
    assert all(Path(arg).name.count("rq3b") == 0 and "fingram" not in Path(arg).name
               for c in ocr for arg in c[c.index("--pred") + 1:c.index("--pred") + 2])
    assert all(c[c.index("--split") + 1] == "test_v1" for c in ocr)
    for command in gec:
        args = ge.parse_args(command[3:])
        assert args.official_test and args.split == "test"
        assert "--guard_config" not in command and "--terms" not in command
        if "gr-s2s" in str(args.pred):
            assert args.threshold == 0.6 and args.scores is not None and args.scores.is_file()
        else:
            assert args.threshold is None


def test_analysis_metadata_freezes_pairs_application_and_g2_cut(tmp_path, monkeypatch):
    directory, gold = val_fixture(tmp_path, monkeypatch)
    for family in ("a1", "a2"):
        for seed in range(1, 7):
            path = tmp_path / f"predictions/{family}-s{seed}-val_vi_heavy.jsonl"
            write_jsonl(path, [{"id": row["id"], "prediction": row["source"]}
                              for row in gold["vi"] if row["noise"] == "heavy"])
            record = ev.evaluate_file(ev.parse_pred_file(path), ev.GOLD_SPLITS["val"],
                                     processing=ev.Processing(variants=("raw",)), terms_path=None)
            ev.write_record(record, directory)
    evidence = {"d1_pairs": 6, "g2_cut": True,
                "baseline_dev": [{"split": "fingram_dev", "zero_shot": True, "system": "X",
                                  "lang": "vi", "f05": 0.5}]}
    monkeypatch.setattr(sv, "replacement", lambda *args: {"status": "computed", "replace": True})
    out = tmp_path / "out"
    result = sv.select(directory, out, tiny_grid(), evidence, ev.Processing(), tmp_path / "collected", draws=2)
    meta = json.loads((out / "metrics/selected/selection/analysis_inputs.json").read_text(encoding="utf-8"))
    assert meta["d1_pairs"] == 6 and meta["g2_cut"] is True
    assert meta["application"] == result["application"]
    assert meta["application"]["system"] == "GR-S2S" and meta["application"]["seed"] == 1
    assert "baselines" not in meta


def test_cli_records_lexical_input_hashes_and_drops_gate_without_lexicon(tmp_path, monkeypatch):
    lexicon, kenlm = tmp_path / "lexicon.txt", tmp_path / "model.bin"
    lexicon.write_text("thu\nrevenue\n", encoding="utf-8")
    kenlm.write_bytes(b"model")
    captured = []

    def capture(*args):
        captured.append(args[4])

    monkeypatch.setattr(sv, "select", capture)
    monkeypatch.setattr(ev, "load_lexicon", lambda path: {"thu", "revenue"})
    monkeypatch.setattr(ev, "load_kenlm", lambda path: lambda text: 0)
    assert sv.main(["--lexicon", str(lexicon), "--kenlm", str(kenlm)]) == 0
    inputs = captured[-1].guard_inputs
    assert inputs == {"lexicon_file": ev.display_path(lexicon),
                      "lexicon_sha256": ev.provenance.file_hash(lexicon),
                      "kenlm_file": ev.display_path(kenlm),
                      "kenlm_sha256": ev.provenance.stream_hash(kenlm)}
    assert sv.main(["--kenlm", str(kenlm)]) == 0
    processing = captured[-1]
    candidates, skipped = sv.grid_configs(sv.DEFAULT_GRID, processing.lexicon is not None,
                                          processing.lm_score is not None)
    assert all(not c.lexicon_gate for c, _ in candidates)
    assert any("thiếu từ điển" in note for note in skipped)


@pytest.mark.parametrize("threshold,expected", [(0.5, "Net revenue"), (0.9, "Net revenve")])
def test_gec_threshold_uses_saved_edit_scores(tmp_path, threshold, expected):
    gold, pred, scores = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl", tmp_path / "scores.jsonl"
    write_jsonl(gold, [{"id": "x", "lang": "en", "source": "Net revenve", "target": "Net revenue"}])
    write_jsonl(pred, [{"id": "x", "prediction": "Net revenue"}])
    write_jsonl(scores, [{"id": "x", "text": "Net revenue", "char_end": [3, 11], "logprobs": [-0.1, -0.2]}])
    items = ge.load_items(gold, pred, "en", threshold, scores)
    assert items[0].prediction == expected


def test_gec_threshold_requires_evidence_and_preserves_default(tmp_path):
    gold, pred = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl"
    write_jsonl(gold, [{"id": "x", "lang": "en", "source": "Net revenve", "target": "Net revenue"}])
    write_jsonl(pred, [{"id": "x", "prediction": "Net revenue"}])
    assert ge.load_items(gold, pred, "en")[0].prediction == "Net revenue"
    with pytest.raises(ValueError, match="thiếu độ tin cậy"):
        ge.load_items(gold, pred, "en", 0.5)
    write_jsonl(pred, [{"id": "x", "prediction": "Net revenue", "confidence": 0.8}])
    assert ge.load_items(gold, pred, "en", 0.9)[0].prediction == "Net revenve"
    with pytest.raises(ValueError, match="trong"):
        ge.load_items(gold, pred, "en", 1.1)


def test_gec_threshold_aligns_scores_before_restoring_number_placeholders(tmp_path):
    gold, pred, scores = tmp_path / "gold.jsonl", tmp_path / "pred.jsonl", tmp_path / "scores.jsonl"
    write_jsonl(gold, [{"id": "x", "lang": "en", "source": "Net revenve 2024", "target": "Net revenue 2024"}])
    write_jsonl(pred, [{"id": "x", "prediction": "Net revenue 2024"}])
    write_jsonl(scores, [{"id": "x", "text": "Net revenue <N0>",
                         "char_end": [3, 11, 16], "logprobs": [-0.1, -0.2, -0.1]}])
    assert ge.load_items(gold, pred, "en", 0.5, scores)[0].prediction == "Net revenue 2024"
    assert ge.load_items(gold, pred, "en", 0.9, scores)[0].prediction == "Net revenve 2024"


def test_fallback_prefers_clean_corr_then_cer_then_grid_order(tmp_path, monkeypatch):
    directory, _ = val_fixture(tmp_path, monkeypatch)
    rows = sv.load_val(directory)
    values = {0.7: (0.2, 0.1), 0.85: (0.1, 0.8), 0.95: (0.1, 0.3), 1.0: (0.1, 0.3)}
    monkeypatch.setattr(sv, "apply_guard", lambda s, p, lang, config, **kwargs:
                        SimpleNamespace(text=f"trial:{config.theta_sim}"))
    original_outcomes = sv.mv.line_outcomes

    def outcomes(texts, sources, targets):
        if not texts[0].startswith("trial:"):
            return original_outcomes(texts, sources, targets)
        clean, cer = values[float(texts[0].split(":")[1])]
        return {"cer": cer, "clean_corrupted_rate": clean, "clean_corrupted": 1, "n_clean": 10}

    monkeypatch.setattr(sv.mv, "line_outcomes", outcomes)
    grid = {**tiny_grid(), "theta_sim": list(values), "trim_k": [8]}
    candidates, _ = sv.grid_configs(grid, False)
    choice, _ = sv.select_language(rows, "S2S-B", "en", candidates, ev.Processing(), {})
    assert choice["constraint_met"] is False and choice["guard_config"]["theta_sim"] == 0.95
