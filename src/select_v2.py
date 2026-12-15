"""Chọn cấu hình trên val theo mục 6, không mở gold test.

Đọc JSON của evaluate_v2; dùng lại file val đã ghi trong JSON để chấm lưới.
--grid là object {tên_trường: [giá_trị]}, gồm theta_sim, theta_len, k_abs,
k_rel, lexicon_gate, confidence_threshold, lm_margin và trim_k. Giao thức
không đăng ký giá trị số của lưới; lưới thực dùng luôn được lưu trong kết quả.
Chưa dùng độ tin cậy OCR: bỏ trục confidence_threshold; bỏ lm_margin nếu thiếu
KenLM. --prompt nhận tập file prompt, ghép riêng từng ô theo hash đã chấm val.

--evidence bổ sung số đếm chưa có trong evaluate_v2 (không suy từ token score):
  rq6: [{split: "val", system, seed, tau,
         documents: {doc_id: {successes, trials}}}]
  grammar: [{split: "fingram_dev", system: "GR-S2S", lang, threshold,
             tp, fp, fn, false_alarms, correct_sentences}]
  baseline_dev: [{split: "fingram_dev", zero_shot: true, system, lang, f05}]
Các số đếm phải thuộc đúng cấu hình/seed được giao, sau quyết định tự áp dụng
hoặc ngưỡng ngữ pháp tương ứng; tp/fp/fn là chỉnh sửa M2 VI và ERRANT EN.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_v2 as av
import evaluate_v2 as ev
import metrics_v2 as mv
import stats_v2 as stats
from guardrails import GuardConfig, apply_guard
from postprocess import PostprocessConfig
from v2paths import RESULTS_V2, assert_v2_path, current_prediction


DEFAULT_GRID = {"theta_sim": [0.7, 0.85, 0.95], "theta_len": [0.1, 0.25],
                "k_abs": [1, 3], "k_rel": [0.1, 0.3], "lexicon_gate": [False, True],
                "confidence_threshold": [60.0, 40.0, 80.0], "lm_margin": [0.0, 1.0],
                "trim_k": [0, 8, 16]}
CELLS = tuple(itertools.product(("vi", "en"), ("light", "heavy")))
THREE_SEEDS = {"S2S-B", "LLM-0.8", "A0", "A1", "A1-PM", "A2"}


def unavailable(reason: str, **details) -> dict:
    return {"status": "not_computable", "reason": reason, **details}


def number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Số đếm hoặc chỉ số không hợp lệ: {value!r}")
    return float(value)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def load_val(directory: Path) -> dict[tuple, dict]:
    records = {}
    for path in sorted(directory.rglob("*.json")):
        if path.name.endswith(".gec.json") or {"selection", "selected"} & set(path.relative_to(directory).parts[:-1]):
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row, dict) or row.get("split") != "val":
            continue
        if row.get("official_test"):
            raise ValueError(f"{path}: val có cờ official_test")
        if not {"system", "lang", "noise", "variants"} <= row.keys():
            continue
        if (row["lang"], row["noise"]) not in CELLS:
            continue
        system, seed = av.system_identity(row["system"], "val")
        key = system, seed, row["lang"], row["noise"]
        if key in records:
            raise ValueError(f"Trùng ô val (có thể lẫn nguồn): {key}")
        records[key] = row
    return records


def row_prompts(row: dict, prompts: tuple[str, ...]) -> tuple[str, ...]:
    by_hash = {ev.text_hash(p): p for p in prompts}
    try:
        return tuple(by_hash[h] for h in row.get("prompt_sha256", []))
    except KeyError as exc:
        raise ValueError("Thiếu prompt đúng hash của lần chấm val") from exc


def val_data(row: dict, prompts: tuple[str, ...]) -> tuple:
    lang, noise = row["lang"], row["noise"]
    gold = Path(row["gold_file"])
    pred = Path(row["pred_file"])
    gold = gold if gold.is_absolute() else ev.ROOT / gold
    pred = pred if pred.is_absolute() else ev.ROOT / pred
    # Chỉ đường dẫn val đã biết được mở, kể cả khi JSON bị gắn nhãn val sai.
    if gold.resolve() != ev.GOLD_SPLITS["val"].gold_path(lang).resolve():
        raise ValueError(f"Gold không phải file val đã đăng ký: {gold}")
    if ev.is_test_gold(pred):
        raise ValueError("File dự đoán trỏ vào gold test")
    lock = json.loads((ev.ROOT / "data/v2/dataset_v2.lock.json").read_text(encoding="utf-8"))
    locked = lock.get("files", {}).get(f"data/v2/val_{lang}.jsonl", {}).get("sha256")
    if not locked or ev.provenance.file_hash(gold) != locked:
        raise ValueError(f"{gold}: hash khác khóa dữ liệu val")
    for path, key in ((gold, "gold_sha256"), (pred, "pred_sha256")):
        if not row.get(key) or ev.provenance.file_hash(path) != row[key]:
            raise ValueError(f"{path}: hash khác lần chấm val")
    row_prompts(row, prompts)
    gold_rows = ev.GOLD_SPLITS["val"].reader(gold, lang, noise)
    return gold_rows, ev.align_predictions(gold_rows, pred)


def grid_configs(grid: dict, lexical: bool, lm_available: bool = False) -> tuple[list[tuple], list[str]]:
    if set(grid) != set(DEFAULT_GRID) or any(not isinstance(v, list) or not v for v in grid.values()):
        raise ValueError("Lưới phải có đủ các trục hợp lệ và mỗi trục không rỗng")
    skipped = ["Không quét confidence_threshold: chưa có độ tin cậy token OCR."]
    grid = {key: values for key, values in grid.items() if key != "confidence_threshold"}
    if not lm_available:
        grid.pop("lm_margin")
        skipped.append("Không quét lm_margin: thiếu KenLM.")
    if not lexical:
        skipped.append("Không quét lexicon_gate=true: thiếu từ điển.")
    result, seen = [], set()
    for values in itertools.product(*grid.values()):
        entry = dict(zip(grid, values))
        k = entry.pop("trim_k")
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("trim_k phải là số nguyên không âm")
        config = GuardConfig(**entry)
        if not isinstance(config.lexicon_gate, bool):
            raise ValueError("lexicon_gate phải là boolean")
        if config.lexicon_gate and not lexical:
            continue
        if not config.lexicon_gate:
            config = dataclasses.replace(config, confidence_threshold=60.0, lm_margin=0.0)
        if (not 0 <= number(config.theta_sim) <= 1 or number(config.theta_len) < 0
                or isinstance(config.k_abs, bool) or not isinstance(config.k_abs, int)
                or config.k_abs < 0 or number(config.k_rel) < 0
                or not 0 <= number(config.confidence_threshold) <= 100):
            raise ValueError("Ngưỡng guard ngoài miền hợp lệ")
        number(config.lm_margin)
        key = config, k
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result, skipped


def select_language(rows: dict, system: str, lang: str, candidates: list[tuple],
                    processing: ev.Processing, data: dict) -> tuple[dict, dict]:
    seeds = sorted({key[1] for key in rows if key[0] == system and key[2] == lang
                    and key[3] in ("light", "heavy")})
    if not seeds:
        return unavailable("Không có chỉ số val của hệ thống"), {}
    if system in THREE_SEEDS and not {1, 2, 3} <= set(seeds):
        return unavailable("Thiếu ba seed val đã định trước", seeds=seeds), {}
    if system == "GR-S2S" and seeds != [1]:
        return unavailable("GR-S2S cần seed 1"), {}
    keys = [(system, seed, lang, noise) for seed in seeds for noise in ("light", "heavy")]
    if any(key not in rows for key in keys):
        return unavailable("Thiếu ô val light/heavy của một hoặc nhiều seed", seeds=seeds), {}
    try:
        post_configs = []
        for key in keys:
            number(rows[key]["variants"]["raw"]["metrics"]["cer"])
            data[key] = val_data(rows[key], processing.prompt_texts)
            post_configs.append(dataclasses.replace(PostprocessConfig(
                **rows[key]["variants"]["raw"]["postprocess_config"]), trim_k=8))
        if any(c != post_configs[0] for c in post_configs):
            return unavailable("Các seed/ô val dùng cấu hình hậu xử lý khác nhau ngoài trim_k"), {}
    except (KeyError, OSError, TypeError, ValueError, ev.EvaluationError) as exc:
        return unavailable(f"Không thể chấm lưới val: {exc}"), {}
    raw_cache = {}
    trials, outputs = [], {}
    for config, k in candidates:
        outcomes, texts_by_key = {}, {}
        post = dataclasses.replace(post_configs[0], trim_k=k)
        for key in keys:
            gold, preds = data[key]
            sources, targets = [g.source for g in gold], [g.target for g in gold]
            cache_key = key, k
            if cache_key not in raw_cache:
                raw_cache[cache_key] = ev.run_variant(
                    "raw", sources, preds, lang,
                    dataclasses.replace(processing, postprocess_config=post,
                                        prompt_texts=row_prompts(rows[key], processing.prompt_texts))).texts
            texts = [apply_guard(s, p, lang, config, lexicon=processing.lexicon,
                                 lm_score=processing.lm_score).text
                     for s, p in zip(sources, raw_cache[cache_key])]
            outcomes[key] = mv.line_outcomes(texts, sources, targets)
            texts_by_key[key] = texts
        clean = [outcomes[key]["clean_corrupted_rate"] for key in keys if key[3] == "light"]
        if any(not math.isfinite(c) for c in clean):
            return unavailable("Không có dòng đúng để tính CleanCorr light"), {}
        trial = {"guard_config": dataclasses.asdict(config), "trim_k": k,
                 "cer": mean(v["cer"] for v in outcomes.values()),
                 "clean_light": mean(clean),
                 "cells": {f"s{key[1]}/{key[3]}": {
                     "cer": value["cer"], "clean_corrupted": value["clean_corrupted"],
                     "n_clean": value["n_clean"]} for key, value in outcomes.items()}}
        trial["eligible"] = trial["clean_light"] <= 0.02
        trials.append(trial)
        rank = (not trial["eligible"], trial["cer"] if trial["eligible"] else trial["clean_light"],
                0 if trial["eligible"] else trial["cer"])
        if not outputs or rank < outputs["rank"]:
            outputs = {"trial": trial, "texts": texts_by_key, "rank": rank}
    if not outputs:
        return unavailable("Lưới không có cấu hình để chấm", trials=trials), {}
    best = outputs["trial"]
    baseline = mean(mv.line_outcomes(raw_cache[key, best["trim_k"]],
                    [g.source for g in data[key][0]], [g.target for g in data[key][0]])["cer"] for key in keys)
    return {"status": "computed", **best, "constraint_met": best["eligible"], "raw_cer": baseline,
            "raw_cer_default": mean(rows[key]["variants"]["raw"]["metrics"]["cer"] for key in keys),
            "postprocess_config": dataclasses.asdict(dataclasses.replace(post_configs[0], trim_k=best["trim_k"])),
            "cer_reduction": baseline - best["cer"], "seeds": seeds,
            "tie_rule": "Ưu tiên đạt CleanCorr rồi CER; nếu không đạt: CleanCorr rồi CER; hòa giữ điểm đầu.",
            "trials": trials}, outputs["texts"]


def select_main(candidates: dict[str, dict]) -> dict:
    if any(s not in candidates for s in ("S2S-B", "LLM-0.8")):
        return unavailable("Cần đủ bốn ô và ba seed của cả hai hệ thống chính")
    eligible = [s for s, c in candidates.items() if c["clean_max"] <= 0.02]
    chosen = min(eligible or candidates,
                 key=lambda s: (candidates[s]["cer"] if eligible else candidates[s]["clean_max"],
                                s != "S2S-B"))
    return {"status": "computed", "system": chosen, "candidates": candidates,
            "reason": ("CER thấp nhất trong các hệ thống đạt CleanCorr."
                       if eligible else "Cả hai vi phạm; chọn CleanCorr lớn nhất theo ngôn ngữ thấp hơn."),
            "tie_rule": "Bằng nhau chọn S2S-B+G."}


def application_seed(cers: dict[int, float]) -> dict:
    if set(cers) != {1, 2, 3}:
        return unavailable("Seed ứng dụng cần đúng ba seed 1, 2, 3")
    seed = sorted(cers, key=lambda s: (cers[s], s))[1]
    return {"status": "computed", "seed": seed, "cer_by_seed": cers,
            "tie_rule": "Sắp theo CER rồi số seed; lấy phần tử giữa."}


def select_tau(entries: list[dict], system: str, seed: int) -> dict:
    trials = []
    for row in entries:
        if (row.get("split") != "val" or row.get("official_test")
                or evidence_system(row.get("system")) != system or row.get("seed") != seed):
            continue
        docs = row.get("documents", {})
        if not docs:
            continue
        k = [number(d["successes"]) for d in docs.values()]
        n = [number(d["trials"]) for d in docs.values()]
        if any(v < 0 or v > m for v, m in zip(k, n)):
            raise ValueError("Số đếm P_auto không hợp lệ")
        if not sum(n):
            continue
        deff = stats.proportion_design_effect(k, n, list(docs))
        lower = stats.clopper_pearson_lower(sum(k), sum(n), deff=deff)
        tau = number(row["tau"])
        if not 0 <= tau <= 1:
            raise ValueError("τ phải trong [0, 1]")
        trials.append({"tau": tau, "successes": sum(k), "n": sum(n), "deff": deff,
                       "effective_n": sum(n) / deff, "p_auto": sum(k) / sum(n),
                       "lower_95": lower})
    trials.sort(key=lambda t: t["tau"])
    if len({t["tau"] for t in trials}) != len(trials):
        raise ValueError("Trùng ngưỡng τ")
    passing = [t for t in trials if t["lower_95"] >= 0.95]
    if not passing:
        return unavailable("Thiếu số đếm quyết định tự áp dụng trên val hoặc không ngưỡng nào đạt cận 0,95",
                           trials=trials)
    return {"status": "computed", **passing[0], "system": system, "seed": seed,
            "trials": trials}


def evidence_system(name) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    return av.system_identity(name.strip().removesuffix("+G").removesuffix("+g"))[0]


def select_grammar(entries: list[dict]) -> dict:
    grouped = defaultdict(dict)
    for row in entries:
        if (row.get("split") == "fingram_dev" and evidence_system(row.get("system")) == "GR-S2S"
                and not row.get("official_test") and row.get("lang") in ("vi", "en")):
            threshold, lang = number(row["threshold"]), row["lang"]
            if not 0 <= threshold <= 1:
                raise ValueError("Ngưỡng ngữ pháp phải trong [0, 1]")
            if lang in grouped[threshold]:
                raise ValueError("Trùng số đếm FinGram dev")
            grouped[threshold][lang] = row
    trials = []
    for threshold, langs in sorted(grouped.items()):
        if set(langs) != {"vi", "en"}:
            continue
        counts = {key: sum(number(r[key]) for r in langs.values())
                  for key in ("tp", "fp", "fn", "false_alarms", "correct_sentences")}
        if any(v < 0 for v in counts.values()) or any(
                r["false_alarms"] > r["correct_sentences"] for r in langs.values()):
            raise ValueError("Số đếm FinGram dev không hợp lệ")
        if not counts["correct_sentences"]:
            continue
        counts["f05"] = av.grammar_f05([counts[key] for key in ("tp", "fp", "fn")])
        counts["false_alarm_rate"] = counts["false_alarms"] / counts["correct_sentences"]
        trials.append({"threshold": threshold, **counts})
    passing = [t for t in trials if t["false_alarm_rate"] <= 0.05]
    if not passing:
        return unavailable("Thiếu số đếm M2/ERRANT theo ngưỡng chung trên FinGram dev hoặc không ngưỡng nào đạt",
                           system="GR-S2S", trials=trials)
    best = min(passing, key=lambda t: (-t["f05"], t["threshold"]))
    return {"status": "computed", "system": "GR-S2S", **best, "trials": trials,
            "tie_rule": "F0.5 bằng nhau: ngưỡng nhỏ hơn.",
            "reason": "GRAM là GR-S2S theo sửa đổi lần 8; GR-LLM đã cắt."}


def select_baselines(entries: list[dict]) -> dict:
    candidates, chosen = {}, {}
    for lang in ("vi", "en"):
        values = []
        seen = set()
        for row in entries:
            if (row.get("split") != "fingram_dev" or row.get("lang") != lang
                    or row.get("zero_shot") is not True or row.get("official_test")):
                continue
            f05 = number(row["f05"])
            name = row.get("system")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Baseline cần tên hệ thống không rỗng")
            identity = evidence_system(name)
            if identity in seen:
                raise ValueError(f"Trùng baseline FinGram dev: {lang}/{name}")
            seen.add(identity)
            if not 0 <= f05 <= 1:
                raise ValueError("F0.5 phải trong [0, 1]")
            values.append({"system": row["system"], "f05": f05})
        candidates[lang] = values
        if values:
            chosen[lang] = min(values, key=lambda r: (-r["f05"], r["system"]))["system"]
    if len(chosen) != 2:
        return unavailable("Thiếu F0.5 FinGram dev của baseline zero-shot theo ngôn ngữ",
                           systems=chosen, candidates=candidates)
    return {"status": "computed", "systems": chosen, "candidates": candidates,
            "tie_rule": "F0.5 bằng nhau: thứ tự tên hệ thống."}


def replacement(data: dict, texts: dict, draws: int = 2000) -> dict:
    cells = {}
    rng = np.random.default_rng(0)
    for lang, noise in CELLS:
        keys = [(s, 1, lang, noise) for s in ("GR-S2S", "S2S-B")]
        if any(k not in data or k not in texts for k in keys):
            return unavailable("Thiếu đầu ra val +G đã chọn của GR-S2S hoặc S2S-B seed 1")
        gr, base = [data[k][0] for k in keys]
        if gr != base:
            return unavailable("Hai hệ thống không có cùng dòng gold val")
        src, tgt = [g.source for g in gr], [g.target for g in gr]
        a, b = [mv.line_outcomes(texts[k], src, tgt) for k in keys]
        if any(not math.isfinite(v["clean_corrupted_rate"]) for v in (a, b)):
            return unavailable("Thiếu dòng đúng để kiểm tra CleanCorr thay thế")
        errors = np.array(a["line_e_h"]) - np.array(b["line_e_h"])
        lengths = np.array(a["line_target_len"])
        labels = np.array([ev.company_of(g.doc_id) for g in gr])
        groups = [np.flatnonzero(labels == c) for c in sorted(set(labels))]
        boot = []
        for _ in range(draws):
            idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
            boot.append(float(errors[idx].sum() / lengths[idx].sum()))
        upper = float(np.quantile(boot, 0.95))
        margin = max(0.0005, 0.05 * (b["cer_src"] - b["cer"]))
        nums = [mv.number_fidelity(texts[k], src, tgt, lang) for k in keys]
        checks = {"cer": upper < margin,
                  "worse_rate": a["worse_rate"] - b["worse_rate"] <= 0.01 + 1e-12,
                  "clean_corr": a["clean_corrupted_rate"] - b["clean_corrupted_rate"] <= 0.01 + 1e-12,
                  "num_broken": nums[0]["num_broken"] <= nums[1]["num_broken"],
                  "value_change": nums[0]["num_value_change_introduced"] == 0}
        cells[f"{lang}/{noise}"] = {
            "delta_cer": a["cer"] - b["cer"], "upper_95": upper, "margin": margin,
            "cer_src": b["cer_src"], "cer_s2s_b": b["cer"],
            "worse_rate_delta": a["worse_rate"] - b["worse_rate"],
            "clean_corr_delta": a["clean_corrupted_rate"] - b["clean_corrupted_rate"],
            "num_broken_gr": nums[0]["num_broken"], "num_broken_s2s_b": nums[1]["num_broken"],
            "value_change_introduced": nums[0]["num_value_change_introduced"], "checks": checks}
    return {"status": "computed", "replace": all(all(c["checks"].values()) for c in cells.values()),
            "cells": cells, "draws": draws, "bootstrap_seed": 0,
            "method": "Bootstrap ghép cặp theo dòng, lấy mẫu riêng trong từng doanh nghiệp; phân vị 95%."}


def select(metrics_dir: Path, out: Path, grid: dict, evidence: dict,
           processing: ev.Processing, collected: Path, draws: int = 2000,
           prompt_files: tuple[Path, ...] = ()) -> dict:
    assert_v2_path(out)
    rows = load_val(metrics_dir)
    candidates, skipped = grid_configs(grid, processing.lexicon is not None, processing.lm_score is not None)
    active_grid = {key: values for key, values in grid.items() if key != "confidence_threshold"
                   and (key != "lm_margin" or processing.lm_score is not None)}
    if processing.lexicon is None:
        active_grid["lexicon_gate"] = [v for v in grid["lexicon_gate"] if v is False]
    result = {"grid": active_grid, "requested_grid": grid,
              "grid_note": "Giá trị số do lưới thực thi quy định; mục 6 chỉ đăng ký tên ngưỡng.",
              "skipped": skipped, "systems": {}, "units": "Tỷ lệ, không phải điểm phần trăm."}
    data, texts, selected = {}, {}, {}
    for system in sorted({key[0] for key in rows}):
        choices = {}
        for lang in ("vi", "en"):
            choice, outputs = select_language(rows, system, lang, candidates, processing, data)
            choices[lang] = choice
            texts.update(outputs)
        result["systems"][system] = choices
        computed = {lang: c for lang, c in choices.items() if c["status"] == "computed"}
        if computed:
            selected[system] = computed
    main_candidates = {}
    for system in ("S2S-B", "LLM-0.8"):
        if system in selected and set(selected[system]) == {"vi", "en"}:
            choices = selected[system]
            main_candidates[system] = {"cer": mean(c["cer"] for c in choices.values()),
                                       "clean_max": max(c["clean_light"] for c in choices.values())}
    result["main"] = select_main(main_candidates)
    chosen = result["main"].get("system")
    cers = {}
    if chosen:
        for seed in (1, 2, 3):
            cers[seed] = mean(mv.line_outcomes(
                texts[chosen, seed, lang, noise],
                [g.source for g in data[chosen, seed, lang, noise][0]],
                [g.target for g in data[chosen, seed, lang, noise][0]])["cer"] for lang, noise in CELLS)
    result["application_seed"] = application_seed(cers)
    seed = result["application_seed"].get("seed")
    result["gram"] = select_grammar(evidence.get("grammar", []))
    result["gr_s2s_replacement"] = replacement(data, texts, draws)
    application = ({"status": "computed", "system": chosen, "seed": seed} if chosen and seed
                   else unavailable("Chưa chọn được hệ thống/seed ứng dụng"))
    if chosen == "S2S-B" and result["gr_s2s_replacement"].get("replace"):
        application = {"status": "computed", "system": "GR-S2S", "seed": 1}
    result["application"] = application
    result["rq6"] = (select_tau(evidence.get("rq6", []), application["system"], application["seed"]) if chosen and seed
                     else unavailable("Chưa chọn được hệ thống/seed ứng dụng"))
    result["training_choices"] = unavailable(
        "Checkpoint/lr do job huấn luyện chọn; bản lite không quét lr theo lần 8. Không chọn lại từ test.")
    result["grammar_baselines"] = select_baselines(evidence.get("baseline_dev", []))
    result["official_test_commands"] = []
    out.mkdir(parents=True, exist_ok=True)
    score_dir = out / "metrics/selected"
    score_dir.mkdir(parents=True, exist_ok=True)
    if any(score_dir.iterdir()):
        raise ValueError(f"{score_dir} phải rỗng để tránh chỉ số cũ")
    for key, row in rows.items():
        if key[2] not in selected.get(key[0], {}):
            variants = {name: block for name, block in row["variants"].items()
                        if not name.startswith("guard")}
            ev.write_record({**row, "variants": variants}, score_dir)
    for system, choices in selected.items():
        slug = system.lower()
        guard_path, post_path = out / f"guards/{slug}.json", out / f"postprocess/{slug}.json"
        guard_path.parent.mkdir(parents=True, exist_ok=True)
        post_path.parent.mkdir(parents=True, exist_ok=True)
        av.write_json(guard_path, {lang: c["guard_config"] for lang, c in choices.items()})
        av.write_json(post_path, {lang: c["postprocess_config"] for lang, c in choices.items()})
        for lang in choices:
            config = dataclasses.replace(processing, variants=("raw", "guard", "raw_notrim", "guard_notrim"),
                guard_config=GuardConfig(**choices[lang]["guard_config"]),
                postprocess_config=PostprocessConfig(**json.loads(post_path.read_text(encoding="utf-8"))[lang]))
            for key, row in rows.items():
                if key[0] != system or key[2] != lang:
                    continue
                if key[3] not in ("light", "heavy"):
                    continue
                cell_config = dataclasses.replace(config, prompt_texts=row_prompts(row, processing.prompt_texts))
                pred_path = Path(row["pred_file"])
                if not pred_path.is_absolute():
                    pred_path = ev.ROOT / pred_path
                terms_path = Path(row["terms_file"]) if row.get("terms_file") else None
                if terms_path and not terms_path.is_absolute():
                    terms_path = ev.ROOT / terms_path
                if terms_path and ev.provenance.file_hash(terms_path) != row.get("terms_sha256"):
                    raise ValueError("Hash thuật ngữ khác lần chấm val")
                record = ev.evaluate_file(ev.parse_pred_file(pred_path), ev.GOLD_SPLITS["val"],
                                          processing=cell_config, terms_path=terms_path)
                ev.write_record(record, score_dir)
    for system in sorted({key[0] for key in rows}):
        slug = system.lower()
        for split_dir in sorted((collected / "test").glob("*")):
            if split_dir.name in ("fingram_test", "rq3b", "l1_current"):
                continue
            for lang in ("vi", "en"):
                files = [current_prediction(p) for p in sorted(split_dir.glob(f"*_{lang}_*.jsonl"))
                         if av.system_identity(ev.parse_pred_file(p).system, split_dir.name)[0] == system]
                if not files:
                    continue
                command = ["-X", "utf8", "src/evaluate_v2.py", "--split", split_dir.name,
                       "--official_test", "--pred", *(str(p) for p in files),
                       "--variants", "raw", "guard", "raw_notrim", "guard_notrim",
                       "--metrics_dir", str(score_dir), "--summary", str(out / "summary_selected.csv")]
                if lang in selected.get(system, {}):
                    command += ["--guard_config", str(out / f"guards/{slug}.json"),
                                "--postprocess_config", str(out / f"postprocess/{slug}.json")]
                else:
                    start = command.index("--variants") + 1
                    command[start:start + 4] = ["raw", "raw_notrim"]
                for option, field in (("--lexicon", "lexicon_file"), ("--kenlm", "kenlm_file")):
                    if processing.guard_inputs.get(field):
                        command += [option, processing.guard_inputs[field]]
                val_rows = [r for key, r in rows.items() if key[0] == system and key[2] == lang]
                hashes = {tuple(r.get("prompt_sha256", [])) for r in val_rows}
                if len(hashes) > 1:
                    raise ValueError(f"{system}/{lang}: các ô val dùng prompt khác nhau")
                required_hashes = next(iter(hashes), ())
                paths_by_hash = {ev.text_hash(p.read_text(encoding="utf-8")): p for p in prompt_files}
                if any(h not in paths_by_hash for h in required_hashes):
                    raise ValueError(f"{system}/{lang}: thiếu đường dẫn prompt cho lệnh test")
                if required_hashes:
                    command += ["--prompt", *(str(paths_by_hash[h]) for h in required_hashes)]
                terms_file = val_rows[0].get("terms_file") if val_rows else None
                command += ["--terms", terms_file] if terms_file else ["--no_terms"]
                result["official_test_commands"].append(command)
    fingram = collected / "test/fingram_test"
    for path in sorted(fingram.glob("*.jsonl")):
        info = ev.parse_pred_file(path)
        system = av.system_identity(info.system, "fingram_test")[0]
        is_gram = system == "GR-S2S" and result["gram"]["status"] == "computed"
        baseline = result["grammar_baselines"]
        is_baseline = (baseline["status"] == "computed"
                       and system == evidence_system(baseline["systems"].get(info.lang)))
        if not (is_gram or is_baseline):
            continue
        command = ["-X", "utf8", "src/gec_eval.py", "--split", "test", "--official_test",
                   "--lang", info.lang, "--pred", str(path),
                   "--out", str(score_dir / (path.stem + ".gec.json"))]
        if is_gram:
            command += ["--threshold", str(result["gram"]["threshold"])]
            score_name = f"{info.system}_{info.lang}.scores.jsonl"
            scores = sorted(p for p in (collected / "artifacts").rglob("*.scores.jsonl")
                            if p.name.removeprefix("lite-") == score_name)
            if len({ev.provenance.file_hash(p) for p in scores}) > 1:
                raise ValueError(f"{path}: trùng file điểm ngữ pháp")
            if scores:
                command += ["--scores", str(scores[0])]
        result["official_test_commands"].append(command)
    ev.build_summary(score_dir, out / "summary_selected.csv")
    meta = {"main": chosen, "application_seed": seed, "application": application}
    if result["grammar_baselines"]["status"] == "computed":
        meta["baselines"] = result["grammar_baselines"]["systems"]
    arm_seeds = [{key[1] for key in rows if key[0] == arm and key[2:] == ("vi", "heavy")}
                 for arm in ("A1", "A2")]
    if any(arm_seeds):
        if arm_seeds[0] == arm_seeds[1] and len(arm_seeds[0]) in (5, 6, 8):
            meta["d1_pairs"] = len(arm_seeds[0])
        if "d1_pairs" in evidence and evidence["d1_pairs"] != meta.get("d1_pairs"):
            raise ValueError("Số cặp D1 đã khóa khác các cặp val hoàn tất")
    if "g2_cut" in evidence:
        if not isinstance(evidence["g2_cut"], bool):
            raise ValueError("g2_cut phải là boolean")
        meta["g2_cut"] = evidence["g2_cut"]
    if result["gram"]["status"] == "computed":
        meta.update(gram="GR-S2S", grammar_threshold=result["gram"]["threshold"])
    metadata_dir = score_dir / "selection"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    av.write_json(metadata_dir / "analysis_inputs.json", meta)
    av.write_json(out / "selections_v2.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metrics_dir", type=Path, default=RESULTS_V2 / "metrics/val")
    parser.add_argument("--out", type=Path, default=RESULTS_V2)
    parser.add_argument("--collected", type=Path, default=RESULTS_V2 / "evaluation")
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--lexicon", type=Path)
    parser.add_argument("--kenlm", type=Path)
    parser.add_argument("--prompt", type=Path, nargs="*", default=[])
    parser.add_argument("--bootstrap_draws", type=int, default=2000)
    args = parser.parse_args(argv)
    try:
        if args.bootstrap_draws < 1:
            raise ValueError("Số lượt bootstrap phải dương")
        def read(path):
            return json.loads(path.read_text(encoding="utf-8"))

        grid = {**DEFAULT_GRID, **(read(args.grid) if args.grid else {})}
        evidence = read(args.evidence) if args.evidence else {}
        processing = ev.Processing(
            lexicon=ev.load_lexicon(args.lexicon) if args.lexicon else None,
            lm_score=ev.load_kenlm(args.kenlm) if args.kenlm else None,
            prompt_texts=tuple(p.read_text(encoding="utf-8") for p in args.prompt),
            guard_inputs={"lexicon_file": ev.display_path(args.lexicon) if args.lexicon else None,
                          "lexicon_sha256": ev.provenance.file_hash(args.lexicon) if args.lexicon else None,
                          "kenlm_file": ev.display_path(args.kenlm) if args.kenlm else None,
                          "kenlm_sha256": ev.provenance.stream_hash(args.kenlm) if args.kenlm else None})
        select(args.metrics_dir, args.out, grid, evidence, processing, args.collected,
               args.bootstrap_draws, tuple(args.prompt))
    except (KeyError, OSError, TypeError, ValueError, ev.EvaluationError) as exc:
        print(f"Lỗi chọn trên val: {exc}", file=sys.stderr)
        return 1
    print(f"Đã ghi {args.out / 'selections_v2.json'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
