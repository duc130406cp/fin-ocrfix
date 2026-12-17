import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin2.ocr_pairs import DPI_RANGE, align_rows, keep_pair, page_params  # noqa: E402


def word(text, x, y, w=40, h=20):
    return {"text": text, "x": x, "y": y, "width": w, "height": h, "conf": 90.0}


def test_align_rows_takes_pdf_words_inside_the_ocr_row():
    ocr_rows = [[word("Tong", 0, 0), word("cong", 50, 0)], [word("Tien", 0, 100)]]
    pdf = [(0, 2, 38, 18, "Tổng"), (52, 2, 88, 18, "cộng"), (0, 102, 38, 118, "Tiền"),
           (0, 50, 38, 66, "khác")]
    assert align_rows(ocr_rows, pdf) == [("Tong cong", "Tổng cộng"), ("Tien", "Tiền")]


def test_align_rows_skips_rows_spanning_two_pdf_lines():
    ocr_rows = [[word("a", 0, 0, h=40)]]
    pdf = [(0, 0, 10, 8, "dòng"), (0, 30, 10, 38, "khác")]
    assert align_rows(ocr_rows, pdf) == []


def test_keep_pair_rejects_inserted_words_and_keeps_mark_errors():
    assert keep_pair("năng Iai. Ngoài việc", "năng lai. Ngoài việc")
    assert keep_pair("trách nêu trên", "trách nêu trên.")
    assert not keep_pair("LAO ĐỘNG của Tổng", "LAO ĐỘNG ĐỘNG của Tổng")
    assert not keep_pair("1.234.567", "1.234.567")
    assert not keep_pair("hoàn toàn khác", "một câu khác hẳn")


def test_page_params_never_rotate_and_stay_in_range():
    for seed in range(20):
        params = page_params(random.Random(seed))
        assert params["rotation_degrees"] == 0.0
        assert DPI_RANGE[0] <= params["dpi"] <= DPI_RANGE[1]


def test_finetune_mix_splits_documents_and_balances_v2():
    from fin2 import finetune_data as fd

    pairs = [{"id": f"D{d}-p1-{i}", "doc_id": f"D{d}", "lang": "vi", "source": "a", "target": "b" if i % 2 else "a"}
             for d in range(40) for i in range(5)]
    v2 = {lang: [{"id": f"{lang}{i}", "split": "train", "doc_id": f"C{i % 5}_2024_BCTN_VI", "source": "x",
                  "target": "y"} for i in range(500)] for lang in ("vi", "en")}
    tickers = {f"D{d}": f"T{d}" for d in range(40)}
    mixed, val, stats = fd.build(pairs, v2, tickers, blocked={"ZZZ"}, v3_eval={"C0"})
    sampled = {r["id"][3:] for r in mixed if r["id"].startswith("v2_")}
    v2_doc = {r["id"]: r["doc_id"] for rows in v2.values() for r in rows}
    assert sampled and not any(v2_doc[i].startswith("C0_") for i in sampled)
    assert stats["v2_rows_excluded_by_company"]["C0"] == 200
    selection = set(stats["selection_documents"])
    assert selection and all(p["doc_id"] not in selection for p in pairs if f"v3_{p['id']}" in {r["id"] for r in mixed})
    assert {r["id"] for r in val}.isdisjoint(r["id"] for r in mixed)
    real = stats["train_real_pairs"]
    assert stats["mix_by_origin"] == {"v3": real, "v2": round(real * 0.7) + round(real * 0.3)}
    try:
        fd.build(pairs, v2, tickers, blocked={"T0"})
    except ValueError:
        pass
    else:
        raise AssertionError("pairs from an evaluation company must be refused")


def test_ocr_compare_is_negative_when_engine_makes_fewer_errors():
    from fin2.ocr_compare import compare

    rows = [{"id": f"scan_{c}_vi_p001_l{i:03d}", "target": "Tổng cộng 1.234"} for c in "ABCD" for i in range(3)]
    good = [row["target"] for row in rows]
    bad = ["Tong cong 1.24" for _ in rows]
    result = compare(rows, good, bad)
    assert result["delta_cer"] < 0
    assert result["clusters"] == 4
    assert result["line_errors"][0] == 0


def test_finetune_pairs_must_keep_the_same_digits():
    from fin2.finetune_data import same_numbers

    assert not same_numbers("Lãi cơ bản trên cổ phiếu 1.910 321", "Lãi cơ bản trên cổ phiếu 70 42 1.910 321")
    assert not same_numbers("ngày 31/ và 31/12/2024", "ngày 31/12/2023 và 31/12/2024")
    assert same_numbers("Năm 2O24 lãi l.910", "Năm 2024 lãi 1.910")
    assert same_numbers("Doanh thu 1,910", "Doanh thu 1.910")
    assert same_numbers("of7 members", "of 7 members")
    assert not same_numbers("lãi100", "lãi 1.100")
    assert not same_numbers("l,l1", "111")


def test_finetune_ingest_applies_the_registered_rule(tmp_path, monkeypatch):
    import copy
    import json
    import subprocess
    import zipfile

    from fin2 import finetune_ingest as fi

    config = json.loads(fi.CONFIG.read_text(encoding="utf-8"))
    monkeypatch.setattr(fi, "DATA_ROOT", tmp_path)
    val_files = [tmp_path / name for name in config["training"]["val"]]
    for index, path in enumerate([*val_files, tmp_path / "data/v3/finetune/train_mix.jsonl"]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps({"source": f"a{index}{k}", "target": "b"}) + "\n" for k in range(3 + index)),
                        encoding="utf-8")
    base = json.loads(fi.BEFORE.read_text(encoding="utf-8"))
    tuned = copy.deepcopy(base)
    decision = base["summary"]["decision_slice"]
    tuned["slices"][decision]["byt5_guarded"]["cer"] -= 0.01
    commit = subprocess.run(["git", "-C", str(fi.ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True, check=True).stdout.strip()
    files = {
        "byt5_decision_b_base.json": base, "byt5_decision_b_finetuned.json": tuned,
        "training_manifest.json": {
            "train_data": {"files": [{"name": "train_mix.jsonl", "sha256": config["data"]["sha256"]["train_mix.jsonl"]}],
                           "fraction": None, "splits": None,
                           "examples_before_filter": fi.count_lines(tmp_path / "data/v3/finetune/train_mix.jsonl")},
            "val_data": {"files": [{"name": path.name, "sha256": fi.sha256(path)} for path in val_files],
                         "records": sum(fi.count_lines(path) for path in val_files)},
            "args": {"limit_train": None, "limit_val": None},
            "selection": {"best_step": 300},
            "recipe": {"max_examples": None, "effective_batch": 64,
                       **{key: config["training"][key] for key in ("lr", "epochs", "seed", "precision",
                                                                   "eval_every", "early_stopping_patience")}}},
        "prep_manifest.json": {"commit": commit, "model": {"revision": config["base_model"]["revision"]}},
        "finetune_byt5_config.json": config, "timing.json": {"train_minutes": 1.0},
    }

    def pack(name, payload):
        path = tmp_path / name
        with zipfile.ZipFile(path, "w") as archive:
            for key, value in payload.items():
                archive.writestr(key, json.dumps(value))
        return path

    out = tmp_path / "result.json"
    fi.main([str(pack("good.zip", files)), "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["adopted"] and result["base_reproduces_before"]

    drifted = copy.deepcopy(base)
    drifted["slices"]["val_vi"]["byt5_guarded"]["cer"] += 0.004
    files["byt5_decision_b_base.json"] = drifted
    tuned["slices"]["val_vi"]["byt5_guarded"]["cer"] += 0.003
    fi.main([str(pack("drift.zip", files)), "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    assert not result["adopted"] and not result["base_reproduces_before"]
    assert result["same_hardware_comparison"]["val_vi_within_tolerance"]
    files["byt5_decision_b_base.json"] = base
    tuned["slices"]["val_vi"]["byt5_guarded"]["cer"] = base["slices"]["val_vi"]["byt5_guarded"]["cer"]

    tuned["slices"]["val_vi"]["byt5_guarded"]["cer"] = round(base["slices"]["val_vi"]["byt5_guarded"]["cer"] + 0.002, 4)
    vi, en = (tuned["slices"][name]["byt5_guarded"] for name in fi.CLEAN)
    vi["changed_rate"] += 1 / vi["n"]
    en["changed_rate"] -= 1 / en["n"]
    fi.main([str(pack("edge.zip", files)), "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))["adopted"]

    vi["changed_rate"] += 1 / vi["n"]
    fi.main([str(pack("worse.zip", files)), "--out", str(out)])
    assert not json.loads(out.read_text(encoding="utf-8"))["adopted"]

    files["training_manifest.json"]["recipe"]["max_examples"] = 256
    try:
        fi.main([str(pack("trial.zip", files)), "--out", str(out)])
    except SystemExit as exc:
        assert "không khớp" in str(exc)
    else:
        raise AssertionError("trial run accepted")
    files["training_manifest.json"]["recipe"]["max_examples"] = None
    files["training_manifest.json"]["args"]["limit_train"] = 256
    try:
        fi.main([str(pack("limited.zip", files)), "--out", str(out)])
    except SystemExit as exc:
        assert "không khớp" in str(exc)
    else:
        raise AssertionError("limited training set accepted")
    files["training_manifest.json"]["args"]["limit_train"] = None

    files["training_manifest.json"]["train_data"]["files"][0]["sha256"] = "0" * 64
    try:
        fi.main([str(pack("wrong.zip", files)), "--out", str(out)])
    except SystemExit as exc:
        assert "không khớp" in str(exc)
    else:
        raise AssertionError("wrong training data accepted")
