"""Kiểm thử rà soát bằng chuỗi và độ tin cậy giả, không dùng mô hình."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review import (DEFAULT_CONFIG, apply_decisions, load_config, rebuild_text, review_edits,
                    scores_for_edits, split_edits)


@pytest.mark.parametrize("source,prediction,kind", [
    ("vôi", "với", "Dấu"),
    ("cornpany", "company", "Ký tự"),
    ("2O24", "2024", "Số"),
    ("annualreport", "annual report", "Tách-gộp"),
    ("doanhthu", "doanh thu", "Tách-gộp"),
    ("the company", "the large company", "Thiếu-thừa"),
    ("cash flow", "cash flows", "Thuật ngữ"),
    ("EBITDA", "EBITA", "Thuật ngữ"),
])
def test_edit_types(source, prediction, kind):
    assert review_edits(source, prediction)[0]["type"] == kind


def evidence(source, confidence=20):
    return [{"text": word, "conf": confidence} for word in source.split()]


@pytest.mark.parametrize("source,prediction,mode,flag", [
    ("2O24", "2024", "ocr", "touches_number"),
    ("1,250", "1.250", "ocr", "touches_number"),
    ("91B", "918", "ocr", "touches_number"),
    ("ty", "tỷ", "ocr", "touches_unit"),
    ("USD", "VND", "ocr", "touches_unit"),
    ("10%", "10", "ocr", "touches_number"),
    ("BCTC", "báo cáo tài chính", "ocr", "touches_abbreviation"),
    ("EBITDA", "EBITA", "ocr", "touches_abbreviation"),
    ("eps", "earnings per share", "ocr", "touches_abbreviation"),
    ("cổ phiếu", "cò phiếu", "ocr", "touches_unit"),
    ("a company", "the company", "grammar", None),
])
def test_protected_edits_never_auto_apply(source, prediction, mode, flag):
    rows = review_edits(source, prediction, mode=mode, words=evidence(source),
                        edit_scores=[1.0] * len(split_edits(source, prediction)))
    assert rows
    assert all(row["decision"] == "pending" for row in rows)
    if flag:
        assert any(row[flag] for row in rows)
    if mode == "grammar":
        assert all(row["type"] == "Ngữ pháp" for row in rows)


def test_auto_decisions_require_available_evidence_and_guard():
    source, prediction = "thuan", "thuần"
    row = review_edits(source, prediction, words=evidence(source), edit_scores=[0.99])[0]
    assert row["decision"] == "auto_apply"
    assert row["ocr_confidences"] == [20]
    assert row["ocr_confidence"] == {"min": 20, "mean": 20}
    assert review_edits(source, prediction)[0]["decision"] == "pending"
    assert review_edits(source, prediction, edit_scores=[0.99])[0]["decision"] == "pending"
    assert review_edits(source, prediction, words=evidence(source, 95), edit_scores=[0.99])[0]["decision"] == "pending"
    assert review_edits(source, prediction, edit_scores=[0.01])[0]["decision"] == "auto_reject"
    assert review_edits("Revenue grew", "Revenue grew.")[0]["decision"] == "auto_reject"
    assert review_edits("thuan", "unrelated output")[0]["decision"] == "auto_reject"


def test_covered_words_and_model_logprob():
    rows = review_edits("aa bb cc", "aa dd ee", words=[
        {"text": "aa", "conf": 90}, {"text": "bb", "conf": 15}, {"text": "cc", "conf": 45},
    ], edit_scores=[{"mean_logprob": math.log(0.8)}])
    assert rows[0]["ocr_confidence"] == {"min": 15, "mean": 30}
    assert rows[0]["model_confidence"] == pytest.approx(0.8)
    missing = review_edits("thuan", "thuần", words=evidence("thuan", -1), edit_scores=[1])[0]
    assert missing["ocr_confidences"] == [None] and missing["decision"] == "pending"
    with pytest.raises(ValueError, match="khớp"):
        review_edits("aa", "bb", words=evidence("wrong"))


def test_deterministic_ids_and_decisions_round_trip_preserve_source():
    source = "  thuan va chi phi 2O24\n\ncuoi dong  "
    prediction = "  thuần va chi phí 2024\n\ncuoi dòng  "
    rows = review_edits(source, prediction)
    assert [r["id"] for r in rows] == [r["id"] for r in review_edits(source, prediction, lang="en")]
    accept = {row["id"]: "accept" for row in rows}
    reject = {row["id"]: "reject" for row in rows}
    assert rebuild_text(source, prediction, accept) == prediction
    assert rebuild_text(source, prediction, reject) == source
    saved = json.loads(json.dumps(accept))
    assert rebuild_text(source, prediction, saved) == prediction
    assert rebuild_text(source, prediction, dict(reversed(list(saved.items())))) == prediction
    assert apply_decisions(source, list(reversed(rows)), saved) == prediction
    for row in rows:
        assert source[row["span"]["start"]:row["span"]["end"]] == row["source"]
    with pytest.raises(ValueError):
        rebuild_text(source, prediction, {"unknown": "accept"})
    with pytest.raises(ValueError):
        rebuild_text(source, prediction, {rows[0]["id"]: "auto_apply"})


def test_independent_line_edits_and_partial_acceptance():
    source, prediction = "thuan\nphi", "thuần\nphí"
    rows = review_edits(source, prediction)
    assert len(rows) == 2
    assert rebuild_text(source, prediction, {rows[1]["id"]: "accept"}) == "thuan\nphí"


def test_config_is_explicit_and_ids_do_not_depend_on_thresholds(tmp_path):
    config = tmp_path / "thresholds.json"
    config.write_text(json.dumps(DEFAULT_CONFIG.__dict__), encoding="utf-8")
    assert load_config(config) == DEFAULT_CONFIG
    source, prediction = "thuan", "thuần"
    first = review_edits(source, prediction, words=evidence(source), edit_scores=[0.99])[0]
    second = review_edits(source, prediction, words=evidence(source), edit_scores=[0.99],
                          config=replace(DEFAULT_CONFIG, model_accept=1.0))[0]
    assert first["id"] == second["id"]
    assert (first["decision"], second["decision"]) == ("auto_apply", "pending")


def test_scores_cover_only_changed_output_and_include_partial_byte_tokens():
    score = {"text": "thuần tot", "char_end": [1, 2, 3, 3, 4, 5, 6, 7, 8, 9],
             "logprobs": [-0.01] * 6 + [-5.0] * 4}
    assert scores_for_edits("thuan tot", "thuần tot", score) == [pytest.approx(math.exp(-0.01))]
    assert scores_for_edits("thuan", "thuần", {"text": "other"}) == [None]
    assert scores_for_edits("the large company", "the company", {"text": "the company"}) == [None]


def test_term_detection_accepts_independent_vocabulary():
    row = review_edits("custom ledger", "custom ledgers", terms={"custom ledger"})[0]
    assert row["type"] == "Thuật ngữ"


def test_review_replay_contract_and_export_round_trip():
    path = Path(__file__).resolve().parents[1] / "demo/fixtures/review-replay.json"
    replay = json.loads(path.read_text(encoding="utf-8"))
    assert review_edits(replay["source"], replay["prediction"]) == replay["review_edits"]
    assert rebuild_text(replay["source"], replay["prediction"], replay["decisions"]) == replay["text"]


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1,
                                    {"mean_logprob": float("nan")}, {"mean_logprob": 0.5}])
def test_invalid_model_confidence_is_rejected(score):
    with pytest.raises(ValueError):
        review_edits("thuan", "thuần", edit_scores=[score])


def test_ocr_confidence_is_forwarded_to_guard(monkeypatch):
    import review

    calls = []
    original = review.apply_guard

    def guard(*args, **kwargs):
        calls.append(kwargs["confidences"])
        return original(*args, **kwargs)

    monkeypatch.setattr(review, "apply_guard", guard)
    review_edits("thuan\nphi", "thuần\nphí", words=evidence("thuan phi", 40))
    assert calls == [[40], [40]]


@pytest.mark.parametrize("source,prediction", [
    ("tang - 1.250 trong nam", "tang 1.250 trong nam"),
    ("tang (1.250 ) trong nam", "tang (1.250 trong nam"),
    ("tang 1.250 trong nam", "tang - 1.250 trong nam"),
    ("lai - 1.250 trong nam", "lai thuan 1.250 trong nam"),
    ("tang 1,250 trong nam", "tang 1.250 trong nam"),
    ("revenue 1.250,5 in year", "revenue 1,250.5 in year"),
    ("tang 12,5% trong nam", "tang 12.5% trong nam"),
    ("ngay 31/12/2O24 trong nam", "ngay 31/12/2024 trong nam"),
    ("mau so B0l-DN trong nam", "mau so B01-DN trong nam"),
    ("mau so B01-DN trong nam", "mau so B01 - DN trong nam"),
    ("tang l5 trong nam", "tang 15 trong nam"),
    ("tang 15 trong nam", "tang l5 trong nam"),
    ("tang ½ trong nam", "tang 1/2 trong nam"),
    ("muc Ⅻ trong nam", "muc XII trong nam"),
])
def test_number_edits_are_never_auto_applied(source, prediction):
    rows = review_edits(source, prediction, words=evidence(source),
                        edit_scores=[1.0] * len(split_edits(source, prediction)))
    assert any(row["touches_number"] for row in rows)
    assert all(row["decision"] != "auto_apply" for row in rows if row["touches_number"])
    assert rebuild_text(source, prediction, words=evidence(source),
                        edit_scores=[1.0] * len(rows)) == source


@pytest.mark.parametrize("source,prediction,flag", [
    ("tang 5 ty dong", "tang 5 tý đông", "touches_unit"),
    ("tang 5 ty dong", "tang 5 ty đông", "touches_unit"),
    ("tang 5 tỉ", "tang 5 tì", "touches_unit"),
    ("tang 10 phan tram", "tang 10 phần trăm", "touches_unit"),
    ("dien tich 50 ha dat", "dien tich 50 hà dat", "touches_unit"),
    ("tang 5 USD", "tang 5 VND", "touches_unit"),
    ("Cty TNHH", "Công ty TNHH", "touches_abbreviation"),
    ("Ltd. Co", "Ltd Co", "touches_abbreviation"),
])
def test_unit_and_abbreviation_edge_cases_stay_pending(source, prediction, flag):
    rows = review_edits(source, prediction, words=evidence(source),
                        edit_scores=[1.0] * len(split_edits(source, prediction)))
    assert any(row[flag] for row in rows)
    assert all(row["decision"] == "pending" for row in rows if row[flag])


@pytest.mark.parametrize("source,prediction", [
    ("ngan hang", "ngân hàng"), ("cong ty", "công ty"), ("ha noi", "hà nội"), ("tan dung", "tận dụng"),
])
def test_ordinary_words_are_not_mistaken_for_units(source, prediction):
    row = review_edits(source, prediction, words=evidence(source), edit_scores=[1.0])[0]
    assert not row["touches_unit"] and not row["touches_number"]
    assert row["decision"] == "auto_apply"


_POOL = [*"ab cd\n\t  .,-()%", "thuan", "thuần", "é", "́", "1.250", "2O24", "l5", "15",
         "\r\n", "\r", " ", " ", "VND", "tỷ", "ty", "Ⅻ", "½", "B01-DN", "  "]


def _random_pair(rng):
    source = "".join(rng.choice(_POOL) for _ in range(rng.randint(0, 12)))
    if rng.random() < 0.2:
        return source, "".join(rng.choice(_POOL) for _ in range(rng.randint(0, 12)))
    pieces = list(source)
    for _ in range(rng.randint(0, 4)):
        position = rng.randint(0, len(pieces))
        if rng.random() < 0.4 or not pieces:
            pieces.insert(position, rng.choice(_POOL))
        elif rng.random() < 0.5:
            pieces.pop(min(position, len(pieces) - 1))
        else:
            pieces[min(position, len(pieces) - 1)] = rng.choice(_POOL)
    return source, "".join(pieces)


def test_rebuild_is_exact_and_ids_are_stable_over_random_pairs():
    import random

    rng = random.Random(20261214)
    for _ in range(3000):
        source, prediction = _random_pair(rng)
        words = [{"text": word, "conf": rng.choice([10, 50, 95, -1])} for word in source.split()]
        scores = [rng.choice([0.0, 0.5, 1.0, None]) for _ in split_edits(source, prediction)]
        rows = review_edits(source, prediction, lang=rng.choice(["vi", "en"]), words=words, edit_scores=scores)
        ids = [row["id"] for row in rows]
        assert len(set(ids)) == len(ids)
        assert ids == [row["id"] for row in review_edits(source, prediction, mode="grammar")]
        assert apply_decisions(source, rows, dict.fromkeys(ids, "accept")) == prediction
        assert apply_decisions(source, rows, dict.fromkeys(ids, "reject")) == source
        chosen = {i: rng.choice(["accept", "reject"]) for i in ids}
        partial = apply_decisions(source, rows, chosen)
        assert partial == apply_decisions(source, list(reversed(rows)), dict(reversed(list(chosen.items()))))
        for row in rows:
            assert source[row["span"]["start"]:row["span"]["end"]] == row["source"]
            if row["decision"] == "auto_apply":
                assert not row["touches_number"] and not row["touches_unit"]
                assert not any(ch.isnumeric() for ch in row["source"] + row["replacement"])


def test_review_and_app_path_do_not_read_evaluation_terms(monkeypatch):
    import builtins
    import importlib

    root = Path(__file__).resolve().parents[1]
    for relative in ("src/review.py", "src/model_catalog.py", "src/demo.py", "src/document_ocr.py",
                     "demo/api/app.py"):
        assert "terms.csv" not in (root / relative).read_text(encoding="utf-8"), relative
    opened = []
    original = builtins.open

    def tracking_open(file, *args, **kwargs):
        opened.append(str(file))
        return original(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracking_open)
    import review

    importlib.reload(review)
    review.review_edits("doanh thu thuan 2O24", "doanh thu thuần 2024")
    assert not any(path.replace("\\", "/").endswith("terms.csv") for path in opened)
