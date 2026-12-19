# Measure ByT5-base v2 post-OCR validation headroom (Decision b) on dev/val datasets only

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import demo  # noqa: E402
import guardrails  # noqa: E402
import metrics  # noqa: E402
import metrics_v2  # noqa: E402

GUARD_A0 = ROOT / "results/v2/guards/a0.json"


def load_guard_config(lang: str, path: Path = GUARD_A0) -> guardrails.GuardConfig:
    data = json.loads(path.read_text(encoding="utf-8"))[lang]
    return guardrails.GuardConfig(**{k: v for k, v in data.items() if hasattr(guardrails.GuardConfig, k)})


CHUNK = 64


def apply_byt5_with_guard(
    sources: list[str],
    lang: str,
    *,
    model_label: str = "byt5-base",
    batch_runner=demo.run_model_on_lines,
) -> tuple[list[str], list[str]]:
    raw = []
    for start in range(0, len(sources), CHUNK):
        raw += batch_runner(model_label, sources[start:start + CHUNK], lang=lang, save_scores=False)
    cfg = load_guard_config(lang)
    guarded = [res.text for res in guardrails.apply_guard_batch(sources, raw, lang, cfg)]
    return raw, guarded


def score_variant(
    preds: list[str],
    sources: list[str],
    targets: list[str],
    lang: str,
) -> dict[str, Any]:
    outcomes = metrics_v2.line_outcomes(preds, sources, targets)
    diac = metrics_v2.diacritic_scores(preds, sources, targets) if lang == "vi" else {}
    num = metrics_v2.number_fidelity(preds, sources, targets, lang)
    changed_rate = sum(metrics.normalize_text(p) != metrics.normalize_text(s) for p, s in zip(preds, sources)) / max(
        1, len(sources)
    )
    out = {
        "n": len(targets),
        "cer": round(float(outcomes["cer"]), 4),
        "cer_src": round(float(outcomes["cer_src"]), 4),
        "delta_cer": round(float(outcomes["delta_cer"]), 4),
        "exact_line_rate": round(float(outcomes["exact_line_rate"]), 4),
        "worse_rate": round(float(outcomes["worse_rate"]), 4),
        "clean_corrupted_rate": round(float(outcomes["clean_corrupted_rate"]), 4)
        if outcomes["n_clean"]
        else None,
        "changed_rate": round(changed_rate, 4),
        "num_acc": round(float(num["num_acc"]), 4),
        "num_errors": int(num["num_n"] - num["num_class_OK"]),
        "value_change_introduced": int(num["num_value_change_introduced"]),
    }
    if diac:
        out["der_fixed"] = round(float(diac["der_fixed"]), 4)
    return out


def evaluate_slice(
    name: str,
    sources: list[str],
    targets: list[str],
    lang: str,
    *,
    batch_runner=demo.run_model_on_lines,
) -> dict[str, Any]:
    raw, guarded = apply_byt5_with_guard(sources, lang, batch_runner=batch_runner)
    src_score = score_variant(sources, sources, targets, lang)
    raw_score = score_variant(raw, sources, targets, lang)
    guard_score = score_variant(guarded, sources, targets, lang)
    return {
        "name": name,
        "lang": lang,
        "ocr": src_score,
        "byt5_raw": raw_score,
        "byt5_guarded": guard_score,
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


DECISION_SLICE = "scan_app_vi_page_pp-ocrv5+vietocr"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Measure ByT5-base v2 post-OCR validation headroom (Decision b) on dev/val datasets only')
    parser.add_argument("--scan-preds", type=Path, default=None, help="JSON bundle from ocr_eval --preds-out")
    parser.add_argument("--out", type=Path, default=ROOT / "results/v3/byt5_decision_b.json")
    args = parser.parse_args(argv)

    slices: dict[str, Any] = {}

    if args.scan_preds and args.scan_preds.is_file():
        bundle = json.loads(args.scan_preds.read_text(encoding="utf-8"))
        dev = _read_jsonl(ROOT / "data/v2/scan_app_vi.jsonl")
        if [(r["id"], r["target"]) for r in bundle["rows"]] != [(r["id"], r["target"]) for r in dev]:
            raise SystemExit(f"{args.scan_preds}: rows differ from data/v2/scan_app_vi.jsonl, the dev set")
        targets = [r["target"] for r in bundle["rows"]]
        for mode, by_engine in bundle.get("predictions", {}).items():
            for engine, preds in by_engine.items():
                if preds:
                    key = f"scan_app_vi_{mode}_{engine}"
                    slices[key] = evaluate_slice(key, preds, targets, "vi")

    for lang in ("vi", "en"):
        val_rows = _read_jsonl(ROOT / f"data/v2/val_{lang}.jsonl")
        slices[f"val_{lang}"] = evaluate_slice(
            f"val_{lang}", [r.get("ocr") or r["source"] for r in val_rows], [r["target"] for r in val_rows], lang
        )

    gram_rows = _read_jsonl(ROOT / "data/v2/grammar_val.jsonl")
    for lang in ("vi", "en"):
        sub = [r for r in gram_rows if r["lang"] == lang and r["error"] is not None]
        clean = [r for r in gram_rows if r["lang"] == lang and r["error"] is None]
        slices[f"grammar_val_err_{lang}"] = evaluate_slice(
            f"grammar_val_err_{lang}", [r["source"] for r in sub], [r["target"] for r in sub], lang
        )
        slices[f"grammar_val_clean_{lang}"] = evaluate_slice(
            f"grammar_val_clean_{lang}", [r["source"] for r in clean], [r["target"] for r in clean], lang
        )

    headroom = {}
    for k, v in slices.items():
        if k == DECISION_SLICE:
            headroom[k] = {
                "ocr_cer": v["ocr"]["cer"],
                "byt5_guarded_cer": v["byt5_guarded"]["cer"],
                "delta_cer": v["byt5_guarded"]["delta_cer"],
                "residual_cer": v["byt5_guarded"]["cer"],
            }
    c6_proxy = {
        k: v["byt5_guarded"]["changed_rate"]
        for k, v in slices.items()
        if k.startswith("grammar_val_err_") or k.startswith("grammar_val_clean_")
    }
    if DECISION_SLICE not in headroom:
        raise SystemExit(f"missing {DECISION_SLICE}: run with the scan_app_vi prediction bundle")
    needs_v3 = any(
        item.get("residual_cer", 0) > 0.015 or item.get("delta_cer", 0) >= 0 for item in headroom.values()
    ) or any(rate > 0.05 for rate in c6_proxy.values())

    report = {
        "model": "duc130406cp/fin-ocrfix-byt5-base",
        "guard": "results/v2/guards/a0.json",
        "slices": slices,
        "summary": {
            "decision_slice": DECISION_SLICE,
            "decision_rule": "residual CER > 1.5% or ByT5 does not lower CER on the deployed OCR slice, "
                             "or ByT5 changes more than 5% of grammar_val lines",
            "scan_dev_headroom": headroom,
            "grammar_val_modification_rates": c6_proxy,
            "needs_v3_finetune": needs_v3,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
