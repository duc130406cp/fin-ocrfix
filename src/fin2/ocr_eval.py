"""Unified dual-mode OCR evaluation (page vs crop) and discrepancy analysis for scanned BCTC lines.

Used for:
  - Task 1: Explaining why crop-mode OCR gave CER ~6.0% while page-mode gave 1.38% on scan_app_vi.
  - Task 2: One-shot read-only confirmation of OCR choice on scan_eval_vi.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import metrics  # noqa: E402
import metrics_v2  # noqa: E402
import ocr_engines  # noqa: E402
from guardrails import number_tokens  # noqa: E402
from PIL import Image  # noqa: E402

from fin2.service import paddle_raw, route_vietocr  # noqa: E402

DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", ROOT / "data/external"))
CROPS_PATH = ROOT / "data/v2/scan_crops.jsonl"
DEFAULT_ENGINES = ("tesseract", "rapidocr", "rapidocr+vietocr", "pp-ocrv5", "pp-ocrv5+vietocr")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _paddle_words(image: Image.Image, lang: str, orientation: bool) -> list[dict[str, Any]]:
    """Call in-process PaddleOCR when FIN_PADDLE_LOCAL=1, otherwise use the worker HTTP client."""
    if os.environ.get("FIN_PADDLE_LOCAL") == "1":
        from fin2.paddle_worker import recognize

        return recognize(image, lang, orientation=orientation)
    return paddle_raw(image, lang, orientation=orientation)


def join_boxes(boxes: list[tuple[tuple[float, float, float, float], str]]) -> str:
    lines = ocr_engines.merge_rows(
        [ocr_engines.RawLine(tuple(int(v) for v in box), text, None) for box, text in boxes if text.strip()]
    )
    return " ".join(" ".join(item.text for item in row) for row in lines)


def page_text(words: list[tuple[int, dict[str, Any]]], box: list[int]) -> str:
    x0, y0, x1, y1 = box
    inside = [
        (line_idx, word)
        for line_idx, word in words
        if x0 <= word["x"] + word["width"] / 2 <= x1 and y0 <= word["y"] + word["height"] / 2 <= y1
    ]
    inside.sort(key=lambda item: (item[0], item[1]["x"]))
    return " ".join(word["text"] for _, word in inside)


def run_crop_engine(engine: str, image: Image.Image, lang: str = "vi") -> str:
    if engine == "tesseract":
        import pytesseract

        from demo import configure_tesseract

        if configure_tesseract() is None:
            raise ocr_engines.EngineUnavailable("Tesseract chưa cài trên máy này")
        tess_lang = "vie" if lang == "vi" else "eng"
        return pytesseract.image_to_string(image, lang=tess_lang, config="--psm 7", timeout=30)
    if engine in ("rapidocr", "rapidocr+vietocr"):
        return join_boxes([(line.box, line.text) for line in ocr_engines.recognize(image, lang, engine)])
    words = _paddle_words(image, lang, orientation=False)
    if engine == "pp-ocrv5":
        return join_boxes([((w["x"], w["y"], w["width"], w["height"]), w["text"]) for w in words])
    return join_boxes(route_vietocr(image, words))


def run_page_words(engine: str, image: Image.Image, page_no: int, page_count: int, lang: str = "vi") -> list[tuple[int, dict[str, Any]]]:
    if engine in ("tesseract", "rapidocr", "rapidocr+vietocr"):
        from document_ocr import DocumentPage, recognize_lines

        page = DocumentPage(image, "pdf", page_no, page_count, "")
        res = recognize_lines(page, lang, engine=engine, two_pass=False, allow_fallback=False)
        if res["engine"] != engine:
            raise ocr_engines.EngineUnavailable(f"{engine} fallback: {res.get('engine_fallback')}")
        return [(idx, w) for idx, line in enumerate(res["line_boxes"]) for w in line["words"]]

    raw = _paddle_words(image, lang, orientation=True)
    texts = [w["text"] for w in raw]
    if engine == "pp-ocrv5+vietocr" and lang == "vi":
        texts = [txt for _, txt in route_vietocr(image, raw)]
    raw_lines = [
        ocr_engines.RawLine(
            (int(w["x"]), int(w["y"]), int(w["width"]), int(w["height"])),
            txt,
            w.get("conf"),
        )
        for w, txt in zip(raw, texts)
        if txt.strip()
    ]
    grouped = ocr_engines.merge_rows(raw_lines)
    out: list[tuple[int, dict[str, Any]]] = []
    for row_idx, row in enumerate(grouped):
        for item in row:
            x, y, w, h = item.box
            out.append((row_idx, {"text": item.text, "x": x, "y": y, "width": w, "height": h, "conf": item.conf}))
    return out


def number_token_errors(preds: list[str], targets: list[str]) -> dict[str, int]:
    missed = extra = total = 0
    for pred, target in zip(preds, targets):
        gold = Counter((t.body, t.marks) for t in number_tokens(target)[0])
        out = Counter((t.body, t.marks) for t in number_tokens(pred)[0])
        total += sum(gold.values())
        missed += sum((gold - out).values())
        extra += sum((out - gold).values())
    return {"num_tokens": total, "num_tokens_missed": missed, "num_tokens_extra": extra}


def _safe_round(value: float, digits: int = 4) -> float | None:
    if math.isnan(value) or math.isinf(value):
        return None
    return round(float(value), digits)


def score_predictions(preds: list[str], rows: list[dict[str, Any]], lang: str = "vi") -> dict[str, Any]:
    norm_preds = [metrics.normalize_text(p) for p in preds]
    targets = [row["target"] for row in rows]
    sources = [row.get("ocr", "") for row in rows]
    diac_v2 = metrics_v2.diacritic_scores(norm_preds, sources, targets)
    diac_v1 = metrics.diacritic_error_rate(norm_preds, targets)
    num_token = metrics_v2.number_fidelity(norm_preds, sources, targets, lang)
    num_line = metrics.number_preservation(norm_preds, norm_preds, targets, [bool(r.get("has_number")) for r in rows])
    tok_err = number_token_errors(norm_preds, targets)
    num_acc_tok = float(num_token["rate"]) if "rate" in num_token else float(num_token["num_acc"])
    return {
        "n_lines": len(rows),
        "cer": _safe_round(metrics.corpus_cer(norm_preds, targets)),
        "wer": _safe_round(metrics.corpus_wer(norm_preds, targets)),
        "exact_line_rate": round(
            sum(p == metrics.normalize_text(t) for p, t in zip(norm_preds, targets)) / max(1, len(rows)), 4
        ),
        "empty_lines": sum(not p for p in norm_preds),
        "der_fixed": _safe_round(float(diac_v2["der_fixed"])),
        "der_raw": _safe_round(float(diac_v1["rate"])),
        "syl_er": _safe_round(float(diac_v2["syl_er"])),
        "syl_n": int(diac_v2["syl_n"]),
        "num_acc_token": _safe_round(num_acc_tok),
        "num_n_tokens": int(num_token["num_n"]),
        "num_errors": int(num_token["num_n"] - num_token["num_class_OK"]),
        "num_spurious": int(num_token["num_spurious"]),
        "num_acc_line": _safe_round(float(num_line["rate"])),
        "n_number_lines": int(num_line["n_lines"]),
        **tok_err,
    }


def _levenshtein(a: str, b: str) -> int:
    from rapidfuzz.distance import Levenshtein

    return int(Levenshtein.distance(a, b))


def explain_discrepancy(
    rows: list[dict[str, Any]],
    page_preds: list[str],
    crop_preds: list[str],
    top_n: int = 10,
) -> dict[str, Any]:
    total_chars = sum(len(metrics.normalize_text(r["target"])) for r in rows)
    page_errs, crop_errs = [], []
    empty_crop_extra = 0
    edge_inflation_extra = 0
    edge_inflation_lines = 0
    examples = []

    for row, p_raw, c_raw in zip(rows, page_preds, crop_preds):
        t = metrics.normalize_text(row["target"])
        p = metrics.normalize_text(p_raw)
        c = metrics.normalize_text(c_raw)
        pe = _levenshtein(p, t)
        ce = _levenshtein(c, t)
        page_errs.append(pe)
        crop_errs.append(ce)
        delta = ce - pe
        if not c:
            empty_crop_extra += max(0, delta)
        elif len(c) >= len(t) + 3 and delta > 0:
            edge_inflation_extra += delta
            edge_inflation_lines += 1
        if delta != 0:
            examples.append(
                {
                    "id": row["id"],
                    "target": t,
                    "page_pred": p,
                    "crop_pred": c,
                    "page_edit_dist": pe,
                    "crop_edit_dist": ce,
                    "delta_edits": delta,
                }
            )

    examples.sort(key=lambda item: (-item["delta_edits"], item["id"]))
    sum_pe, sum_ce = sum(page_errs), sum(crop_errs)
    net_extra = max(1, sum_ce - sum_pe)
    other_extra = (sum_ce - sum_pe) - empty_crop_extra - edge_inflation_extra
    return {
        "total_target_chars": total_chars,
        "page_edit_errors": sum_pe,
        "crop_edit_errors": sum_ce,
        "net_extra_edit_errors": sum_ce - sum_pe,
        "page_cer": round(sum_pe / max(1, total_chars), 4),
        "crop_cer": round(sum_ce / max(1, total_chars), 4),
        "empty_crop_lines": sum(not metrics.normalize_text(c) for c in crop_preds),
        "empty_page_lines": sum(not metrics.normalize_text(p) for p in page_preds),
        "attribution": {
            "missed_detection_empty_crops": {
                "extra_edits": empty_crop_extra,
                "share_of_gap": round(empty_crop_extra / net_extra, 4) if sum_ce > sum_pe else 0.0,
            },
            "crop_edge_hallucination_bleed": {
                "lines": edge_inflation_lines,
                "extra_edits": edge_inflation_extra,
                "share_of_gap": round(edge_inflation_extra / net_extra, 4) if sum_ce > sum_pe else 0.0,
            },
            "alignment_and_substitution_diff": {
                "extra_edits": other_extra,
                "share_of_gap": round(other_extra / net_extra, 4) if sum_ce > sum_pe else 0.0,
            },
        },
        "top_diff_examples": examples[:top_n],
    }


def evaluate_pages(
    rows: list[dict[str, Any]],
    crops: dict[str, dict[str, Any]],
    engines: tuple[str, ...],
    *,
    lang: str = "vi",
    data_root: Path = DATA_ROOT,
    verify_pixels: bool = False,
) -> tuple[dict[str, list[str]], dict[str, float], dict[str, str]]:
    import datagen_v2 as dg
    from scan_set import read_sources, render_page

    pairs = {pair["pair"]: pair for pair in read_sources()}
    by_page: dict[tuple[str, int], list[int]] = {}
    for index, row in enumerate(rows):
        crop = crops[row["id"]]
        by_page.setdefault((crop["pair"], int(row["page"])), []).append(index)

    preds: dict[str, list[str]] = {e: [""] * len(rows) for e in engines}
    elapsed: dict[str, float] = {e: 0.0 for e in engines}
    unavailable: dict[str, str] = {}
    active = list(engines)

    for (pair, page_no), indices in sorted(by_page.items()):
        pdf_path = data_root / pairs[pair]["scan_file"]
        image, _, page_count = render_page(pdf_path, page_no)
        if verify_pixels:
            for index in indices:
                crop = crops[rows[index]["id"]]
                if dg.pixel_sha256(image.crop(tuple(crop["bbox"]))) != crop["crop_pixel_sha256"]:
                    raise RuntimeError(f"{crop['id']}: pixel sha256 mismatch")
        for engine in list(active):
            started = time.perf_counter()
            try:
                words = run_page_words(engine, image, page_no, page_count, lang=lang)
            except (ocr_engines.EngineUnavailable, OSError) as exc:
                unavailable[engine] = str(exc)[:300]
                active.remove(engine)
                continue
            elapsed[engine] += time.perf_counter() - started
            for index in indices:
                preds[engine][index] = metrics.normalize_text(page_text(words, crops[rows[index]["id"]]["bbox"]))

    n_pages = max(1, len(by_page))
    timings = {e: round(elapsed[e] / n_pages, 3) for e in active}
    return {e: preds[e] for e in active}, timings, unavailable


def evaluate_crops(
    rows: list[dict[str, Any]],
    engines: tuple[str, ...],
    *,
    lang: str = "vi",
    data_root: Path = DATA_ROOT,
) -> tuple[dict[str, list[str]], dict[str, float], dict[str, str]]:
    preds: dict[str, list[str]] = {}
    timings: dict[str, float] = {}
    unavailable: dict[str, str] = {}
    for engine in engines:
        out: list[str] = []
        started = time.perf_counter()
        try:
            for row in rows:
                with Image.open(data_root / row["crop_path"]) as img:
                    out.append(metrics.normalize_text(run_crop_engine(engine, img.convert("RGB"), lang=lang)))
        except (ocr_engines.EngineUnavailable, OSError) as exc:
            unavailable[engine] = str(exc)[:300]
            continue
        preds[engine] = out
        timings[engine] = round((time.perf_counter() - started) / max(1, len(rows)), 3)
    return preds, timings, unavailable


def package_versions() -> dict[str, str | None]:
    from importlib import metadata

    versions = {}
    for name in ("rapidocr", "onnxruntime", "vietocr", "pytesseract", "PyMuPDF", "Pillow"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_benchmark(
    labels_path: Path,
    *,
    crops_path: Path = CROPS_PATH,
    engines: tuple[str, ...] = DEFAULT_ENGINES,
    modes: tuple[str, ...] = ("page", "crop"),
    lang: str = "vi",
    data_root: Path = DATA_ROOT,
    verify_pixels: bool = False,
    partial_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = read_jsonl(labels_path)
    ids = {row["id"] for row in rows}
    crops = {c["id"]: c for c in read_jsonl(crops_path) if c["id"] in ids}
    report: dict[str, Any] = {
        "dataset": labels_path.name,
        "dataset_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "crops_sha256": hashlib.sha256(crops_path.read_bytes()).hexdigest(),
        "n_lines": len(rows),
        "modes": {m: {} for m in modes},
        "discrepancy": {},
    }
    raw_preds: dict[str, dict[str, list[str]]] = {}

    def checkpointed(mode: str, run) -> tuple[dict, dict, dict]:
        """Run one engine at a time and keep each result on disk, so an interrupted run resumes."""
        preds, times, unavailable = {}, {}, {}
        for engine in engines:
            key = {"dataset_sha256": report["dataset_sha256"], "crops_sha256": report["crops_sha256"],
                   "lang": lang, "engine": engine, "mode": mode,
                   "paddle_det": os.environ.get("FIN_PADDLE_DET", ""), "verify_pixels": verify_pixels,
                   "packages": package_versions()}
            path = partial_dir / f"{mode}-{engine.replace('+', '_')}.json" if partial_dir else None
            part = json.loads(path.read_text(encoding="utf-8")) if path is not None and path.is_file() else None
            if part is not None and part.get("key") != key:
                raise RuntimeError(f"{path}: kết quả lưu dở có cấu hình khác, xóa file để chạy lại")
            if part is None:
                p, t, u = run((engine,))
                part = {"preds": p, "times": t, "unavailable": u, "key": key}
                if path is not None and not u:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(part, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(path)
            preds.update(part["preds"])
            times.update(part["times"])
            unavailable.update(part["unavailable"])
        return preds, times, unavailable

    if "page" in modes:
        p_preds, p_times, p_unavail = checkpointed("page", lambda e: evaluate_pages(
            rows, crops, e, lang=lang, data_root=data_root, verify_pixels=verify_pixels))
        raw_preds["page"] = p_preds
        for e in engines:
            if e in p_unavail:
                report["modes"]["page"][e] = {"available": False, "reason": p_unavail[e]}
            elif e in p_preds:
                report["modes"]["page"][e] = {"available": True, **score_predictions(p_preds[e], rows, lang),
                                              "seconds_per_page": p_times[e]}

    if "crop" in modes:
        c_preds, c_times, c_unavail = checkpointed("crop", lambda e: evaluate_crops(
            rows, e, lang=lang, data_root=data_root))
        raw_preds["crop"] = c_preds
        for e in engines:
            if e in c_unavail:
                report["modes"]["crop"][e] = {"available": False, "reason": c_unavail[e]}
            elif e in c_preds:
                report["modes"]["crop"][e] = {"available": True, **score_predictions(c_preds[e], rows, lang),
                                              "seconds_per_line": c_times[e]}

    if "page" in modes and "crop" in modes:
        for e in engines:
            if e in raw_preds.get("page", {}) and e in raw_preds.get("crop", {}):
                report["discrepancy"][e] = explain_discrepancy(
                    rows, raw_preds["page"][e], raw_preds["crop"][e]
                )

    pred_bundle = {
        "dataset": labels_path.name,
        "rows": [{"id": r["id"], "target": r["target"], "has_number": bool(r.get("has_number"))} for r in rows],
        "predictions": raw_preds,
    }
    return report, pred_bundle


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_scan_inputs(
    labels_path: Path,
    *,
    crops_path: Path = CROPS_PATH,
    modes: tuple[str, ...] = ("page", "crop"),
    data_root: Path = DATA_ROOT,
) -> None:
    """Download required crops (from HF dataset) and scan PDFs (from sources_scan.csv), verifying SHA-256."""
    import csv

    from huggingface_hub import hf_hub_download

    rows = read_jsonl(labels_path)
    ids = {row["id"] for row in rows}
    crops = {c["id"]: c for c in read_jsonl(crops_path) if c["id"] in ids}
    if "crop" in modes:
        for row in rows:
            crop = crops[row["id"]]
            target = data_root / row["crop_path"]
            expected = crop["crop_png_sha256"]
            if not target.is_file() or _sha256(target) != expected:
                target.parent.mkdir(parents=True, exist_ok=True)
                cached = hf_hub_download("duc130406cp/fin-ocrfix-data", "external/" + row["crop_path"], repo_type="dataset")
                shutil.copyfile(cached, target)
                if _sha256(target) != expected:
                    raise RuntimeError(f"Crop SHA-256 mismatch: {target}")

    if "page" in modes:
        needed_pairs = {crops[r["id"]]["pair"] for r in rows}
        with (ROOT / "data/v2/sources_scan.csv").open(encoding="utf-8", newline="") as handle:
            scan_rows = [
                r for r in csv.DictReader(handle) if r.get("role") == "scan" and r.get("pair") in needed_pairs
            ]
        for srow in scan_rows:
            target = data_root / srow["filename"]
            expected = srow["sha256"]
            if target.is_file() and _sha256(target) == expected:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(srow["url"], headers={"User-Agent": "Mozilla/5.0"})
            tmp = target.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)
            if _sha256(tmp) != expected:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"PDF SHA-256 mismatch for {srow['pair']}")
            tmp.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=ROOT / "data/v2/scan_app_vi.jsonl")
    parser.add_argument("--crops", type=Path, default=CROPS_PATH)
    parser.add_argument("--engines", default=",".join(DEFAULT_ENGINES))
    parser.add_argument("--modes", default="page,crop")
    parser.add_argument("--lang", choices=("vi", "en"), default="vi")
    parser.add_argument("--out", type=Path, default=ROOT / "results/v3/ocr_discrepancy_scan_app_vi.json")
    parser.add_argument("--preds-out", type=Path, default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify-pixels", action="store_true")
    parser.add_argument("--allow-scan-eval", action="store_true")
    parser.add_argument("--partial-dir", type=Path, default=None,
                        help="lưu kết quả từng bộ OCR để chạy tiếp khi bị ngắt")
    args = parser.parse_args(argv)

    if args.labels.name.lower().startswith("scan_eval_") and not args.allow_scan_eval:
        parser.error("scan_eval_* requires --allow-scan-eval for one-shot confirmation")

    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    if args.download:
        download_scan_inputs(args.labels, crops_path=args.crops, modes=modes)
    report, pred_bundle = run_benchmark(
        args.labels, crops_path=args.crops, engines=engines, modes=modes, lang=args.lang,
        verify_pixels=args.verify_pixels, partial_dir=args.partial_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.preds_out is not None:
        args.preds_out.parent.mkdir(parents=True, exist_ok=True)
        args.preds_out.write_text(json.dumps(pred_bundle, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
