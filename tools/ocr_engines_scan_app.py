#!/usr/bin/env python3
"""So sánh bộ OCR của ứng dụng trên các dòng scan tiếng Việt hoặc tiếng Anh.

Mặc định đọc data/v2/scan_app_vi.jsonl. Nhãn scan_eval_* chỉ được đọc với --official_test;
phép so sánh trên scan_eval_en.jsonl tuân theo docs/eval_protocol_v2_changes.md lần 13.
Chỉ dùng ảnh và nhãn, không đọc dự đoán của hệ thống nào. Hai cách đo:
- page: chạy document_ocr.recognize_lines trên cả trang như ứng dụng, lấy các từ có tâm nằm trong
  hộp cắt của dòng gold, nối theo thứ tự dòng rồi hoành độ;
- crop: đọc ảnh cắt đã khóa (chỉ phần nhận dạng; tesseract là OCR đã khóa ở G1).
Chỉ số: CER, WER (metrics), dấu (metrics_v2.diacritic_scores), số liệu (metrics_v2.number_fidelity)
và token số của guardrails.number_tokens. Ghi results/v2/ocr_engines/scan_app.{json,csv}.

Chạy: python -X utf8 tools/ocr_engines_scan_app.py --tessdata models/tessdata
Đo thời gian VietOCR trên CPU: FIN_OCRFIX_OCR_DEVICE=cpu và --engines rapidocr+vietocr --name scan_app_cpu.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import metrics  # noqa: E402
import metrics_v2  # noqa: E402
from guardrails import number_tokens  # noqa: E402
import scan_set  # noqa: E402

GOLD = ROOT / "data" / "v2" / "scan_app_vi.jsonl"
CROPS = ROOT / "data" / "v2" / "scan_crops.jsonl"
DATA_ROOT = scan_set.DATA_ROOT
OUT = ROOT / "results" / "v2" / "ocr_engines"
ENGINES = ("tesseract", "rapidocr", "rapidocr+vietocr")
CROP_ENGINES = ("tesseract", "rapidocr", "vietocr", "rapidocr+vietocr")
EN_ENGINES = ("tesseract", "rapidocr")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def number_token_errors(preds: list[str], targets: list[str]) -> dict[str, int]:
    """Token số của target thiếu ở pred và token số thừa ở pred (so theo multiset)."""
    missed = extra = total = 0
    for pred, target in zip(preds, targets):
        gold = Counter((t.body, t.marks) for t in number_tokens(target)[0])
        out = Counter((t.body, t.marks) for t in number_tokens(pred)[0])
        total += sum(gold.values())
        missed += sum((gold - out).values())
        extra += sum((out - gold).values())
    return {"num_tokens": total, "num_tokens_missed": missed, "num_tokens_extra": extra}


def score(preds: list[str], rows: list[dict[str, Any]], lang: str = "vi") -> dict[str, Any]:
    targets = [row["target"] for row in rows]
    sources = [row["ocr"] for row in rows]
    diac = metrics_v2.diacritic_scores(preds, sources, targets)
    numbers = metrics_v2.number_fidelity(preds, sources, targets, lang)
    result = {
        "n_lines": len(rows),
        "cer": metrics.corpus_cer(preds, targets),
        "wer": metrics.corpus_wer(preds, targets),
        "exact_line_rate": sum(metrics.normalize_text(p) == metrics.normalize_text(t)
                               for p, t in zip(preds, targets)) / len(rows),
        "empty_lines": sum(not metrics.normalize_text(p) for p in preds),
        "der_fixed": diac["der_fixed"],
        "syl_er": diac["syl_er"],
        "syl_n": diac["syl_n"],
        "num_n": numbers["num_n"],
        "num_acc": numbers["num_acc"],
        "num_errors": numbers["num_n"] - numbers["num_class_OK"],
        "num_spurious": numbers["num_spurious"],
    }
    result.update(number_token_errors(preds, targets))
    return result


def page_text(words: list[tuple[int, dict[str, Any]]], box: list[int]) -> str:
    x0, y0, x1, y1 = box
    inside = [(line, word) for line, word in words
              if x0 <= word["x"] + word["width"] / 2 <= x1
              and y0 <= word["y"] + word["height"] / 2 <= y1]
    inside.sort(key=lambda item: (item[0], item[1]["x"]))
    return " ".join(word["text"] for _, word in inside)


def run_pages(rows: list[dict[str, Any]], crops: dict[str, dict[str, Any]],
              engines: tuple[str, ...], lang: str = "vi"
              ) -> tuple[dict[str, list[str]], dict[str, list[float]]]:
    import datagen_v2 as dg
    from document_ocr import DocumentPage, recognize_lines
    from scan_set import read_sources, render_page

    pairs = {pair["pair"]: pair for pair in read_sources()}
    by_page: dict[tuple[str, int], list[int]] = {}
    for index, row in enumerate(rows):
        by_page.setdefault((crops[row["id"]]["pair"], row["page"]), []).append(index)
    preds = {engine: [""] * len(rows) for engine in engines}
    seconds: dict[str, list[float]] = {engine: [] for engine in engines}
    warm_pair, warm_page = ("RAL_vi", 1) if lang == "vi" else sorted(by_page)[0]
    warm = DocumentPage(render_page(DATA_ROOT / pairs[warm_pair]["scan_file"], warm_page)[0],
                        "pdf", warm_page, 1, "")
    for engine in engines:
        recognize_lines(warm, lang, engine=engine)
    for (pair, page_no), indices in sorted(by_page.items()):
        image, _, count = render_page(DATA_ROOT / pairs[pair]["scan_file"], page_no)
        for index in indices:
            crop = crops[rows[index]["id"]]
            if dg.pixel_sha256(image.crop(tuple(crop["bbox"]))) != crop["crop_pixel_sha256"]:
                raise RuntimeError(f"{crop['id']}: ảnh trang khác ảnh đã khóa")
        page = DocumentPage(image, "pdf", page_no, count, "")
        for engine in engines:
            start = time.perf_counter()
            result = recognize_lines(page, lang, engine=engine)
            seconds[engine].append(time.perf_counter() - start)
            if result["engine"] != engine:
                raise RuntimeError(f"{engine} không chạy được: {result['engine_fallback']}")
            words = [(n, word) for n, line in enumerate(result["line_boxes"]) for word in line["words"]]
            for index in indices:
                preds[engine][index] = page_text(words, crops[rows[index]["id"]]["bbox"])
    return preds, seconds


def run_crops(rows: list[dict[str, Any]], engines: tuple[str, ...],
              lang: str = "vi") -> dict[str, list[str]]:
    import ocr_engines
    from PIL import Image

    preds: dict[str, list[str]] = {}
    images = [Image.open(DATA_ROOT / row["crop_path"]).convert("RGB") for row in rows]
    for engine in engines:
        if engine == "tesseract":
            preds[engine] = [row["ocr"] for row in rows]
        elif engine == "vietocr":
            preds[engine] = [text for text, _ in ocr_engines.vietocr_recognizer()(images)]
        else:
            preds[engine] = [
                " ".join(raw.text for row in ocr_engines.merge_rows(
                    ocr_engines.recognize(image, lang, engine)) for raw in row)
                for image in images
            ]
    return preds


def environment(seconds: dict[str, list[float]]) -> dict[str, Any]:
    import onnxruntime
    import torch

    import ocr_engines

    return {
        "machine": platform.processor() or platform.machine(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "vietocr_device": (ocr_engines.vietocr_recognizer().device
                           if "rapidocr+vietocr" in seconds else None),
        "rapidocr_device": "cpu",
        "onnxruntime": onnxruntime.__version__,
        "rapidocr": ocr_engines.rapidocr_version(),
        "torch": torch.__version__,
        "seconds_per_page": {
            engine: {"mean": statistics.fmean(values), "median": statistics.median(values),
                     "pages": len(values)}
            for engine, values in seconds.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tessdata", help="thư mục tessdata có vie/eng (đặt TESSDATA_PREFIX)")
    parser.add_argument("--labels", type=Path, default=GOLD, help="file nhãn JSONL")
    parser.add_argument("--lang", choices=("vi", "en"), default="vi")
    parser.add_argument("--official_test", action="store_true",
                        help="cho phép đọc nhãn scan_eval_* trong lượt đánh giá chính thức")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--engines", nargs="+", choices=CROP_ENGINES)
    parser.add_argument("--name", default="scan_app", help="tên file kết quả")
    args = parser.parse_args(argv)
    engines = tuple(args.engines) if args.engines else (EN_ENGINES if args.lang == "en" else ENGINES)
    if args.lang == "en" and any("vietocr" in engine for engine in engines):
        parser.error("VietOCR chỉ hỗ trợ tiếng Việt; --lang en chỉ dùng tesseract và rapidocr.")
    if "vietocr" in engines:
        parser.error("vietocr chỉ dùng ở chế độ crop; chọn rapidocr+vietocr để đo cả trang.")
    labels = args.labels.expanduser().resolve()
    if (any(path.name.lower().startswith("scan_eval_") for path in (args.labels, labels))
            and not args.official_test):
        parser.error("Đọc nhãn scan_eval_* cần --official_test; "
                     "xem docs/eval_protocol_v2_changes.md lần 13.")
    if args.tessdata:
        os.environ["TESSDATA_PREFIX"] = args.tessdata
    import pytesseract

    from demo import find_tesseract

    pytesseract.pytesseract.tesseract_cmd = find_tesseract() or "tesseract"
    rows = read_jsonl(labels)
    ids = {row["id"] for row in rows}
    crops = {crop["id"]: crop for crop in read_jsonl(CROPS) if crop["id"] in ids}
    page_preds, seconds = run_pages(rows, crops, engines, args.lang)
    crop_engines = CROP_ENGINES if set(engines) == set(ENGINES) else engines
    crop_preds = run_crops(rows, crop_engines, args.lang)
    try:
        gold_path = labels.relative_to(ROOT).as_posix()
    except ValueError:
        gold_path = labels.as_posix()
    results: dict[str, Any] = {
        "set": labels.stem, "gold": gold_path,
        "tesseract": str(pytesseract.get_tesseract_version()),
        "environment": environment(seconds), "page": {}, "crop": {},
    }
    with_numbers = [i for i, row in enumerate(rows) if row["has_number"]]
    for mode, preds in (("page", page_preds), ("crop", crop_preds)):
        for engine, texts in preds.items():
            entry = score(texts, rows, args.lang)
            numeric = score([texts[i] for i in with_numbers], [rows[i] for i in with_numbers],
                            args.lang)
            entry["number_lines"] = {key: numeric[key] for key in
                                     ("n_lines", "cer", "num_n", "num_acc", "num_errors",
                                      "num_tokens", "num_tokens_missed", "num_tokens_extra")}
            results[mode][engine] = entry
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    fields = ("mode", "engine", "n_lines", "cer", "wer", "der_fixed", "syl_er", "num_n",
              "num_errors", "num_tokens_missed", "num_tokens_extra", "seconds_per_page")
    with (args.out / f"{args.name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for mode in ("page", "crop"):
            for engine, entry in results[mode].items():
                timing = results["environment"]["seconds_per_page"].get(engine, {}).get("mean")
                writer.writerow([mode, engine, *(
                    f"{entry[key]:.4f}" if isinstance(entry[key], float) else entry[key]
                    for key in fields[2:-1]), "" if mode == "crop" or timing is None else f"{timing:.2f}"])
    print(json.dumps({mode: {engine: {k: results[mode][engine][k] for k in ("cer", "wer", "der_fixed",
                                                                            "num_errors")}
                             for engine in results[mode]} for mode in ("page", "crop")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
