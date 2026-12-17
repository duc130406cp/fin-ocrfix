"""Day-2 decision benchmark: OCR engines on data/v2/scan_app_vi.jsonl (real scanned lines).

Engines: tesseract, rapidocr, rapidocr+vietocr, pp-ocrv5, pp-ocrv5+vietocr (Paddle boxes, VietOCR text).
PaddleOCR runs in .venv-paddle behind src/fin2/paddle_worker.py (FIN_PADDLE_URL).
Unavailable engines are reported, not silently skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import metrics  # noqa: E402
import ocr_engines  # noqa: E402
from PIL import Image  # noqa: E402

from fin2.service import paddle_raw, route_vietocr  # noqa: E402

DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", ROOT / "data/external"))
ENGINES = ("tesseract", "rapidocr", "rapidocr+vietocr", "pp-ocrv5", "pp-ocrv5+vietocr")


def join_boxes(boxes: list[tuple[tuple[float, float, float, float], str]]) -> str:
    lines = ocr_engines.merge_rows([ocr_engines.RawLine(tuple(int(v) for v in box), text, None)
                                    for box, text in boxes if text.strip()])
    return " ".join(" ".join(item.text for item in row) for row in lines)


def run(engine: str, image: Image.Image) -> str:
    if engine == "tesseract":
        import pytesseract

        from demo import configure_tesseract

        if configure_tesseract() is None:
            raise ocr_engines.EngineUnavailable("Tesseract chưa cài trên máy này")
        return pytesseract.image_to_string(image, lang="vie", config="--psm 7", timeout=30)
    if engine in ("rapidocr", "rapidocr+vietocr"):
        return join_boxes([(line.box, line.text) for line in ocr_engines.recognize(image, "vi", engine)])
    words = paddle_raw(image, "vi", orientation=False)
    if engine == "pp-ocrv5":
        return join_boxes([((w["x"], w["y"], w["width"], w["height"]), w["text"]) for w in words])
    return join_boxes(route_vietocr(image, words))



def score(rows: list[dict], preds: list[str]) -> dict:
    targets = [r["target"] for r in rows]
    numbers = metrics.number_preservation(preds, preds, targets, [bool(r.get("has_number")) for r in rows])
    return {
        "cer": round(metrics.corpus_cer(preds, targets), 4),
        "wer": round(metrics.corpus_wer(preds, targets), 4),
        "der": round(metrics.diacritic_error_rate(preds, targets)["rate"], 4),
        "num_acc": round(numbers["rate"], 4), "n_number_lines": numbers["n_lines"],
        "exact_line": round(sum(metrics.normalize_text(p) == metrics.normalize_text(t)
                                for p, t in zip(preds, targets)) / len(rows), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(ROOT / "data/v2/scan_app_vi.jsonl"))
    parser.add_argument("--engines", default=",".join(ENGINES))
    parser.add_argument("--out", default=str(ROOT / "results/v3/ocr_bench_scan_app_vi.json"))
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines()]
    missing = [r["id"] for r in rows if not (DATA_ROOT / r["crop_path"]).is_file()]
    if missing:
        print(f"Thiếu {len(missing)} ảnh crop; chạy python tools/download_data.py --scan", file=sys.stderr)
        return 1
    report = {"data": Path(args.data).name, "n_lines": len(rows), "engines": {}}
    for engine in args.engines.split(","):
        preds, started = [], time.perf_counter()
        try:
            for row in rows:
                with Image.open(DATA_ROOT / row["crop_path"]) as image:
                    preds.append(metrics.normalize_text(run(engine, image.convert("RGB"))))
        except (ocr_engines.EngineUnavailable, OSError) as exc:
            report["engines"][engine] = {"available": False, "reason": str(exc)[:300]}
            print(engine, "unavailable:", exc)
            continue
        seconds = time.perf_counter() - started
        report["engines"][engine] = {"available": True, **score(rows, preds),
                                     "seconds_per_line": round(seconds / len(rows), 3),
                                     "samples": [{"id": r["id"], "target": r["target"], "pred": p}
                                                 for r, p in list(zip(rows, preds))[:8]]}
        print(engine, {k: v for k, v in report["engines"][engine].items() if k != "samples"})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
