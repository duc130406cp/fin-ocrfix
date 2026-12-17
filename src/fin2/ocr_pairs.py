"""Sinh cặp (đầu ra OCR thật, văn bản đúng) từ trang số của tài liệu train.

Mỗi trang số được render, làm nhiễu như ảnh scan, đọc bằng bộ OCR của ứng dụng; mỗi dòng OCR được
gióng với các từ của lớp văn bản PDF nằm trong cùng khung. Chỉ dùng tài liệu thuộc split train.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import build_dataset as bd  # noqa: E402
import datagen_v2 as dg  # noqa: E402
import metrics  # noqa: E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

SEED = 20261217
RENDER_DPI = 300
DPI_RANGE = (110, 200)
MAX_SOURCE_CER = 0.25
MAX_CHARS = 256
OUT = ROOT / "data/v3/ocr_pairs"


def page_params(rng: random.Random) -> dict:
    params = dg.sample_rand_params(rng)
    params["dpi"] = rng.randint(*DPI_RANGE)
    params["rotation_degrees"] = 0.0
    return params


def row_box(words: list[dict]) -> tuple[float, float, float, float]:
    x0 = min(w["x"] for w in words)
    y0 = min(w["y"] for w in words)
    x1 = max(w["x"] + w["width"] for w in words)
    y1 = max(w["y"] + w["height"] for w in words)
    return x0, y0, x1, y1


def align_rows(ocr_rows: list[list[dict]], pdf_words: list[tuple[float, float, float, float, str]]
               ) -> list[tuple[str, str]]:
    """Ghép mỗi dòng OCR với các từ PDF có tâm nằm trong khung dòng (đã nới theo chiều cao)."""
    pairs = []
    for row in ocr_rows:
        x0, y0, x1, y1 = row_box(row)
        pad_y = 0.15 * (y1 - y0)
        pad_x = 0.5 * (y1 - y0)
        inside = [w for w in pdf_words
                  if x0 - pad_x <= (w[0] + w[2]) / 2 <= x1 + pad_x
                  and y0 - pad_y <= (w[1] + w[3]) / 2 <= y1 + pad_y]
        if not inside:
            continue
        centers = [(w[1] + w[3]) / 2 for w in inside]
        if max(centers) - min(centers) > 0.5 * (y1 - y0):
            continue
        inside.sort(key=lambda w: w[0])
        target = " ".join(w[4] for w in inside)
        source = " ".join(w["text"] for w in sorted(row, key=lambda w: w["x"]))
        pairs.append((metrics.normalize_text(source), metrics.normalize_text(target)))
    return pairs


def keep_pair(source: str, target: str) -> bool:
    if not target or len(target) < 4 or len(target) > MAX_CHARS or len(source) > MAX_CHARS:
        return False
    if not any(ch.isalpha() for ch in target):
        return False
    if dg.cer(source, target) > MAX_SOURCE_CER:
        return False
    src, tgt = source.split(), target.split()
    for op in Levenshtein.editops(src, tgt):
        if op.tag == "insert" and len(tgt[op.dest_pos]) > 2:
            return False
        if op.tag == "delete" and len(src[op.src_pos]) > 2:
            return False
    return True


def train_documents(sources: Path, pdf_dir: Path, min_digital: int) -> list[dict]:
    with sources.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["split"] == "train" and int(r["digital_pages"] or 0) >= min_digital]
    return [r for r in rows if (pdf_dir / f"{r['doc_id']}.pdf").is_file()]


def process_page(doc: dict, pdf: Path, page_no: int, engine: str) -> list[dict]:
    import pymupdf
    from PIL import Image

    from fin2.ocr_eval import run_page_words

    rng = random.Random(bd.stable_seed(SEED, doc["doc_id"], str(page_no)))
    params = page_params(rng)
    with pymupdf.open(pdf) as document:
        page = document[page_no - 1]
        scale = RENDER_DPI / 72
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False)
        clean = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        factor = params["dpi"] / 72
        words = [(x0 * factor, y0 * factor, x1 * factor, y1 * factor,
                  unicodedata.normalize("NFC", text))
                 for x0, y0, x1, y1, text, *_ in page.get_text("words") if text.strip()]
        count = len(document)
    image = dg.degrade(clean, params, rng)
    lang = doc.get("lang") or "vi"
    ocr = run_page_words(engine, image, page_no, count, lang=lang)
    rows: dict[int, list[dict]] = {}
    for index, word in ocr:
        rows.setdefault(index, []).append(word)
    out = []
    for n, (source, target) in enumerate(align_rows(list(rows.values()), words)):
        if keep_pair(source, target):
            out.append({"id": f"{doc['doc_id']}-p{page_no}-{n}", "doc_id": doc["doc_id"],
                        "group": doc["group"], "lang": lang, "page": page_no, "engine": engine,
                        "source": source, "target": target, "params": params})
    return out


def page_file(out_dir: Path, engine: str, doc_id: str, page_no: int) -> Path:
    return out_dir / "pages" / engine.replace("+", "_") / f"{doc_id}-p{page_no}.json"


def command_generate(args: argparse.Namespace) -> int:
    import pymupdf

    from fin2.triage import classify_pdf_page

    pdf_dir, out_dir = Path(args.pdf_dir), Path(args.out_dir)
    docs = train_documents(Path(args.sources), pdf_dir, args.min_digital_pages)
    started, total = time.perf_counter(), 0
    for doc in docs:
        pdf = pdf_dir / f"{doc['doc_id']}.pdf"
        with pymupdf.open(pdf) as document:
            digital = [p.number + 1 for p in document
                       if p.rotation == 0 and classify_pdf_page(p)[0] == "digital"]
        rng = random.Random(bd.stable_seed(SEED, doc["doc_id"], "pages"))
        pages = sorted(rng.sample(digital, min(args.pages_per_doc, len(digital))))
        for page_no in pages:
            target = page_file(out_dir, args.engine, doc["doc_id"], page_no)
            if target.is_file():
                continue
            page_started = time.perf_counter()
            rows = process_page(doc, pdf, page_no, args.engine)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".tmp")
            partial.write_text(json.dumps({"doc_id": doc["doc_id"], "page": page_no, "engine": args.engine,
                                           "seconds": round(time.perf_counter() - page_started, 2),
                                           "pairs": rows}, ensure_ascii=False), encoding="utf-8")
            partial.replace(target)
            total += len(rows)
            print(f"{doc['doc_id']} p{page_no}: {len(rows)} cặp, tổng {total}, "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
    return 0


def command_merge(args: argparse.Namespace) -> int:
    """Gộp các trang đã xong thành một JSONL, kiểm tra lại mọi tài liệu thuộc split train."""
    out_dir = Path(args.out_dir)
    with Path(args.sources).open(encoding="utf-8-sig", newline="") as handle:
        split = {r["doc_id"]: r["split"] for r in csv.DictReader(handle)}
    pages = sorted((out_dir / "pages" / args.engine.replace("+", "_")).glob("*.json"))
    rows = []
    for path in pages:
        record = json.loads(path.read_text(encoding="utf-8"))
        if split.get(record["doc_id"]) != "train" or record["engine"] != args.engine:
            raise ValueError(f"{path.name}: không thuộc train hoặc khác bộ OCR")
        rows.extend(record["pairs"])
    out = out_dir / "pairs.jsonl"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)
    changed = sum(r["source"] != r["target"] for r in rows)
    print(json.dumps({"pages": len(pages), "pairs": len(rows), "changed": changed,
                      "documents": len({r["doc_id"] for r in rows})}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "merge"))
    parser.add_argument("--sources", default=str(ROOT / "data/v3/sources_v3.csv"))
    parser.add_argument("--pdf_dir", default=str(ROOT / "data/v3/pdf"))
    parser.add_argument("--out_dir", default=str(OUT))
    parser.add_argument("--engine", default="pp-ocrv5+vietocr")
    parser.add_argument("--pages_per_doc", type=int, default=20)
    parser.add_argument("--min_digital_pages", type=int, default=21)
    args = parser.parse_args(argv)
    return (command_generate if args.command == "generate" else command_merge)(args)


if __name__ == "__main__":
    sys.exit(main())
