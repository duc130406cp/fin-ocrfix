"""Run the full application path on real scanned BCTC and record what a reviewer would check.

Only train-split documents are used, so heldout and test stay untouched.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.request
from collections import Counter
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from openpyxl import load_workbook  # noqa: E402

from fin2 import export, service  # noqa: E402
from fin2.corpus import USER_AGENT  # noqa: E402
from fin2.sessions import DocumentStore  # noqa: E402

STATEMENTS = ("B01", "B02", "B03")


def pick_documents(sources: Path, count: int) -> list[dict]:
    """One scanned BCTC per company, spread over sectors, 8 to 60 pages, train split only."""
    with sources.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["kind"] == "BCTC" and r["split"] == "train" and 8 <= int(r["pages"]) <= 60
                and int(r["scan_pages"]) == int(r["pages"])]
    rows.sort(key=lambda r: (r["year"] != "2024", r["doc_id"]))
    chosen, sectors, tickers = [], Counter(), set()
    for row in rows:
        if row["ticker"] in tickers or sectors[row["sector"]] >= 2:
            continue
        chosen.append(row)
        tickers.add(row["ticker"])
        sectors[row["sector"]] += 1
        if len(chosen) == count:
            break
    return chosen


def fetch_pdf(row: dict, path: Path) -> bool:
    """Download a missing PDF; keep it only if its SHA-256 matches the source table."""
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]:
        return True
    try:
        request = urllib.request.Request(row["url"], headers={"User-Agent": USER_AGENT})
        data = urllib.request.urlopen(request, timeout=180).read()
    except (OSError, ValueError, http.client.HTTPException):
        return False
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return True


def run_document(store: DocumentStore, row: dict, pdf: Path, out_dir: Path) -> dict:
    started = time.perf_counter()
    session = store.create(pdf.read_bytes(), pdf.name)
    pages = []
    for number in range(1, session.page_count + 1):
        result = service.parse_page(store, session.document_id, number, post_ocr=True)
        pages.append({"page": number, "section": result.section, "engine": result.engine,
                      "tables": len(result.tables), "rows": sum(len(t.rows) for t in result.tables),
                      "numeric_cells": sum(c.numeric_value is not None for t in result.tables
                                           for r in t.rows for c in r.cells),
                      "post_ocr_changed": sum(line.corrected_text != line.text for line in result.prose_lines),
                      "seconds": result.seconds})
    statement_pages = [p["page"] for p in pages if p["section"] in STATEMENTS and p["tables"]]
    audit = service.run_audit(store, session.document_id, report_year=int(row["year"]))
    parses = store.all_parses(session.document_id)
    workbook = export.build_workbook(parses, audit)
    html = export.build_report_html(parses, audit, pdf.name)
    stem = out_dir / row["doc_id"]
    stem.with_suffix(".xlsx").write_bytes(workbook)
    stem.with_suffix(".html").write_text(html, encoding="utf-8")
    sheets = load_workbook(BytesIO(workbook))
    sum_formulas = sum(isinstance(c.value, str) and c.value.startswith("=SUM")
                       for ws in sheets.worksheets for r in ws.iter_rows() for c in r)
    status = Counter(e.status for e in audit.equations)
    by_section = Counter(p["section"] for p in pages if p["tables"])
    failing = [{"id": e.id, "page": e.page, "formula": e.formula, "delta": e.delta,
                "suggestion": e.suggestion.proposed_value if e.suggestion else None}
               for e in audit.equations if e.status == "fail"][:15]
    return {"doc_id": row["doc_id"], "sector": row["sector"], "year": row["year"],
            "pages": session.page_count, "statement_pages": statement_pages,
            "table_pages_by_section": dict(by_section),
            "numeric_cells": sum(p["numeric_cells"] for p in pages),
            "equations": dict(status), "pass_rate": audit.audit_score.pass_rate,
            "sum_formulas_in_excel": sum_formulas, "failing_equations": failing,
            "seconds": round(time.perf_counter() - started, 1),
            "seconds_per_page": round(sum(p["seconds"] for p in pages) / max(1, len(pages)), 2),
            "page_detail": pages}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "data/v3/sources_v3.csv")
    parser.add_argument("--pdf_dir", type=Path, default=ROOT / "data/v3/pdf")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--exports", type=Path, required=True, help="Excel and HTML outputs, kept out of Git")
    parser.add_argument("--out", type=Path, default=ROOT / "results/v3/local/real_trial.json")
    args = parser.parse_args(argv)
    args.exports.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("DEMO_BYT5_OCR_PATH") or "duc130406cp/fin-ocrfix-byt5-base-ocr"
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {"documents": []}
    if report.get("byt5_model", model) != model:
        raise SystemExit(f"{args.out} được chạy với mô hình khác; dùng --out khác và thư mục phiên mới")
    report["byt5_model"] = model
    done = {d["doc_id"] for d in report["documents"]}
    store = DocumentStore()
    missing = []
    for row in pick_documents(args.sources, args.count):
        if row["doc_id"] in done:
            continue
        pdf = args.pdf_dir / f"{row['doc_id']}.pdf"
        if not fetch_pdf(row, pdf):
            missing.append(row["doc_id"])
            continue
        item = run_document(store, row, pdf, args.exports)
        report["documents"].append(item)
        report["engine"] = service.default_engine("vi")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(args.out)
        print(json.dumps({k: item[k] for k in ("doc_id", "pages", "statement_pages", "equations",
                                                  "sum_formulas_in_excel", "seconds")}), flush=True)
    if missing:
        print(f"không tải được PDF hoặc sai SHA-256: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
