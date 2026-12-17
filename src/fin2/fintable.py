"""FinTable-Check: clean statement tables from digital PDFs, controlled error injection, scoring.

build:    PDFs (no train split, no bank/securities/insurance forms) -> statements whose VAS equations
          all pass on the text layer -> tables/*.json
inject:   seeded single/double errors -> data/v3/fintable_check/cases.jsonl
evaluate: branch A, run the engine on every injected case -> metrics JSON
ocr:      branch B, render clean pages with scan noise, OCR, parse and audit end to end
real:     branch B on real scanned audited statements (test split); pass rate needs no labels
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image  # noqa: E402

from fin2.contracts import Table  # noqa: E402
from fin2.engine import audit, build_ledger, choose_b02_convention, instances, variants  # noqa: E402
from fin2.normalize import format_number  # noqa: E402

OUT = ROOT / "data/v3/fintable_check"
SEED = 20261216
LOW_CONF = 35.0


def extract_document(pdf: Path) -> list[tuple[int, Table]]:
    import pymupdf

    from fin2.pipeline import parse_words, pdf_words, statement_block
    from fin2.triage import classify_pdf_page

    tables = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            kind, section = classify_pdf_page(page)
            if kind != "digital" or section not in ("B01", "B02", "B03"):
                continue
            scale = 2.0
            result = parse_words(pdf.stem, page.number + 1, pdf_words(page, scale),
                                 width=int(page.rect.width * scale), height=int(page.rect.height * scale),
                                 kind=kind, engine="pdf-text", builder="digital", page_text=page.get_text())
            tables += [(page.number + 1, t) for t in result.tables if t.section in ("B01", "B02", "B03")]
    block = set(statement_block([p for p, _ in tables]))
    return [(p, t) for p, t in tables if p in block]


FINANCIAL_SECTORS = {"bank", "securities", "insurance"}


def clean_sections(doc_id: str, tables: list[tuple[int, Table]]) -> list[tuple[int, Table]]:
    """Keep each statement (B01/B02/B03) whose own equations all pass, then require the rest to pass too."""
    kept = list(tables)
    while kept:
        result = audit(doc_id, kept)
        failing = {e.id.split("-")[1].upper() for e in result.equations if e.status != "pass" and e.id[3] == "b"}
        cross = [e for e in result.equations if e.status != "pass" and e.id.startswith("eq-x-")]
        if not failing and not cross:
            return kept
        drop = failing or {"B03"}
        kept = [(p, t) for p, t in kept if t.section not in drop]
    return []


def command_build(args: argparse.Namespace) -> int:
    import csv

    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "tables").glob("*.json"):
        old.unlink()
    meta = {}
    sources = ROOT / "data/v3/sources_v3.csv"
    if sources.is_file():
        with sources.open(encoding="utf-8", newline="") as handle:
            meta = {r["doc_id"]: r for r in csv.DictReader(handle)}
    report = []
    for pdf in sorted(Path(args.pdf_dir).glob("*.pdf")):
        row = meta.get(pdf.stem, {})
        if row.get("split") == "train" or row.get("sector") in FINANCIAL_SECTORS:
            continue
        tables = extract_document(pdf)
        result = audit(pdf.stem, tables)
        kept = clean_sections(pdf.stem, tables)
        kept_result = audit(pdf.stem, kept) if kept else None
        entry = {"doc_id": pdf.stem, "sections": sorted({t.section for _, t in tables}),
                 "equations": result.audit_score.total, "passed": result.audit_score.passed,
                 "kept_sections": sorted({t.section for _, t in kept}),
                 "kept_equations": kept_result.audit_score.total if kept_result else 0}
        entry["kept"] = entry["kept_equations"] >= args.min_equations
        report.append(entry)
        if entry["kept"]:
            payload = {"doc_id": pdf.stem, "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                       "tables": [{"page": p, "table": t.model_dump()} for p, t in kept]}
            (OUT / "tables" / f"{pdf.stem}.json").write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        if entry["equations"]:
            print(json.dumps(entry, ensure_ascii=False), flush=True)
    (OUT / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"kept {sum(e['kept'] for e in report)} documents")
    return 0


def load_tables(doc_id: str) -> list[tuple[int, Table]]:
    payload = json.loads((OUT / "tables" / f"{doc_id}.json").read_text(encoding="utf-8"))
    return [(item["page"], Table.model_validate(item["table"])) for item in payload["tables"]]


def covered_cells(tables: list[tuple[int, Table]]) -> list[str]:
    ledger = build_ledger(tables)
    insts = instances(ledger, choose_b02_convention(ledger))
    return sorted({cid for inst in insts for cid in inst.cells()})


def command_inject(args: argparse.Namespace) -> int:
    rng = random.Random(SEED)
    cases = []
    for path in sorted((OUT / "tables").glob("*.json")):
        doc_id = path.stem
        tables = load_tables(doc_id)
        ledger = build_ledger(tables)
        cells = covered_cells(tables)
        for kind, count in (("clean", args.clean), ("single", args.single), ("double", args.double)):
            for k in range(count):
                picked = [] if kind == "clean" else rng.sample(cells, 1 if kind == "single" else 2)
                injections = []
                for cid in picked:
                    options = sorted(variants(ledger.cells[cid], ledger.values[cid]))
                    value, rule = rng.choice(options)
                    injections.append({"cell_id": cid, "original": ledger.values[cid],
                                       "corrupted": value, "rule": rule})
                cases.append({"case_id": f"{doc_id}-{kind}-{k:03d}", "doc_id": doc_id, "kind": kind,
                              "injections": injections})
    with (OUT / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{len(cases)} cases")
    return 0


def apply_case(tables: list[tuple[int, Table]], case: dict, conf: float | None) -> list[tuple[int, Table]]:
    changes = {inj["cell_id"]: inj["corrupted"] for inj in case["injections"]}
    out = []
    for page, table in tables:
        table = table.model_copy(deep=True)
        for row in table.rows:
            for cell in row.cells:
                if cell.cell_id in changes:
                    value = changes[cell.cell_id]
                    cell.numeric_value = value
                    cell.text = cell.corrected_text = format_number(value, table.thousands)
                    cell.ocr_conf = LOW_CONF if conf is not None else None
                elif conf is not None and cell.numeric_value is not None:
                    cell.ocr_conf = conf
        out.append((page, table))
    return out


def score(cases: list[dict], conf: float | None) -> dict:
    cache: dict[str, list[tuple[int, Table]]] = {}
    totals = {"clean": 0, "clean_flagged": 0, "corrupted": 0, "detected": 0, "localized": 0,
              "suggestions": 0, "correct_suggestions": 0, "repaired_cases": 0, "ambiguous_cases": 0,
              "equations": 0, "equations_passed": 0}
    by_kind: dict[str, dict[str, int]] = {}
    for case in cases:
        tables = cache.setdefault(case["doc_id"], load_tables(case["doc_id"]))
        result = audit(case["case_id"], apply_case(tables, case, conf))
        bad = [e for e in result.equations if e.status != "pass"]
        totals["equations"] += len(result.equations)
        totals["equations_passed"] += len(result.equations) - len(bad)
        kind = by_kind.setdefault(case["kind"], {"n": 0, "detected": 0, "repaired": 0, "ambiguous": 0})
        kind["n"] += 1
        if not case["injections"]:
            totals["clean"] += 1
            totals["clean_flagged"] += bool(bad)
            kind["detected"] += bool(bad)
            continue
        totals["corrupted"] += 1
        injected = {i["cell_id"]: i["original"] for i in case["injections"]}
        flagged = {c for e in bad for c in e.involved_cells}
        suggestions = {e.suggestion.cell_id: e.suggestion.proposed_value for e in bad if e.suggestion}
        correct = {c: v for c, v in suggestions.items() if injected.get(c) == v}
        totals["detected"] += bool(bad)
        totals["localized"] += set(injected) <= flagged
        totals["suggestions"] += len(suggestions)
        totals["correct_suggestions"] += len(correct)
        repaired = len(correct) == len(injected) and len(suggestions) == len(correct)
        ambiguous = any(e.status == "ambiguous" for e in bad)
        totals["repaired_cases"] += repaired
        totals["ambiguous_cases"] += ambiguous
        kind["detected"] += bool(bad)
        kind["repaired"] += repaired
        kind["ambiguous"] += ambiguous

    def ratio(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    tp, fp = totals["detected"], totals["clean_flagged"]
    fn = totals["corrupted"] - tp
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else None
    return {
        "cases": len(cases),
        "equation_pass_rate": ratio(totals["equations_passed"], totals["equations"]),
        "error_detection": {"precision": precision, "recall": recall, "f1": f1},
        "false_positive_rate": ratio(fp, totals["clean"]),
        "localization_rate": ratio(totals["localized"], totals["corrupted"]),
        "unique_repair_accuracy": ratio(totals["repaired_cases"], totals["corrupted"]),
        "suggestion_precision": ratio(totals["correct_suggestions"], totals["suggestions"]),
        "ambiguity_rate": ratio(totals["ambiguous_cases"], totals["corrupted"]),
        "by_kind": by_kind,
        "counts": totals,
    }


def command_evaluate(args: argparse.Namespace) -> int:
    cases = [json.loads(line) for line in (OUT / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    corrupted = [c for c in cases if c["injections"]]
    report = {
        "seed": SEED,
        "systems": {
            "ocr_raw": {"error_detection_recall": 0.0, "unique_repair_accuracy": 0.0,
                        "note": "no consistency check; every corrupted value is accepted"},
            "ocr_guard_v2": {"error_detection_recall": 0.0, "unique_repair_accuracy": 0.0,
                             "note": "guard-v2 blocks model edits to numbers but never checks totals"},
            "symbolic_engine": score(cases, conf=None),
            "symbolic_engine_conf": score(cases, conf=95.0),
        },
        "corrupted_cases": len(corrupted),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["systems"]["symbolic_engine"], ensure_ascii=False, indent=2))
    return 0


OCR_CACHE = ROOT / "results/v3/cache/ocr"


def cached_ocr(key: str, image: Image.Image, engine: str):
    """OCR words cached on disk by page key, so table parsing can be re-run without OCR."""
    from fin2.service import ocr_words
    from fin2.tables import Word

    path = OCR_CACHE / f"{key}.{engine}.json"
    if path.is_file():
        return [Word(**w) for w in json.loads(path.read_text(encoding="utf-8"))], 0.0
    started = time.perf_counter()
    words = ocr_words(image, "vi", engine)
    seconds = time.perf_counter() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([w.__dict__ for w in words], ensure_ascii=False), encoding="utf-8")
    return words, seconds


def ledger_keys(tables: list[tuple[int, Table]]) -> dict[tuple[str, str, str], int]:
    ledger = build_ledger(tables)
    return {key: ledger.values[cids[0]] for key, cids in ledger.index.items()}


def command_ocr(args: argparse.Namespace) -> int:
    """Branch B: render clean statement pages, add scan noise, OCR, parse and audit end to end."""
    import pymupdf

    from build_dataset import add_noise
    from fin2.pipeline import parse_words

    report: dict = {"engine": args.engine, "max_docs": args.max_docs, "levels": {}}
    for level in args.levels.split(","):
        totals = {"gt_cells": 0, "zero_missing": 0, "found": 0, "exact": 0, "wrong": 0, "wrong_flagged": 0,
                  "correct_flagged": 0, "suggestions": 0, "correct_suggestions": 0,
                  "equations": 0, "passed": 0, "pages": 0, "seconds": 0.0}
        paths = sorted((OUT / "tables").glob("*.json"),
                       key=lambda p: hashlib.sha256(f"{SEED}:{p.stem}".encode()).hexdigest())[:args.max_docs]
        for path in sorted(paths):
            doc_id = path.stem
            clean = load_tables(doc_id)
            truth = ledger_keys(clean)
            pages = sorted({p for p, _ in clean})
            ocr_tables = []
            with pymupdf.open(Path(args.pdf_dir) / f"{doc_id}.pdf") as doc:
                for page_no in pages:
                    pix = doc[page_no - 1].get_pixmap(dpi=300, alpha=False)
                    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    seed = int(hashlib.sha256(f"{SEED}:{doc_id}:{page_no}:{level}".encode()).hexdigest()[:8], 16)
                    noisy = add_noise(image, level, seed)
                    words, seconds = cached_ocr(f"{doc_id}_p{page_no}_{level}", noisy, args.engine)
                    result = parse_words(doc_id, page_no, words, width=noisy.width, height=noisy.height,
                                         kind="scan", engine=args.engine, builder="borderless")
                    totals["seconds"] += seconds
                    totals["pages"] += 1
                    ocr_tables += [(page_no, t) for t in result.tables if t.section in ("B01", "B02", "B03")]
            result = audit(doc_id, ocr_tables)
            ledger = build_ledger(ocr_tables)
            flagged = {c for e in result.equations if e.status != "pass" for c in e.involved_cells}
            proposals = {e.suggestion.cell_id: e.suggestion.proposed_value for e in result.equations if e.suggestion}
            totals["equations"] += result.audit_score.total
            totals["passed"] += result.audit_score.passed
            for key, value in truth.items():
                totals["gt_cells"] += 1
                cids = ledger.index.get(key)
                if not cids:
                    totals["zero_missing"] += value == 0
                    continue
                cid = cids[0]
                totals["found"] += 1
                if ledger.values[cid] == value:
                    totals["exact"] += 1
                    totals["correct_flagged"] += cid in flagged
                else:
                    totals["wrong"] += 1
                    totals["wrong_flagged"] += cid in flagged
                if cid in proposals:
                    totals["suggestions"] += 1
                    totals["correct_suggestions"] += proposals[cid] == value

        def ratio(a: float, b: float) -> float | None:
            return round(a / b, 4) if b else None

        report["levels"][level] = {
            "cell_recall": ratio(totals["found"], totals["gt_cells"]),
            "cell_recall_nonzero": ratio(totals["found"], totals["gt_cells"] - totals["zero_missing"]),
            "num_acc_found": ratio(totals["exact"], totals["found"]),
            "num_acc_all": ratio(totals["exact"], totals["gt_cells"]),
            "equation_pass_rate": ratio(totals["passed"], totals["equations"]),
            "ocr_error_detection_recall": ratio(totals["wrong_flagged"], totals["wrong"]),
            "correct_cells_flagged_rate": ratio(totals["correct_flagged"], totals["exact"]),
            "suggestion_precision": ratio(totals["correct_suggestions"], totals["suggestions"]),
            "seconds_per_page_uncached": ratio(totals["seconds"], totals["pages"]),
            "counts": {k: round(v, 2) if isinstance(v, float) else v for k, v in totals.items()},
        }
        print(level, json.dumps(report["levels"][level], ensure_ascii=False))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def command_real(args: argparse.Namespace) -> int:
    """Branch B on real scans: audited statements must balance, so the pass rate needs no labels."""
    import csv

    import pymupdf

    from fin2.pipeline import parse_words

    with (ROOT / "data/v3/sources_v3.csv").open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["kind"] == "BCTC" and r["split"] == "test"
                and r["sector"] not in FINANCIAL_SECTORS]
    rows = sorted(rows, key=lambda r: hashlib.sha256(f"{SEED}:{r['doc_id']}".encode()).hexdigest())[:args.max_docs]
    docs = []
    for row in rows:
        tables, seconds, pages_read = [], 0.0, 0
        with pymupdf.open(ROOT / "data/v3/pdf" / f"{row['doc_id']}.pdf") as doc:
            for index in range(min(args.max_pages, doc.page_count)):
                pix = doc[index].get_pixmap(dpi=args.dpi, alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                words, spent = cached_ocr(f"{row['doc_id']}_p{index + 1}_real{args.dpi}", image, args.engine)
                result = parse_words(row["doc_id"], index + 1, words, width=image.width, height=image.height,
                                     kind="scan", engine=args.engine, builder="borderless")
                seconds += spent
                pages_read += 1
                tables += [(index + 1, t) for t in result.tables if t.section in ("B01", "B02", "B03")]
        result = audit(row["doc_id"], tables)
        score = result.audit_score
        docs.append({
            "doc_id": row["doc_id"], "pages_read": pages_read, "statement_pages": sorted({p for p, _ in tables}),
            "sections": sorted({t.section for _, t in tables}), "equations": score.total, "passed": score.passed,
            "fail": score.fail_count, "ambiguous": score.ambiguous_count,
            "unique_suggestions": sum(1 for e in result.equations if e.suggestion),
            "seconds_per_page": round(seconds / max(1, pages_read), 2),
            "failing": [{"formula": e.formula, "delta": e.delta, "trace": e.reasoning_trace}
                        for e in result.equations if e.status != "pass"][:20],
        })
        print(json.dumps({k: v for k, v in docs[-1].items() if k != "failing"}, ensure_ascii=False), flush=True)
    equations = sum(d["equations"] for d in docs)
    report = {"engine": args.engine, "dpi": args.dpi, "documents": docs,
              "equation_pass_rate": round(sum(d["passed"] for d in docs) / equations, 4) if equations else None}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--pdf_dir", default=str(ROOT / "data/v3/pdf"))
    build.add_argument("--min_equations", type=int, default=10)
    inject = sub.add_parser("inject")
    inject.add_argument("--clean", type=int, default=10)
    inject.add_argument("--single", type=int, default=40)
    inject.add_argument("--double", type=int, default=20)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--out", default=str(ROOT / "results/v3/fintable_check_A.json"))
    ocr = sub.add_parser("ocr")
    ocr.add_argument("--pdf_dir", default=str(ROOT / "data/v3/pdf"))
    ocr.add_argument("--engine", default="pp-ocrv5")
    ocr.add_argument("--levels", default="light,heavy")
    ocr.add_argument("--max_docs", type=int, default=6, help="seeded sample; OCR on CPU is ~1 min/page")
    ocr.add_argument("--out", default=str(ROOT / "results/v3/fintable_check_B.json"))
    real = sub.add_parser("real")
    real.add_argument("--engine", default="pp-ocrv5")
    real.add_argument("--dpi", type=int, default=200)
    real.add_argument("--max_docs", type=int, default=3)
    real.add_argument("--max_pages", type=int, default=14, help="statements sit right after the audit report")
    real.add_argument("--out", default=str(ROOT / "results/v3/fintable_check_B_real.json"))
    args = parser.parse_args(argv)
    commands = {"build": command_build, "inject": command_inject, "evaluate": command_evaluate,
                "ocr": command_ocr, "real": command_real}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
