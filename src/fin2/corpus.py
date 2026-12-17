"""v3 corpus for the tickers in data/v3/universe.csv: audited statements (BCTC, 2022-2025, mostly scans)
and annual reports (BCTN, digital text layer used as numeric ground truth).

probe:    find public PDF URLs (same CDN as the v2 sources) -> data/v3/sources_v3.csv
download: fetch PDFs into data/v3/pdf/ (ignored by git), verify %PDF and record sha256
inspect:  page triage (digital / scan / broken_font, B01-B03 pages) per PDF
split:    leakage-safe split by ownership group, inheriting every v2 held-out ticker
lock:     freeze data/v3 (sha256 of evaluation files, generating code and PDFs); later runs verify it

Splits: v2 test/val/scan tickers and their related companies stay "heldout"; other ownership groups
are assigned "train" or "test" by sha256(seed:group), so related companies never straddle splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

V3 = ROOT / "data/v3"
PDF_DIR = V3 / "pdf"
SOURCES = V3 / "sources_v3.csv"
SEED = 20261216
YEARS = (2022, 2023, 2024, 2025)
EXCHANGES = ("HOSE", "HNX", "UPCOM")
# BCTC: audited statements (mostly signed scans). BCTN: annual reports with a digital text layer (ground truth).
PATTERNS = {
    "BCTC": ("https://static2.vietstock.vn/data/{exchange}/{year}/BCTC/VN/NAM/{ticker}_Baocaotaichinh_{year}_{variant}.pdf",
             ("Kiemtoan_Hopnhat", "Kiemtoan")),
    "BCTN": ("https://static2.vietstock.vn/data/{exchange}/{year}/BCTN/VN/{ticker}_Baocaothuongnien_{year}.pdf", ("",)),
}
FIELDS = ("doc_id", "ticker", "sector", "kind", "year", "exchange", "variant", "lang", "url", "sha256", "bytes", "pages",
          "digital_pages", "scan_pages", "broken_font_pages", "statement_pages", "split", "group")
USER_AGENT = "fin-ocrfix-research/3.0"
# Control links missing from the v2 ownership table (majority-owned listed subsidiaries).
EXTRA_LINKS = {"VRE": "VIC", "VHM": "VIC", "BSI": "BID"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_sources(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (r["ticker"], r["year"], r.get("kind") or "BCTC"))
    with SOURCES.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def is_pdf_url(url: str) -> bool:
    request = urllib.request.Request(url, headers={"Range": "bytes=0-1023", "User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return b"%PDF-" in response.read(1024)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return False


def probe_one(ticker: str, year: int, kind: str) -> dict | None:
    pattern, variants = PATTERNS[kind]
    for exchange in EXCHANGES:
        for variant in variants:
            url = pattern.format(exchange=exchange, year=year, ticker=ticker, variant=variant)
            time.sleep(0.3)
            if is_pdf_url(url):
                return {"ticker": ticker, "year": str(year), "kind": kind, "exchange": exchange,
                        "variant": variant, "url": url}
    return None


def command_probe(args: argparse.Namespace) -> int:
    universe = read_csv(V3 / "universe.csv")
    sectors = {row["ticker"]: row["sector"] for row in universe}
    known = {r["doc_id"]: {**r, "kind": r.get("kind") or "BCTC"} for r in read_csv(SOURCES)} if SOURCES.is_file() else {}
    years = [int(y) for y in args.years.split(",")]
    tickers = list(sectors)
    if args.eval_only:
        evaluation = {r["ticker"] for r in known.values() if r.get("split") in ("test", "heldout")}
        tickers = [t for t in tickers if t in evaluation and sectors[t] not in ("bank", "securities", "insurance")]
    jobs = [(t, y, args.kind) for t in tickers for y in years if f"{t}_{y}_{args.kind}_VI" not in known]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for found in pool.map(lambda job: probe_one(*job), jobs):
            if found:
                doc_id = f"{found['ticker']}_{found['year']}_{found['kind']}_VI"
                known[doc_id] = {**found, "doc_id": doc_id, "sector": sectors[found["ticker"]], "lang": "vi"}
                print(doc_id, found["exchange"], found["variant"], flush=True)
    write_sources(list(known.values()))
    print(f"{len(known)} documents in {SOURCES.relative_to(ROOT)}")
    return 0


def fetch(row: dict) -> dict:
    target = PDF_DIR / f"{row['doc_id']}.pdf"
    if not target.is_file():
        request = urllib.request.Request(row["url"], headers={"User-Agent": USER_AGENT})
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(request, timeout=300) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        partial.replace(target)
    data = target.read_bytes()
    if b"%PDF-" not in data[:1024]:
        target.unlink()
        raise ValueError(f"{row['doc_id']}: not a PDF")
    digest = hashlib.sha256(data).hexdigest()
    if row.get("sha256") and row["sha256"] != digest:
        raise ValueError(f"{row['doc_id']}: sha256 changed upstream ({row['sha256'][:12]} -> {digest[:12]})")
    return {**row, "sha256": digest, "bytes": str(len(data))}


def command_download(args: argparse.Namespace) -> int:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_csv(SOURCES)
    subset = bool(args.splits or args.min_digital_pages)
    if subset:
        splits = set(args.splits.split(",")) if args.splits else None
        rows = [r for r in rows if (splits is None or r["split"] in splits)
                and int(r["digital_pages"] or 0) >= args.min_digital_pages]
    done, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, row): row for row in rows}
        for future, row in futures.items():
            try:
                done.append(future.result())
            except (OSError, ValueError, urllib.error.URLError) as exc:
                failed.append(row["doc_id"])
                print("FAIL", row["doc_id"], exc)
                done.append(row)
    if not subset:
        write_sources(done)
    print(f"{len(rows) - len(failed)}/{len(rows)} PDFs verified")
    return 1 if failed else 0


def inspect_pdf(row: dict) -> dict:
    import pymupdf

    from fin2.triage import classify_pdf_page

    kinds, statements = Counter(), 0
    with pymupdf.open(PDF_DIR / f"{row['doc_id']}.pdf") as doc:
        for page in doc:
            kind, section = classify_pdf_page(page)
            kinds[kind] += 1
            statements += section in ("B01", "B02", "B03")
        pages = doc.page_count
    return {**row, "pages": str(pages), "digital_pages": str(kinds["digital"]), "scan_pages": str(kinds["scan"]),
            "broken_font_pages": str(kinds["broken_font"]), "statement_pages": str(statements)}


def command_inspect(args: argparse.Namespace) -> int:
    rows = [r for r in read_csv(SOURCES)]
    out = []
    for row in rows:
        if (PDF_DIR / f"{row['doc_id']}.pdf").is_file():
            out.append(inspect_pdf(row))
        else:
            out.append(row)
    write_sources(out)
    return 0


def heldout_tickers() -> set[str]:
    from sources_v2 import EN_STRATA, SCAN, SCAN_APP, TEST_V1, VAL, VI_STRATA

    held = set(TEST_V1) | set(VAL) | set(SCAN) | set(SCAN_APP)
    held |= {t for members in VI_STRATA.values() for t in members}
    held |= {t for members in EN_STRATA.values() for t in members}
    return held


def ownership_groups(tickers: set[str]) -> dict[str, str]:
    """Union-find over v2 control links: parent/subsidiary rows and companies sharing a parent group.

    Holdings below control (e.g. a state holder with minority stakes) do not link companies, as in v2.
    """
    parent = {t: t for t in tickers}

    def find(t: str) -> str:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    def union(a: str, b: str) -> None:
        parent.setdefault(a, a)
        parent.setdefault(b, b)
        parent[find(b)] = find(a)

    path = ROOT / "data/v2/ownership.csv"
    if path.is_file():
        for row in read_csv(path):
            if row["relation"] not in ("parent", "subsidiary"):
                continue
            name = row["parent_or_group"]
            union(row["ticker"], f"group:{name.split('(')[0].strip().lower()}")
            mentioned = re.findall(r"\b[A-Z]{3}\b", name) + [t.strip() for t in row["related_to"].split(";")]
            for other in mentioned:
                if other and other in tickers:
                    union(row["ticker"], other)
    for child, owner in EXTRA_LINKS.items():
        if child in tickers and owner in tickers:
            union(owner, child)
    return {t: find(t) for t in tickers}


def command_split(args: argparse.Namespace) -> int:
    rows = read_csv(SOURCES)
    tickers = {r["ticker"] for r in rows}
    held = heldout_tickers()
    groups = ownership_groups(tickers | held)
    held_groups = {groups[t] for t in held if t in groups}
    for row in rows:
        group = groups[row["ticker"]]
        row["group"] = group
        if group in held_groups:
            row["split"] = "heldout"
        else:
            bucket = int(hashlib.sha256(f"{SEED}:{group}".encode()).hexdigest(), 16) % 100
            row["split"] = "test" if bucket < args.test_pct else "train"
    by_split = defaultdict(set)
    for row in rows:
        by_split[row["split"]].add(row["group"])
    overlap = [(a, b) for a in by_split for b in by_split if a < b and by_split[a] & by_split[b]]
    if overlap:
        raise SystemExit(f"ownership groups straddle splits: {overlap}")
    write_sources(rows)
    stats = {
        "documents": len(rows),
        "companies": len(tickers),
        "kinds": dict(sorted(Counter(r.get("kind") or "BCTC" for r in rows).items())),
        "years": dict(sorted(Counter(r["year"] for r in rows).items())),
        "sectors": dict(sorted(Counter(r["sector"] for r in rows).items())),
        "splits": {s: {"documents": sum(r["split"] == s for r in rows),
                       "companies": len({r["ticker"] for r in rows if r["split"] == s})} for s in sorted(by_split)},
        "pages": sum(int(r["pages"] or 0) for r in rows),
        "digital_pages": sum(int(r["digital_pages"] or 0) for r in rows),
        "scan_pages": sum(int(r["scan_pages"] or 0) for r in rows),
        "broken_font_pages": sum(int(r["broken_font_pages"] or 0) for r in rows),
        "statement_pages": sum(int(r["statement_pages"] or 0) for r in rows),
    }
    (V3 / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def command_lock(args: argparse.Namespace) -> int:
    """Freeze v3: hash every evaluation file and the code that produced it; refuse to overwrite silently."""
    lock_path = V3 / "dataset_v3.lock.json"
    files = sorted(p for p in V3.rglob("*") if p.is_file() and p.suffix in (".csv", ".json", ".jsonl")
                   and p != lock_path and PDF_DIR not in p.parents)
    code = sorted((ROOT / "src/fin2").glob("*.py"))
    payload = {
        "version": "v3",
        "seed": SEED,
        "files": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in files},
        "code_sha256_lf": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in code},
        "pdfs": {r["doc_id"]: r["sha256"] for r in read_csv(SOURCES) if r.get("sha256")} if SOURCES.is_file() else {},
    }
    if lock_path.is_file() and not args.force:
        old = json.loads(lock_path.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(old["files"]) | set(payload["files"])
                         if old["files"].get(k) != payload["files"].get(k))
        if changed:
            raise SystemExit("v3 is locked; these files changed: " + ", ".join(changed))
        print("lock verified")
        return 0
    lock_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"locked {len(payload['files'])} files, {len(payload['pdfs'])} PDFs")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe")
    probe.add_argument("--kind", choices=sorted(PATTERNS), default="BCTC")
    probe.add_argument("--years", default=",".join(map(str, YEARS)))
    probe.add_argument("--workers", type=int, default=4)
    probe.add_argument("--eval_only", action="store_true", help="only non-financial test/heldout tickers")
    download = sub.add_parser("download")
    download.add_argument("--workers", type=int, default=3)
    download.add_argument("--splits", default="", help="comma list, e.g. heldout,test; sources_v3.csv is left as is")
    download.add_argument("--min_digital_pages", type=int, default=0)
    sub.add_parser("inspect")
    split = sub.add_parser("split")
    split.add_argument("--test_pct", type=int, default=20)
    lock = sub.add_parser("lock")
    lock.add_argument("--force", action="store_true", help="rewrite the lock (only before the freeze)")
    args = parser.parse_args(argv)
    commands = {"probe": command_probe, "download": command_download, "inspect": command_inspect,
                "split": command_split, "lock": command_lock}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
