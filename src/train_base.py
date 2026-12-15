#!/usr/bin/env python3
"""v2 · Dòng gốc train và val-train từ kết quả bộ trích v2.

Theo kế hoạch v2 mục 4.1 và 4.3. Đầu vào là kết quả `datagen_v2 extract` (cờ allow_bg_image và
split_spreads, mọi cổng trang và cổng dòng; ngưỡng cổng lệch lớp văn bản để mở khi trích) trên PDF
đầy đủ của 24 doanh nghiệp train (data/v2/sources_train.csv) và 4 doanh nghiệp val
(data/v2/sources_valtrain.csv). Các bước, theo thứ tự:

1. Cổng lệch lớp văn bản: ngưỡng là phân vị 99% (hạng gần nhất) CER ảnh sạch gộp theo trang hoặc
   nửa trang, trên mọi trang không có ảnh nền của 4 doanh nghiệp val; trang vượt ngưỡng bị loại.
2. Val-train bỏ hẳn các trang trong khoảng trang BCTC của val (cột fs_page_* của
   sources_valtrain.csv); dòng ở đó không xuất hiện trong file dòng gốc.
3. Nhãn phần: trang ngoài khoảng BCTC đã ghi là narrative; trong khoảng, trang có dấu hiệu theo
   datagen_v2.page_section giữ nhãn đó, trang không có dấu hiệu nối tiếp notes nếu trang trước
   trong khoảng là notes, còn lại là statements. Tài liệu không có khoảng BCTC dạng văn bản
   (BCTC là ảnh hoặc không có) được gắn narrative toàn bộ.
4. File PDF dùng chung cho hai ngôn ngữ (HAH): dòng không xác định được ngôn ngữ bị loại, để một
   dòng không thuộc cả hai tài liệu.
5. Dòng trùng chính xác trong cùng (tập, doanh nghiệp, ngôn ngữ) giữa các tài liệu (HDB có hai
   file mỗi ngôn ngữ) chỉ giữ bản đầu theo (doc_id, trang).
6. Giới hạn mỗi (tập, doanh nghiệp, ngôn ngữ) 2.500 dòng: lấy mẫu không hoàn lại có trọng số,
   dòng của trang thuyết minh (notes) trọng số 2, còn lại 1; khóa u^(1/w) với u lấy từ
   sha256("<seed>:<base_id>"), giữ các khóa lớn nhất. Dòng đủ điều kiện mà không được chọn được
   giữ lại với gate "cap" làm dự trữ.

Không dựng phần phụ dòng ngắn, ô bảng hay dòng số: kế hoạch mục 4.3 loại phần này khỏi dữ liệu
chế độ OCR.

Đầu ra: FIN_OCRFIX_DATA/v2/base/<doc_id>.lines.jsonl (cùng lược đồ với file của extract, đọc
được bằng `datagen_v2 generate --extract_dir`; chỉ dòng có gate null được sinh cặp) và
data/v2/train_base_summary.json (ngưỡng, số dòng theo doanh nghiệp, ngôn ngữ, phần, lý do loại,
sha256 của từng file dòng gốc).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from datagen_v2 import line_language
from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
SEED = 42
CAP = 2500
NOTES_WEIGHT = 2.0
TEXT_LAYER_QUANTILE = 0.99
SECTIONS = ("notes", "statements", "narrative")
SOURCES = (DATA_V2 / "sources_train.csv", DATA_V2 / "sources_valtrain.csv")
FLOOR_LINES = 25000


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        return {nfc(key): nfc(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [nfc(item) for item in value]
    return value


def write_jsonl(path: Path, rows: Iterable[dict]) -> tuple[int, str]:
    """Ghi JSONL NFC, LF qua file tạm; trả về (số dòng, sha256 của file)."""
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    digest = hashlib.sha256()
    count = 0
    with temporary.open("wb") as stream:
        for row in rows:
            data = (json.dumps(nfc(row), ensure_ascii=False) + "\n").encode("utf-8")
            stream.write(data)
            digest.update(data)
            count += 1
    temporary.replace(path)
    return count, digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nfc(payload), ensure_ascii=False, indent=2) + "\n"
    path.write_bytes(text.encode("utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nearest_rank(values: Iterable[float], q: float) -> float:
    """Phân vị theo hạng gần nhất: phần tử thứ ceil(q·n) của dãy đã sắp xếp."""
    data = sorted(values)
    if not data:
        raise ValueError("không có giá trị để tính phân vị")
    return data[max(0, math.ceil(q * len(data)) - 1)]


def fs_range(source: dict[str, str]) -> tuple[int, int] | None:
    start, end = source.get("fs_page_start", ""), source.get("fs_page_end", "")
    return (int(start), int(end)) if start and end else None


def page_units(pages: Iterable[dict]) -> list[tuple[int, str, float, bool]]:
    """(trang, nửa, CER ảnh sạch gộp, có ảnh nền) cho mọi trang hoặc nửa trang đã đo."""
    units = []
    for page in pages:
        for half, value in sorted((page.get("clean_cer") or {}).items()):
            units.append((page["page"], half, float(value), bool(page.get("bg_image"))))
    return units


def calibrate_text_layer(pages_by_doc: dict[str, list[dict]],
                         q: float = TEXT_LAYER_QUANTILE) -> dict[str, Any]:
    """Ngưỡng cổng lệch lớp văn bản từ các trang không có ảnh nền của tài liệu val."""
    values = [cer for pages in pages_by_doc.values()
              for _, _, cer, background in page_units(pages) if not background]
    ordered = sorted(values)
    return {
        "threshold": nearest_rank(ordered, q),
        "quantile": q,
        "rule": "nearest-rank quantile of pooled clean-image CER per page or spread half, "
                "pages without a background image, whole PDFs of the val companies",
        "units": len(ordered),
        "documents": sorted(pages_by_doc),
        "distribution": {f"p{round(p * 100):02d}": nearest_rank(ordered, p)
                         for p in (0.5, 0.9, 0.95, 0.99)} | {"max": ordered[-1]},
        "units_above": sum(value > nearest_rank(ordered, q) for value in ordered),
    }


def page_sections(pages: list[dict], fs: tuple[int, int] | None) -> dict[int, tuple[str, str]]:
    """Nhãn phần cuối cùng của từng trang: (nhãn, nguồn nhãn)."""
    result: dict[int, tuple[str, str]] = {}
    previous: str | None = None
    for page in sorted(pages, key=lambda p: p["page"]):
        number = page["page"]
        if fs is None:
            result[number] = ("narrative", "no_fs_range")
            continue
        if not fs[0] <= number <= fs[1]:
            result[number] = ("narrative", "outside_fs_range")
            continue
        if "section" not in page:
            continue
        if page.get("section_marker") == "marker":
            section, origin = page["section"], "marker"
        elif previous == "notes":
            section, origin = "notes", "inherited"
        else:
            section, origin = "statements", "fs_range_default"
        result[number] = (section, origin)
        previous = section
    return result


def cap_key(seed: int, base_id: str, weight: float) -> float:
    """Khóa lấy mẫu có trọng số không hoàn lại (Efraimidis–Spirakis): u^(1/w), u trong (0, 1)."""
    value = int(hashlib.sha256(f"{seed}:{base_id}".encode()).hexdigest()[:16], 16)
    u = (value + 0.5) / 2 ** 64
    return u ** (1.0 / weight)


def select_capped(lines: list[dict], cap: int, seed: int,
                  notes_weight: float = NOTES_WEIGHT) -> set[str]:
    """base_id của các dòng được chọn; mọi dòng được chọn nếu số dòng không vượt cap."""
    if len(lines) <= cap:
        return {line["base_id"] for line in lines}
    keyed = sorted(lines, key=lambda line: (
        -cap_key(seed, line["base_id"], notes_weight if line["section"] == "notes" else 1.0),
        line["base_id"]))
    return {line["base_id"] for line in keyed[:cap]}


def shared_files(sources: Iterable[dict[str, str]]) -> set[str]:
    """File PDF có nhiều hơn một ngôn ngữ trong danh sách nguồn."""
    languages: dict[str, set[str]] = defaultdict(set)
    for source in sources:
        languages[source["filename"]].add(source["lang"])
    return {name for name, langs in languages.items() if len(langs) > 1}


def prepare_document(source: dict[str, str], lines: list[dict], pages: list[dict],
                     threshold: float, shared: bool) -> tuple[list[dict], Counter, Counter]:
    """Áp các bước 1–4 cho một tài liệu; trả về (dòng, lý do loại dòng, lý do loại trang)."""
    fs = fs_range(source)
    excluded = fs if source["split"] == "val_train" else None
    sections = page_sections(pages, fs)
    over = {(page, None if half == "page" else half)
            for page, half, cer, _ in page_units(pages) if cer > threshold}
    page_reasons: Counter[str] = Counter()
    for page in pages:
        if excluded and excluded[0] <= page["page"] <= excluded[1]:
            page_reasons["val_fs_range_pages"] += 1
        elif page.get("skipped"):
            page_reasons[f"{page['skipped']}_pages"] += 1
        elif page.get("gate"):
            page_reasons[f"{page['gate']}_pages"] += 1
    page_reasons["text_layer_units"] += sum(
        1 for page, _ in over if not (excluded and excluded[0] <= page <= excluded[1]))
    line_reasons: Counter[str] = Counter()
    kept = []
    for line in lines:
        if excluded and excluded[0] <= line["page"] <= excluded[1]:
            line_reasons["val_fs_range"] += 1
            continue
        row = dict(line)
        if row["gate"] == "text_layer":
            row["gate"] = None
        row["section_v2_marker"] = row["section"]
        row["section"], row["section_source"] = sections.get(
            row["page"], (row["section"], "extract"))
        if row["gate"] is None and (row["page"], row.get("half")) in over:
            row["gate"] = "text_layer"
        if row["gate"] is None and shared and line_language(row["target"]) == "unk":
            row["gate"] = "language_shared_file"
        if row["gate"]:
            line_reasons[row["gate"]] += 1
        kept.append(row)
    return kept, line_reasons, page_reasons


def build(sources: list[dict[str, str]], extract_dir: Path, threshold: float | None = None,
          cap: int = CAP, seed: int = SEED,
          notes_weight: float = NOTES_WEIGHT) -> dict[str, Any]:
    """Dựng dòng gốc cho mọi tài liệu. Trả về dòng theo tài liệu và các bảng đếm cho báo cáo."""
    pages_by_doc = {source["doc_id"]: read_jsonl(extract_dir / f"{source['doc_id']}.pages.jsonl")
                    for source in sources}
    calibration = None
    if threshold is None:
        calibration = calibrate_text_layer({doc: pages for doc, pages in pages_by_doc.items()
                                            if doc in {s["doc_id"] for s in sources
                                                       if s["split"] == "val_train"}})
        threshold = calibration["threshold"]
    shared = shared_files(sources)
    documents: dict[str, list[dict]] = {}
    line_reasons: dict[str, Counter] = {}
    page_reasons: dict[str, Counter] = {}
    for source in sorted(sources, key=lambda s: s["doc_id"]):
        doc_id = source["doc_id"]
        lines = read_jsonl(extract_dir / f"{doc_id}.lines.jsonl")
        documents[doc_id], line_reasons[doc_id], page_reasons[doc_id] = prepare_document(
            source, lines, pages_by_doc[doc_id], threshold, source["filename"] in shared)
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for doc_id in sorted(documents):
        for row in sorted(documents[doc_id], key=lambda r: (r["page"], r.get("half") or "",
                                                            r["bbox"][1], r["bbox"][0])):
            if row["gate"] is None:
                groups[(row["split"], row["company"], row["lang"])].append(row)
    for group in groups.values():
        seen: set[str] = set()
        eligible = []
        for row in group:
            if row["target"] in seen:
                row["gate"] = "duplicate_in_company"
                line_reasons[row["doc_id"]]["duplicate_in_company"] += 1
                continue
            seen.add(row["target"])
            eligible.append(row)
        chosen = select_capped(eligible, cap, seed, notes_weight)
        for row in eligible:
            weight = notes_weight if row["section"] == "notes" else 1.0
            row["cap_weight"] = weight
            row["cap_key"] = round(cap_key(seed, row["base_id"], weight), 12)
            if row["base_id"] not in chosen:
                row["gate"] = "cap"
                line_reasons[row["doc_id"]]["cap"] += 1
    return {"documents": documents, "threshold": threshold, "calibration": calibration,
            "line_reasons": line_reasons, "page_reasons": page_reasons, "shared_files": shared}


def counts_by(rows: Iterable[dict], *keys: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for row in rows:
        node = result
        for key in keys[:-1]:
            node = node.setdefault(str(row[key]), {})
        node[str(row[keys[-1]])] = node.get(str(row[keys[-1]]), 0) + 1
    return result


def summarize(result: dict[str, Any], sources: list[dict[str, str]], extract_dir: Path,
              files: dict[str, dict[str, Any]], cap: int, seed: int,
              notes_weight: float) -> dict[str, Any]:
    """Báo cáo gọn cho data/v2/train_base_summary.json."""
    by_doc = {source["doc_id"]: source for source in sources}
    rows = [row for lines in result["documents"].values() for row in lines]
    selected = [row for row in rows if row["gate"] is None]
    eligible = [row for row in rows if row["gate"] in (None, "cap")]
    companies: dict[str, dict[str, Any]] = {}
    for key in sorted({(r["split"], r["company"], r["lang"]) for r in rows}):
        split, company, lang = key
        group_rows = [r for r in rows if (r["split"], r["company"], r["lang"]) == key]
        pool = [r for r in group_rows if r["gate"] in (None, "cap")]
        chosen = [r for r in group_rows if r["gate"] is None]
        companies[f"{split}/{company}/{lang}"] = {
            "documents": sorted({r["doc_id"] for r in group_rows}),
            "extracted": len(group_rows), "eligible": len(pool), "selected": len(chosen),
            "capped": len(pool) > cap,
            "eligible_by_section": dict(Counter(r["section"] for r in pool)),
            "selected_by_section": dict(Counter(r["section"] for r in chosen)),
            "selected_numeric": sum(r["has_number"] for r in chosen),
            "gate_drops": dict(Counter(r["gate"] for r in group_rows
                                       if r["gate"] not in (None, "cap"))),
        }
    documents = {}
    for doc_id, lines in sorted(result["documents"].items()):
        stats = json.loads((extract_dir / f"{doc_id}.stats.json").read_text(encoding="utf-8"))
        documents[doc_id] = {
            "split": by_doc[doc_id]["split"], "lang": by_doc[doc_id]["lang"],
            "page_range": [int(by_doc[doc_id]["page_start"]), int(by_doc[doc_id]["page_end"])],
            "fs_range": list(fs_range(by_doc[doc_id]) or []) or None,
            "extract_stats": stats["stats"], "extract_gates": stats["gates"],
            "page_drops": dict(sorted(result["page_reasons"][doc_id].items())),
            "line_drops": dict(sorted(result["line_reasons"][doc_id].items())),
            "lines_written": len(lines), "selected": sum(r["gate"] is None for r in lines),
            "selected_by_section": dict(Counter(r["section"] for r in lines if r["gate"] is None)),
            "section_source": dict(Counter(r["section_source"] for r in lines)),
        }
    totals: dict[str, Any] = {}
    for split in sorted({r["split"] for r in rows}):
        for lang in ("vi", "en"):
            part = [r for r in selected if r["split"] == split and r["lang"] == lang]
            pool = [r for r in eligible if r["split"] == split and r["lang"] == lang]
            if not pool:
                continue
            targets = Counter(r["target"] for r in part)
            totals[f"{split}/{lang}"] = {
                "selected": len(part), "unique_targets": len(targets),
                "cross_company_exact_duplicates": sum(n - 1 for n in targets.values() if n > 1),
                "eligible_before_cap": len(pool),
                "companies": len({r["company"] for r in part}),
                "companies_capped": sum(1 for key, value in companies.items()
                                        if key.startswith(f"{split}/") and key.endswith(f"/{lang}")
                                        and value["capped"]),
                "by_section": {s: sum(r["section"] == s for r in part) for s in SECTIONS},
                "section_share": {s: round(sum(r["section"] == s for r in part)
                                           / max(1, len(part)), 4) for s in SECTIONS},
                "eligible_section_share": {s: round(sum(r["section"] == s for r in pool)
                                                    / max(1, len(pool)), 4) for s in SECTIONS},
                "numeric_share": round(sum(r["has_number"] for r in part) / max(1, len(part)), 4),
                "by_extraction_path": dict(Counter(r["extraction_path"] for r in part)),
                "gate_drops": dict(sorted(Counter(
                    r["gate"] for r in rows if r["split"] == split and r["lang"] == lang
                    and r["gate"] not in (None, "cap")).items())),
                "val_fs_range_lines_removed": sum(
                    result["line_reasons"][d].get("val_fs_range", 0) for d in result["documents"]
                    if by_doc[d]["split"] == split and by_doc[d]["lang"] == lang),
            }
    first = next(iter(result["documents"]))
    extract_meta = json.loads((extract_dir / f"{first}.stats.json").read_text(encoding="utf-8"))
    train_unique = {lang: totals.get(f"train/{lang}", {}).get("unique_targets", 0)
                    for lang in ("vi", "en")}
    return {
        "plan": "ke_hoach_v2 4.1 (train, val-train, cap), 4.3 (extractor, gates, sections)",
        "inputs": {
            "sources": {str(Path(s).relative_to(ROOT)).replace("\\", "/"): file_sha256(s)
                        for s in SOURCES if Path(s).exists()},
            "extract_dir": "FIN_OCRFIX_DATA/v2/extract",
            "extract_config": extract_meta["config"],
            "extract_text_layer_threshold": extract_meta["max_page_clean_cer"],
            "versions": extract_meta["versions"],
        },
        "text_layer_gate": {"threshold": result["threshold"],
                            "calibration": result["calibration"]},
        "section_rule": {
            "no_fs_range": "narrative (FS absent or image-only in the PDF)",
            "outside_fs_range": "narrative",
            "inside_fs_range": "datagen_v2.page_section marker if present; otherwise notes if "
                               "the previous page in the range is notes, else statements",
        },
        "shared_language_files": sorted(result["shared_files"]),
        "shared_file_rule": "lines whose language is 'unk' are dropped from both languages",
        "val_train_rule": "whole val PDFs minus the val FS page range (sources_valtrain.csv "
                          "fs_page_start..fs_page_end); those lines are not written",
        "cap": {"lines_per_company_language": cap, "notes_weight": notes_weight, "seed": seed,
                "method": "weighted sampling without replacement, key u^(1/w), "
                          "u = (int(sha256('<seed>:<base_id>')[:16], 16) + 0.5) / 2^64; "
                          "unselected eligible lines kept with gate 'cap'",
                "dedup": "exact duplicate targets within (split, company, lang) keep the first "
                         "by (doc_id, page, half, y, x)"},
        "auxiliary_slice": "not built: plan 4.3 excludes short lines and table cells from "
                           "OCR-mode data",
        "floor": {"min_unique_base_lines_per_language_after_decontam": FLOOR_LINES,
                  "train_unique_before_decontam": train_unique,
                  "note": "floor is checked after leakage filtering (plan 4.1, 4.4)"},
        "totals": totals,
        "companies": companies,
        "documents": documents,
        "files": files,
    }


def output_rows(lines: list[dict]) -> list[dict]:
    return sorted(lines, key=lambda r: (r["page"], r.get("half") or "", r["bbox"][1],
                                        r["bbox"][0], r["base_id"]))


def command_build(args: argparse.Namespace) -> int:
    sources = [row for path in args.sources for row in read_csv(path)]
    result = build(sources, args.extract_dir, args.text_layer_threshold, args.cap, args.seed,
                   args.notes_weight)
    files = {}
    for doc_id, lines in sorted(result["documents"].items()):
        path = args.out / f"{doc_id}.lines.jsonl"
        count, digest = write_jsonl(path, output_rows(lines))
        files[f"{doc_id}.lines.jsonl"] = {
            "rows": count, "selected": sum(r["gate"] is None for r in lines), "sha256": digest}
    summary = summarize(result, sources, args.extract_dir, files, args.cap, args.seed,
                        args.notes_weight)
    write_json(args.summary, summary)
    print(json.dumps({"threshold": result["threshold"],
                      "totals": {k: {"selected": v["selected"], "unique": v["unique_targets"]}
                                 for k, v in summary["totals"].items()}},
                     ensure_ascii=False), flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build", help="Dựng dòng gốc train và val-train.")
    build_parser.add_argument("--sources", type=Path, nargs="+", default=list(SOURCES))
    build_parser.add_argument("--extract_dir", type=Path, default=DATA_ROOT / "v2" / "extract")
    build_parser.add_argument("--out", type=Path, default=DATA_ROOT / "v2" / "base")
    build_parser.add_argument("--summary", type=Path,
                              default=DATA_V2 / "train_base_summary.json")
    build_parser.add_argument("--text_layer_threshold", type=float,
                              help="Bỏ qua hiệu chỉnh trên val và dùng ngưỡng này.")
    build_parser.add_argument("--cap", type=int, default=CAP)
    build_parser.add_argument("--notes_weight", type=float, default=NOTES_WEIGHT)
    build_parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"build": command_build}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
