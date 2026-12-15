#!/usr/bin/env python3
"""v2 · Tập val và test-B bằng pipeline v1 nguyên trạng (kế hoạch v2 mục 4.1, giao thức mục 2).

Công thức của test v1: seed 42, --stratified (cân bằng tài liệu), 100 dòng gốc VI mỗi tài liệu
(20% có số) và 50 dòng gốc EN mỗi tài liệu, hai mức nhiễu light và heavy. Val và test-B không có
phần dev nên --dev_lines 0; với 0 dòng dev, sample_and_split lấy đủ hạn ngạch từng tài liệu từ toàn
bộ ứng viên của tài liệu đó.

Lệnh con:
- build: gọi build_dataset.main với đúng tham số trên cho data/v2/sources_{set}.csv, ghi vào
  FIN_OCRFIX_DATA/v2/build_{set} (build_dataset từ chối ghi đè) cùng build_provenance.json. Chạy
  trong container datagen (Gate 0 đã qua với cùng phiên bản OCR).
- collect: kiểm hash đầu ra với dataset.meta.json, tham số dựng, sha256 PDF và hạn ngạch từng tài
  liệu; chép nguyên byte {lang}_test.jsonl thành data/v2/{set}_{lang}.jsonl, line_manifest.jsonl
  thành data/v2/{set}_line_manifest.jsonl, dataset.meta.json thành data/v2/{set}_build_meta.json;
  ghi data/v2/{set}_stats.json (số bản ghi và CER của source theo ô, theo tài liệu). Chạy trên máy
  có jiwer; không cần Tesseract.

Ảnh dòng nằm trong FIN_OCRFIX_DATA/v2/build_{set}/lines/r1, hash PNG ghi trong line manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import build_dataset as bd
from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
EVAL_SETS = ("val", "testB")
SEED = 42
LINES_PER_DOC = {"vi": 100, "en": 50}
VI_NUMERIC_PER_DOC = 20
NOISES = tuple(bd.NOISE_SETTINGS)
BUILD_OUTPUTS = ("vi_dev.jsonl", "vi_test.jsonl", "en_dev.jsonl", "en_test.jsonl",
                 "line_manifest.jsonl")
PROVENANCE = "build_provenance.json"


def sources_path(eval_set: str, data_dir: Path = DATA_V2) -> Path:
    if eval_set not in EVAL_SETS:
        raise ValueError(f"Tập không hỗ trợ: {eval_set}")
    return data_dir / f"sources_{eval_set}.csv"


def read_sources(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def docs_per_lang(rows: Sequence[dict[str, str]]) -> dict[str, int]:
    counts = Counter(row["lang"] for row in rows)
    unknown = set(counts) - set(LINES_PER_DOC)
    if unknown:
        raise ValueError(f"Ngôn ngữ không hỗ trợ: {', '.join(sorted(unknown))}")
    return {lang: counts.get(lang, 0) for lang in LINES_PER_DOC}


def base_line_counts(rows: Sequence[dict[str, str]]) -> dict[str, int]:
    return {lang: n * LINES_PER_DOC[lang] for lang, n in docs_per_lang(rows).items()}


def build_argv(rows: Sequence[dict[str, str]], sources: Path, pdf_dir: Path, out: Path,
               workers: int) -> list[str]:
    """Tham số build_dataset của công thức test v1 cho một danh sách nguồn không có dev."""
    counts = base_line_counts(rows)
    return ["--pdf_dir", str(pdf_dir), "--sources", str(sources), "--out", str(out),
            "--seed", str(SEED), "--vi_lines", str(counts["vi"]), "--en_lines", str(counts["en"]),
            "--dev_lines", "0", "--stratified", "--workers", str(workers)]


def script_sha256(path: Path) -> dict[str, str]:
    """Hash thô và hash sau khi đổi CRLF thành LF (dạng của tests/test_frozen_inputs.py)."""
    raw = Path(path).read_bytes()
    return {"raw": hashlib.sha256(raw).hexdigest(),
            "lf": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def command_build(args: argparse.Namespace) -> int:
    import datagen_v2 as dg

    sources = args.sources or sources_path(args.set)
    out = args.out or DATA_ROOT / "v2" / f"build_{args.set}"
    assert_v2_path(out)
    dg.require_gate0(args.gate0_report)
    argv = build_argv(read_sources(sources), sources, args.pdf_dir, out, args.workers)
    started = time.perf_counter()
    bd.main(argv)
    write_json(out / PROVENANCE, {
        "set": args.set, "script": "src/build_dataset.py",
        "build_script_sha256": bd.file_sha256(Path(bd.__file__)),
        "build_script_sha256_lf": script_sha256(Path(bd.__file__))["lf"],
        "argv": argv, "duration_s": round(time.perf_counter() - started, 2),
        "versions": dg.ocr_versions(), "environment": dg.environment(),
    })
    return 0


def check_text(path: Path) -> None:
    """File chép vào repo phải là UTF-8, LF và NFC."""
    raw = path.read_bytes()
    if b"\r" in raw:
        raise ValueError(f"{path}: có CR")
    text = raw.decode("utf-8")
    if unicodedata.normalize("NFC", text) != text:
        raise ValueError(f"{path}: không ở dạng NFC")


def check_build(build_dir: Path, rows: Sequence[dict[str, str]], meta: dict) -> None:
    """Đầu ra khớp hash trong meta và đúng công thức test v1 cho danh sách nguồn."""
    for name in BUILD_OUTPUTS:
        if bd.file_sha256(build_dir / name) != meta["output_sha256"].get(name):
            raise ValueError(f"{build_dir / name}: sha256 khác dataset.meta.json")
    expected = {"seed": SEED, "base_line_counts": base_line_counts(rows),
                "dev_lines_per_language": 0}
    actual = {key: meta.get(key) for key in expected}
    if actual != expected:
        raise ValueError(f"Tham số dựng khác công thức v1: {actual} != {expected}")
    if not str(meta.get("split_policy", "")).startswith("stratified"):
        raise ValueError("Bộ dữ liệu không dựng với --stratified.")
    built = {row["doc_id"]: row.get("sha256") for row in meta["sources"]}
    listed = {row["doc_id"]: row.get("sha256") for row in rows}
    if built != listed:
        raise ValueError("Danh sách nguồn hoặc sha256 PDF khác dataset.meta.json.")
    for lang in LINES_PER_DOC:
        if read_jsonl(build_dir / f"{lang}_dev.jsonl"):
            raise ValueError(f"{lang}_dev.jsonl phải rỗng khi --dev_lines 0.")


def check_quota(records: Sequence[dict], rows: Sequence[dict[str, str]]) -> None:
    """Mỗi tài liệu đúng 100 dòng gốc VI (20 có số) hoặc 50 dòng gốc EN, đủ hai mức nhiễu."""
    noises: dict[str, set[str]] = defaultdict(set)
    docs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for record in records:
        base_id = record["id"].rsplit("_", 1)[0]
        noises[base_id].add(record["noise"])
        docs[record["doc_id"]]["all"].add(base_id)
        if record["has_number"]:
            docs[record["doc_id"]]["numeric"].add(base_id)
    unpaired = sorted(base for base, seen in noises.items() if seen != set(NOISES))
    if unpaired or len(records) != len(noises) * len(NOISES):
        raise ValueError(f"Dòng gốc thiếu mức nhiễu: {unpaired[:5]}")
    for row in rows:
        lines = docs.get(row["doc_id"], {})
        total, numeric = len(lines.get("all", ())), len(lines.get("numeric", ()))
        want = LINES_PER_DOC[row["lang"]]
        if total != want or (row["lang"] == "vi" and numeric != VI_NUMERIC_PER_DOC):
            raise ValueError(f"{row['doc_id']}: {total} dòng gốc, {numeric} có số; cần {want}"
                             + (f" và {VI_NUMERIC_PER_DOC} có số" if row["lang"] == "vi" else ""))
    extra = set(docs) - {row["doc_id"] for row in rows}
    if extra:
        raise ValueError(f"Bản ghi của tài liệu ngoài danh sách nguồn: {sorted(extra)}")


def cell_stats(records: Sequence[dict]) -> dict[str, Any]:
    from metrics import corpus_cer, corpus_wer

    sources = [r["source"] for r in records]
    targets = [r["target"] for r in records]
    return {
        "records": len(records),
        "docs": len({r["doc_id"] for r in records}),
        "has_number": sum(bool(r["has_number"]) for r in records),
        "empty_source": sum(not r["source"] for r in records),
        "unchanged_source": sum(r["source"] == r["target"] for r in records),
        "source_cer": round(corpus_cer(sources, targets), 6),
        "source_wer": round(corpus_wer(sources, targets), 6),
    }


def dataset_stats(records: Sequence[dict]) -> dict[str, Any]:
    """Số bản ghi và CER corpus của source theo ô (lang, noise) và theo (tài liệu, noise)."""
    cells: dict[str, list[dict]] = defaultdict(list)
    docs: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        cells[f"{record['lang']}_{record['noise']}"].append(record)
        docs[f"{record['doc_id']}_{record['noise']}"].append(record)
    return {"cells": {key: cell_stats(value) for key, value in sorted(cells.items())},
            "documents": {key: cell_stats(value) for key, value in sorted(docs.items())}}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command_collect(args: argparse.Namespace) -> int:
    sources = args.sources or sources_path(args.set)
    build_dir = args.build_dir or DATA_ROOT / "v2" / f"build_{args.set}"
    out_dir = args.out_dir
    assert_v2_path(out_dir)
    rows = read_sources(sources)
    meta = json.loads((build_dir / "dataset.meta.json").read_text(encoding="utf-8"))
    check_build(build_dir, rows, meta)
    copies = {f"{lang}_test.jsonl": f"{args.set}_{lang}.jsonl" for lang in LINES_PER_DOC}
    copies["line_manifest.jsonl"] = f"{args.set}_line_manifest.jsonl"
    copies["dataset.meta.json"] = f"{args.set}_build_meta.json"
    for name in copies:
        check_text(build_dir / name)
    records = [record for lang in LINES_PER_DOC
               for record in read_jsonl(build_dir / f"{lang}_test.jsonl")]
    check_quota(records, rows)
    manifest_ids = {entry["id"] for entry in read_jsonl(build_dir / "line_manifest.jsonl")}
    if manifest_ids != {record["id"] for record in records}:
        raise ValueError("line_manifest.jsonl không khớp id bản ghi.")
    existing = [name for name in copies.values() if (out_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Đã có {', '.join(existing)}; dùng --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, target in copies.items():
        shutil.copyfile(build_dir / name, out_dir / target)
    provenance_path = build_dir / PROVENANCE
    provenance = (json.loads(provenance_path.read_text(encoding="utf-8"))
                  if provenance_path.is_file() else None)
    script = script_sha256(Path(bd.__file__))
    if provenance and provenance["build_script_sha256"] not in script.values():
        raise ValueError("build_dataset.py hiện tại khác bản đã dùng để dựng.")
    write_json(out_dir / f"{args.set}_stats.json", {
        "set": args.set, "sources": sources.name, "sources_sha256": sha256_of(sources),
        "recipe": {"seed": SEED, "lines_per_doc": LINES_PER_DOC,
                   "vi_numeric_per_doc": VI_NUMERIC_PER_DOC, "noise": list(NOISES),
                   "dev_lines": 0, "stratified": True},
        "build_dir": build_dir.name, "build": provenance,
        "build_script_sha256_lf": script["lf"],
        "build_versions": meta.get("versions"),
        "files_sha256": {target: sha256_of(out_dir / target) for target in copies.values()},
        "lines_images": "FIN_OCRFIX_DATA/v2/" + build_dir.name + "/lines/r1 "
                        "(PNG sha256 in line manifest ocr_image_sha256)",
        "stats": dataset_stats(records),
        "cer_definition": "metrics.corpus_cer(source, target) on normalize_text, corpus level",
        "collect_environment": {"python": platform.python_version(), "os": platform.platform()},
    })
    print(json.dumps({key: {k: v for k, v in value.items() if k in ("records", "source_cer")}
                      for key, value in dataset_stats(records)["cells"].items()},
                     ensure_ascii=False), flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Dựng tập bằng build_dataset với công thức test v1.")
    build.add_argument("--set", choices=EVAL_SETS, required=True)
    build.add_argument("--sources", type=Path)
    build.add_argument("--pdf_dir", type=Path, default=DATA_ROOT)
    build.add_argument("--out", type=Path)
    build.add_argument("--gate0_report", type=Path, default=DATA_V2 / "gate0_report.json")
    build.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    collect = sub.add_parser("collect", help="Kiểm tra bản dựng và chép tập vào data/v2.")
    collect.add_argument("--set", choices=EVAL_SETS, required=True)
    collect.add_argument("--sources", type=Path)
    collect.add_argument("--build_dir", type=Path)
    collect.add_argument("--out_dir", type=Path, default=DATA_V2)
    collect.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "build": command_build,
    "collect": command_collect,
}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
