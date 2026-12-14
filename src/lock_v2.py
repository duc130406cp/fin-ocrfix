#!/usr/bin/env python3
"""v2 · Khóa dữ liệu ở G1: data/v2/dataset_v2.lock.json (kế hoạch v2 mục 4.7, giao thức mục 2).

Lock ghi sha256 và số byte của mọi tệp data/v2 mà git không bỏ qua (trừ chính lock), sha256 của
tệp data/v2 bị bỏ qua (đặc trưng OCR, đưa lên kho dataset riêng tư), sha256 của các artefact lớn
trên FIN_OCRFIX_DATA (cặp có hộp từ, dòng gốc đã lọc, văn bản RQ3b, dữ liệu ngữ pháp, ảnh cắt
scan), sha256 dạng LF của mã đã sinh dữ liệu, phiên bản, image docker, seed, số bản ghi, δ của C1
và tập RQ3b dẫn xuất.

δ của C1 (giao thức mục 9, kế hoạch mục 6.2): 0,1 × trung bình không trọng số theo tài liệu của
CER OCR (metrics.corpus_cer giữa `source` và `target`) trên các bản ghi light của tập gộp test v1
+ test-B, riêng từng ngôn ngữ. Chỉ đọc `source`, `target`, `noise`, `doc_id`.

Tập RQ3b (kế hoạch mục 5.7): đích VI của test v1 và test-B đã bỏ dấu, mỗi dòng gốc một dòng (bản
ghi light), theo thứ tự tệp; lock ghi số dòng và sha256 của JSONL dẫn xuất chuẩn, không ghi tệp.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import qa_v2

ROOT = qa_v2.ROOT
DATA = qa_v2.DATA
DATA_V2 = qa_v2.DATA_V2
DATA_ROOT = qa_v2.DATA_ROOT
LOCK_NAME = "dataset_v2.lock.json"
LOCK_VERSION = "v2-g1"

# Artefact lớn ngoài git: (tên, thư mục con của FIN_OCRFIX_DATA, mẫu tệp).
LARGE_ARTEFACTS = (
    ("pairs", "v2/pairs", "*.jsonl"),
    ("base_decontam", "v2/base_decontam", "*.lines.jsonl"),
    ("rq3b", "v2/rq3b", "*.jsonl"),
    ("grammar", "v2/grammar", "*.jsonl"),
    ("fingram_paragraphs", "v2/fingram", "*"),
    ("scan_crops", "v2/scan/crops", "*.png"),
    ("build_val", "v2/build_val", "*.json*"),
    ("build_testB", "v2/build_testB", "*.json*"),
)
# Hash của tệp khóa muộn chỉ cố định ở mốc ghi kèm; kiểm thử khóa chỉ so tệp đã khóa ban đầu.
PROVISIONAL = (
    ("fingram_test", "fingram_test: sentences before 2026-12-15 07:00, labels before 15:00"),
    ("fingram_dev", "fingram_dev: before 2026-12-15 07:00"),
    ("spotcheck/fingram_", "fingram spot-check: filled by the team"),
    ("grammar_", "grammar data (G5): before 2026-12-15 07:00"),
    ("scan_eval_", "scan targets: before 2026-12-15 14:00"),
    ("scan_app_vi", "scan app targets: before 2026-12-15 14:00"),
    ("scan_labels_meta", "scan targets: before 2026-12-15 14:00"),
    ("spotcheck/scan_", "scan spot-check: filled by the team"),
    ("qa_trainval", "QA 100 lines: reader 2 and arbitration pending"),
    ("spotcheck/qa_trainval", "QA spot-check: filled by the team"),
    ("reverse_decontam", "reverse decontamination: rerun when FinGram labels and scan targets "
                         "lock"),
)
AMENDMENTS = (
    {"date": "2026-12-14", "id": "ligatures",
     "change": "Latin ligatures U+FB00-FB06 of the PDF text layer folded to plain letters (ff, fi, "
               "fl, ffi, ffl, st, st) in every target of the OCR-mode mix and in control sources "
               "(ocr_mix compose), in the RQ3b corpus text (decontam RQ3b candidates; ids keep the "
               "text-layer string) and in report lines of the grammar data; Tesseract output, "
               "pairs and base_decontam unchanged",
     "regenerated": ["data/v2/{train,valtrain}_ocr_mix_{vi,en}.jsonl",
                     "data/v2/ocr_mix_summary.json", "data/v2/decontam_report.json",
                     "data/v2/rq3b_corpus_meta.json", "FIN_OCRFIX_DATA/v2/rq3b"]},
    {"date": "2026-12-14", "id": "grammar_decontam",
     "change": "grammar data filtered with the plan 4.4 rules of decontam.py (line, containment, "
               "scan proxy; report sentences also on their joined paragraph) on source and target "
               "of every report and public-corpus row, against the 4.4 targets plus FinGram "
               "labels, scan and scan-app targets and context lines; the earlier 8-gram and "
               "ratio-90 rules kept; bmd1905 topped up in seeded pool order",
     "regenerated": ["data/v2/grammar_val.jsonl", "data/v2/grammar_meta.json",
                     "FIN_OCRFIX_DATA/v2/grammar"]},
)
CODE_FILES = ("build_dataset.py", "build_eval_v2.py", "datagen_v2.py", "decontam.py",
              "fingram_build.py", "fingram_pool.py", "gec_eval.py", "grammar_data.py",
              "ocr_mix.py", "qa_v2.py", "scan_set.py", "sources_v2.py", "train_base.py",
              "lock_v2.py", "metrics.py", "metrics_v2.py", "edits.py", "reverse_decontam.py")


def lf_sha256(path: Path) -> str:
    """sha256 sau khi đổi CRLF thành LF (như build_script_sha256 của data/dataset.lock.json)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def doc_cer(records: Iterable[dict], noise: str = "light") -> dict[str, float]:
    """CER OCR (tỷ lệ) theo tài liệu trên các bản ghi của mức nhiễu `noise`."""
    import metrics

    sources: dict[str, list[str]] = defaultdict(list)
    targets: dict[str, list[str]] = defaultdict(list)
    for row in records:
        if row["noise"] == noise:
            sources[row["doc_id"]].append(row["source"])
            targets[row["doc_id"]].append(row["target"])
    return {doc: metrics.corpus_cer(sources[doc], targets[doc]) for doc in sorted(sources)}


def c1_delta(data: Path = DATA) -> dict[str, Any]:
    """δ của C1 theo ngôn ngữ, kèm CER từng tài liệu; δ ghi cả dạng tỷ lệ và điểm %."""
    out: dict[str, Any] = {
        "rule": "0.1 x unweighted mean over documents of OCR CER (metrics.corpus_cer of source "
                "vs target) on light records of test v1 + test-B, per language",
        "inputs": {}, "languages": {}}
    for lang in qa_v2.LANGS:
        files = [data / f"{lang}_test.jsonl", data / "v2" / f"testB_{lang}.jsonl"]
        out["inputs"].update({path.relative_to(data.parent).as_posix(): qa_v2.file_sha256(path)
                              for path in files})
        per_doc: dict[str, float] = {}
        for path in files:
            per_doc.update(doc_cer(qa_v2.iter_jsonl(path)))
        mean = sum(per_doc.values()) / len(per_doc)
        delta = 0.1 * mean
        out["languages"][lang] = {
            "documents": len(per_doc), "mean_doc_cer": round(mean, 8),
            "delta": round(delta, 8), "delta_points": round(100 * delta, 6),
            "doc_cer": {doc: round(value, 8) for doc, value in per_doc.items()},
        }
    return out


def rq3b_eval_rows(data: Path = DATA) -> list[dict[str, str]]:
    """Dòng của tập đánh giá RQ3b dẫn xuất: id dòng gốc, doc_id, nguồn đã bỏ dấu và đích."""
    import metrics

    rows = []
    for path in (data / "vi_test.jsonl", data / "v2" / "testB_vi.jsonl"):
        for record in qa_v2.iter_jsonl(path):
            if record["noise"] != "light":
                continue
            target = unicodedata.normalize("NFC", record["target"])
            rows.append({"id": record["id"].rsplit("_", 1)[0], "doc_id": record["doc_id"],
                         "source": metrics.strip_vi_diacritics(target), "target": target})
    return rows


def rq3b_eval(data: Path = DATA) -> dict[str, Any]:
    """Tập đánh giá RQ3b dẫn xuất: id dòng gốc, doc_id, nguồn đã bỏ dấu và đích."""
    rows = rq3b_eval_rows(data)
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return {"rule": "light record of every VI base line in data/vi_test.jsonl then "
                    "data/v2/testB_vi.jsonl, file order; source = metrics.strip_vi_diacritics"
                    "(target); JSON lines with keys id, doc_id, source, target",
            "lines": len(rows), "documents": len({row["doc_id"] for row in rows}),
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest()}


def artefact_digest(files: dict[str, dict[str, Any]]) -> str:
    """sha256 trên các dòng "tên sha256" đã sắp xếp của một nhóm tệp."""
    lines = "".join(f"{name} {info['sha256']}\n" for name, info in sorted(files.items()))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def large_artefacts(data_root: Path = DATA_ROOT) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, folder, pattern in LARGE_ARTEFACTS:
        base = data_root / folder
        files = {path.name: {"bytes": path.stat().st_size, "sha256": qa_v2.file_sha256(path)}
                 for path in sorted(base.glob(pattern)) if path.is_file()}
        entry: dict[str, Any] = {"dir": f"FIN_OCRFIX_DATA/{folder}", "pattern": pattern,
                                 "files": len(files),
                                 "bytes": sum(info["bytes"] for info in files.values()),
                                 "digest": artefact_digest(files)}
        if name != "scan_crops":
            entry["sha256"] = {key: info["sha256"] for key, info in files.items()}
        out[name] = entry
    return out


def stage_of(name: str) -> str:
    """Trả về mốc khóa của một tệp data/v2 theo giao thức."""
    for prefix, stage in PROVISIONAL:
        if name.startswith(prefix):
            return stage
    return "g1"


def committed_files(v2: Path = DATA_V2) -> dict[str, dict[str, Any]]:
    files = {}
    for path in qa_v2.committable_files(v2):
        if path.name == LOCK_NAME:
            continue
        name = path.relative_to(v2.parent.parent).as_posix()
        files[name] = {"bytes": path.stat().st_size, "sha256": qa_v2.file_sha256(path),
                       "stage": stage_of(path.relative_to(v2).as_posix())}
    return files


def ignored_files(v2: Path = DATA_V2) -> dict[str, dict[str, Any]]:
    committed = {path.resolve() for path in qa_v2.committable_files(v2)}
    out = {}
    for path in sorted(item for item in v2.rglob("*") if item.is_file()):
        if path.resolve() not in committed and path.suffix in (".jsonl", ".json", ".csv"):
            out[path.relative_to(ROOT).as_posix()] = {"bytes": path.stat().st_size,
                                                      "sha256": qa_v2.file_sha256(path)}
    return out


def load(name: str, v2: Path = DATA_V2) -> dict[str, Any]:
    return json.loads((v2 / name).read_text(encoding="utf-8"))


def count_rows(path: Path) -> int:
    with open(path, encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def record_counts(v2: Path = DATA_V2) -> dict[str, Any]:
    """Số bản ghi của từng tệp dữ liệu chính trong data/v2."""
    names = ("val_vi", "val_en", "testB_vi", "testB_en", "train_ocr_mix_vi", "train_ocr_mix_en",
             "valtrain_ocr_mix_vi", "valtrain_ocr_mix_en", "scan_crops", "scan_eval_vi",
             "scan_eval_en", "scan_app_vi", "fingram_pool_test_vi", "fingram_pool_test_en",
             "fingram_pool_dev_vi", "fingram_pool_dev_en", "fingram_test_vi", "fingram_test_en",
             "fingram_dev_vi", "fingram_dev_en", "grammar_val")
    return {name: count_rows(v2 / f"{name}.jsonl") for name in names
            if (v2 / f"{name}.jsonl").exists()}


def environment(v2: Path = DATA_V2) -> dict[str, Any]:
    gate0 = load("gate0_report.json", v2)
    return {"docker_image": gate0["environment"]["docker_image"],
            "docker_image_id": gate0["environment"]["docker_image_id"],
            "os": gate0["environment"]["os"], "omp_thread_limit": "1",
            "dockerfile_sha256_lf": lf_sha256(ROOT / "docker" / "datagen.Dockerfile"),
            "versions": gate0["versions"]}


def seeds(v2: Path = DATA_V2) -> dict[str, Any]:
    import datagen_v2

    out: dict[str, Any] = {
        "testB_draw": load("testB_draw.json", v2)["seed"],
        "build_dataset_val_testB": load("val_build_meta.json", v2)["seed"],
        "datagen_v2": datagen_v2.SEED,
        "decontam_cap": load("decontam_report.json", v2)["inputs"]["seed"],
        "ocr_mix": load("ocr_mix_summary.json", v2)["seed"],
        "fingram_pool": load("fingram_pool_meta.json", v2)["seeds"],
        "scan_set": load("scan_meta.json", v2)["seed"],
        "scan_labels": load("scan_labels_meta.json", v2)["seed"],
        "grammar_data": load("grammar_meta.json", v2)["seed"],
        "qa_v2": qa_v2.SEED,
    }
    for split in ("test", "dev"):
        path = v2 / f"fingram_{split}_meta.json"
        if path.exists():
            out[f"fingram_{split}"] = load(path.name, v2)["seed"]
    return out


def build_lock(qa_verify: dict[str, Any] | None = None, v2: Path = DATA_V2,
               data_root: Path = DATA_ROOT) -> dict[str, Any]:
    base = load("decontam_report.json", v2)
    mix = load("ocr_mix_summary.json", v2)
    pairs = load("pairs_manifest.json", v2)
    v1_lock = json.loads((DATA / "dataset.lock.json").read_text(encoding="utf-8"))
    lock: dict[str, Any] = {
        "version": LOCK_VERSION,
        "plan": "ke_hoach_v2 4.1-4.7, 5.6, 5.7; eval_protocol_v2 section 2 and 9",
        "amendments": list(AMENDMENTS),
        "v1_lock": {"path": "data/dataset.lock.json",
                    "sha256": qa_v2.file_sha256(DATA / "dataset.lock.json"),
                    "build_script_sha256": v1_lock["build_script_sha256"]},
        "environment": environment(v2), "seeds": seeds(v2),
        "code_sha256_lf": {f"src/{name}": lf_sha256(ROOT / "src" / name) for name in CODE_FILES
                           if (ROOT / "src" / name).exists()},
        "counts": {
            "records": record_counts(v2),
            "train_unique_base_lines": {lang: base["selection"][f"train/{lang}"]["unique_after"]
                                        for lang in qa_v2.LANGS},
            "train_base_lines": {lang: base["selection"][f"train/{lang}"]["selected_after"]
                                 for lang in qa_v2.LANGS},
            "val_train_base_lines": {lang: base["selection"][f"val_train/{lang}"]["selected_after"]
                                     for lang in qa_v2.LANGS},
            "pairs": pairs["totals"],
            "ocr_mix": {cell: info["examples"] for cell, info in mix["cells"].items()},
        },
        "c1_delta": c1_delta(),
        "rq3b_eval": rq3b_eval(),
        "files": committed_files(v2),
        "ignored_files": ignored_files(v2),
        "large_artefacts": large_artefacts(data_root),
    }
    if qa_verify is not None:
        lock["verification"] = qa_verify
    return lock


def command_build(args: argparse.Namespace) -> int:
    verify = None
    if args.verify and args.verify.exists():
        report = json.loads(args.verify.read_text(encoding="utf-8"))
        verify = {"path": args.verify.relative_to(ROOT).as_posix(),
                  "passed": report.get("passed"),
                  "checks": {key: value.get("passed") for key, value in report.items()
                             if isinstance(value, dict) and "passed" in value}}
    lock = build_lock(verify)
    qa_v2.write_json(args.out, lock)
    print(json.dumps({"files": len(lock["files"]), "c1_delta": {
        lang: info["delta_points"] for lang, info in lock["c1_delta"]["languages"].items()},
        "rq3b_eval": lock["rq3b_eval"]["lines"]}, ensure_ascii=False), flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Ghi data/v2/dataset_v2.lock.json.")
    build.add_argument("--verify", type=Path, default=DATA_V2 / "qa_verify.json")
    build.add_argument("--out", type=Path, default=DATA_V2 / LOCK_NAME)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return command_build(args)


if __name__ == "__main__":
    sys.exit(main())
