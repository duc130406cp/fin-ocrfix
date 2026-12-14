"""Dựng bộ đo L1 từ câu lỗi FinGram test, không thêm nhiễu OCR.

    python -X utf8 src/l1_build.py build
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from fingram_pool import file_sha256, read_jsonl, write_json, write_jsonl
from v2paths import DATA_V2, assert_v2_path

LANGS = ("vi", "en")
L1_ORIGINS = ("llm", "llm_fill", "natural")


def build_l1(data_dir: Path = DATA_V2, out_dir: Path = DATA_V2) -> dict:
    """Giữ câu lỗi ngữ pháp (bỏ câu chỉ có lỗi chính tả) để đo C6; đích bằng nguồn."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    assert_v2_path(out_dir)
    meta = {"split": "l1", "source_split": "fingram_test", "origins": list(L1_ORIGINS),
            "noise": "gram", "target": "source", "line_split": "splitlines, bỏ dòng trắng",
            "order": "id, line_no", "inputs": {}, "counts": {}, "files": {}}
    outputs = {}
    for lang in LANGS:
        path = data_dir / f"fingram_test_{lang}.jsonl"
        rows, origins, ids = [], Counter(), set()
        for row in sorted(read_jsonl(path), key=lambda r: r["id"]):
            if (row.get("origin") not in L1_ORIGINS or not row.get("types")
                    or set(row["types"]) <= {"spelling"}
                    or row["source"] in row["references"]):
                continue
            if row["lang"] != lang or not row["doc_id"]:
                raise ValueError(f"{path}: sai lang hoặc thiếu doc_id ở {row['id']}")
            lines = [(i, text) for i, text in enumerate(row["source"].splitlines(), 1)
                     if text.strip()]
            if not lines:
                raise ValueError(f"{path}: nguồn rỗng ở {row['id']}")
            origins[row["origin"]] += 1
            for index, text in lines:
                item_id = row["id"] if len(lines) == 1 else f"{row['id']}_l{index}"
                if item_id in ids:
                    raise ValueError(f"{path}: id trùng {item_id}")
                ids.add(item_id)
                rows.append({"id": item_id, "lang": lang, "doc_id": row["doc_id"],
                             "company": row["doc_id"].split("_", 1)[0], "noise": "gram",
                             "source": text, "target": text, "origin": row["origin"],
                             "fingram_id": row["id"], "line_no": index})
        outputs[lang] = rows
        meta["inputs"][path.name] = file_sha256(path)
        meta["counts"][lang] = {
            "sentences": sum(origins.values()), "origins": dict(sorted(origins.items())),
            "total": len(rows), "documents": len({r["doc_id"] for r in rows}),
            "companies": len({r["company"] for r in rows})}
    for lang, rows in outputs.items():
        path = out_dir / f"l1_{lang}.jsonl"
        write_jsonl(path, rows)
        meta["files"][path.name] = file_sha256(path)
    write_json(out_dir / "l1_meta.json", meta)
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Dựng L1 từ FinGram test đã khóa.")
    build.add_argument("--data_dir", type=Path, default=DATA_V2)
    build.add_argument("--out_dir", type=Path, default=DATA_V2)
    args = parser.parse_args(argv)
    meta = build_l1(args.data_dir, args.out_dir)
    for lang, counts in meta["counts"].items():
        print(f"L1 {lang}: {counts['sentences']} câu, {counts['total']} dòng")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
