"""Tải dữ liệu từ kho dataset Hugging Face và kiểm tra SHA-256.

Mặc định: tập đánh giá và dữ liệu phụ trợ trong data/ (hash ở data/files.sha256).
--train: dữ liệu huấn luyện (hash ở data/v2/dataset_v2.lock.json).
--predictions: dự đoán của lượt đánh giá chính thức (hash ở results/v2/evaluation.sha256).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "duc130406cp/fin-ocrfix-data"
FILES = ("train_ocr_mix_vi", "train_ocr_mix_en", "valtrain_ocr_mix_vi", "valtrain_ocr_mix_en",
         "decontam_removed", "overlap_scores")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(path: Path, remote_prefix: str, local_root: Path) -> list[tuple[str, Path, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        rows.append((remote_prefix + name, local_root / name, digest))
    return rows


def data_files() -> list[tuple[str, Path, str]]:
    return manifest(ROOT / "data/files.sha256", "", ROOT)


def training_files() -> list[tuple[str, Path, str]]:
    lock = json.loads((ROOT / "data/v2/dataset_v2.lock.json").read_text(encoding="utf-8"))["files"]
    return [(f"data/v2/{name}.jsonl", ROOT / f"data/v2/{name}.jsonl", lock[f"data/v2/{name}.jsonl"]["sha256"])
            for name in FILES]


def prediction_files() -> list[tuple[str, Path, str]]:
    return manifest(ROOT / "results/v2/evaluation.sha256", "evaluation/", ROOT / "results/v2/evaluation")


def fetch(remote: str, target: Path, expected: str) -> bool:
    from huggingface_hub import hf_hub_download

    if not target.is_file() or sha256(target) != expected:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(hf_hub_download(REPO, remote, repo_type="dataset"), target)
    return sha256(target) == expected


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", action="store_true", help="tải thêm dữ liệu huấn luyện")
    parser.add_argument("--predictions", action="store_true", help="tải thêm dự đoán đã lưu")
    args = parser.parse_args()
    files = data_files()
    if args.train:
        files += training_files()
    if args.predictions:
        files += prediction_files()
    failed = []
    for remote, target, expected in files:
        if not fetch(remote, target, expected):
            failed.append(remote)
            print(f"SAI {target.relative_to(ROOT).as_posix()}")
    print(f"{len(files) - len(failed)}/{len(files)} tệp khớp SHA-256")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
