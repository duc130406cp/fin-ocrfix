"""Tải dữ liệu từ kho dataset Hugging Face và kiểm tra SHA-256.

Mặc định: tập đánh giá và dữ liệu phụ trợ trong data/ (hash ở data/files.sha256).
--train: dữ liệu huấn luyện (hash ở data/v2/dataset_v2.lock.json).
--predictions: dự đoán của lượt đánh giá chính thức (hash ở results/v2/evaluation.sha256).
--v3: dự đoán, chỉ số chi tiết, bảng thuyết minh và cache phản hồi API của bản nâng cấp
      (hash ở results/v3/artifacts.sha256 và data/v3/fintable_notes.sha256).
--finetune: dữ liệu fine-tune ByT5 trên lỗi OCR thật (hash ở data/v3/finetune.sha256).
--scan: ảnh dòng của tập scan thật vào FIN_OCRFIX_DATA (mặc định data/external; hash ở data/v2/scan_crops.jsonl).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "duc130406cp/fin-ocrfix-data"
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", ROOT / "data/external"))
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


def v3_files() -> list[tuple[str, Path, str]]:
    return (manifest(ROOT / "results/v3/artifacts.sha256", "v3/", ROOT / "results/v3")
            + manifest(ROOT / "data/v3/fintable_notes.sha256", "v3/data/", ROOT / "data/v3"))


def finetune_files() -> list[tuple[str, Path, str]]:
    return manifest(ROOT / "data/v3/finetune.sha256", "v3/finetune/", ROOT / "data/v3/finetune")


def scan_files() -> list[tuple[str, Path, str]]:
    rows = [json.loads(line) for line in (ROOT / "data/v2/scan_crops.jsonl").read_text(encoding="utf-8").splitlines()]
    return [("external/" + row["crop_path"], DATA_ROOT / row["crop_path"], row["crop_png_sha256"]) for row in rows]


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
    parser.add_argument("--scan", action="store_true", help="tải thêm ảnh dòng của tập scan thật")
    parser.add_argument("--v3", action="store_true", help="tải thêm dự đoán và chỉ số chi tiết của bản nâng cấp")
    parser.add_argument("--finetune", action="store_true", help="tải thêm dữ liệu fine-tune ByT5")
    args = parser.parse_args()
    files = data_files()
    if args.train:
        files += training_files()
    if args.predictions:
        files += prediction_files()
    if args.scan:
        files += scan_files()
    if args.v3:
        files += v3_files()
    if args.finetune:
        files += finetune_files()
    failed = []
    for remote, target, expected in files:
        if not fetch(remote, target, expected):
            failed.append(remote)
            print(f"SAI {target.as_posix()}")
    print(f"{len(files) - len(failed)}/{len(files)} tệp khớp SHA-256")
    for remote, target, _ in files:
        if target.suffix == ".tar" and remote not in failed:
            options = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            with tarfile.open(target) as archive:
                archive.extractall(target.parent, **options)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
