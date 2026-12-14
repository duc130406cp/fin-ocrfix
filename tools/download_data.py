"""Tải dữ liệu huấn luyện v2 từ Hugging Face Hub về data/v2 và kiểm tra SHA-256 theo dataset_v2.lock.json."""

from __future__ import annotations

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


def main() -> int:
    from huggingface_hub import hf_hub_download

    lock = json.loads((ROOT / "data/v2/dataset_v2.lock.json").read_text(encoding="utf-8"))["files"]
    failed = []
    for name in FILES:
        relative = f"data/v2/{name}.jsonl"
        target = ROOT / relative
        expected = lock.get(relative, {}).get("sha256")
        if not target.is_file() or sha256(target) != expected:
            shutil.copyfile(hf_hub_download(REPO, f"{name}.jsonl", repo_type="dataset"), target)
        ok = sha256(target) == expected
        print(f"{'ok ' if ok else 'SAI'} {relative}")
        if not ok:
            failed.append(relative)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
