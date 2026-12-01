#!/usr/bin/env python3
"""Tải PDF công khai trong sources.csv, tiếp tục .part và xác minh SHA-256.

Chạy: python src/download_sources.py --sources data/sources.csv --pdf_dir data/pdf
Không ghi đè PDF đã tồn tại nhưng sai checksum; dùng thư mục mới để kiểm tra lại.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path
from urllib.parse import urlsplit


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_sources(sources: Path, pdf_dir: Path) -> None:
    with sources.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        destination = (pdf_dir / row["filename"]).resolve()
        if destination.parent != pdf_dir.resolve():
            raise ValueError(f"filename phải là tên file trực tiếp trong pdf_dir: {row['filename']}")
        if urlsplit(row["url"]).scheme != "https":
            raise ValueError("Chỉ tải URL HTTPS trong manifest.")
        expected = row["sha256"]
        if not expected:
            raise ValueError(f"Thiếu SHA-256 của {row['doc_id']}")
        if destination.exists():
            if sha256(destination) != expected:
                raise ValueError(f"PDF cũ sai checksum: {destination}; dùng pdf_dir khác.")
            print(f"[R1] Đã xác minh {destination.name}", flush=True)
            continue
        partial = destination.with_suffix(".pdf.part")
        command = ["curl", "-fL", "--retry", "3", "--connect-timeout", "20", "--max-time", "900"]
        if partial.exists() and partial.stat().st_size:
            command += ["-C", "-"]
        subprocess.run(command + [row["url"], "-o", str(partial)], check=True)
        if sha256(partial) != expected:
            raise ValueError(f"File tải sai checksum: {partial}; chưa đổi tên thành PDF.")
        partial.replace(destination)
        print(f"[R1] Đã tải và xác minh {destination.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data/sources.csv"))
    parser.add_argument("--pdf_dir", type=Path, default=Path("data/pdf"))
    args = parser.parse_args()
    download_sources(args.sources, args.pdf_dir)


if __name__ == "__main__":
    main()
