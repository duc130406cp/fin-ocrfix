"""Đọc, ghi metadata và đóng gói kết quả niêm phong."""

from __future__ import annotations

import gzip
import json
import os
import tarfile
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import provenance

SUMS_FILE = "SHA256SUMS"
TAR_MTIME = 0
HARD_STOP_HOURS = 10.5


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                   newline="\n")
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else default


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Đường dẫn không an toàn trong gói: {name}")
    return path


def deterministic_tar(files: Mapping[str, Path], target: Path) -> str:
    """tar.gz không phụ thuộc thời điểm hay máy (mtime 0, uid 0, thứ tự tên); trả về SHA-256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=TAR_MTIME) as stream, \
            tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size = files[name].stat().st_size
            info.mtime = TAR_MTIME
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with files[name].open("rb") as data:
                tar.addfile(info, data)
    return provenance.stream_hash(target)


def read_sums(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    return {name: digest for digest, name in
            (line.split("  ", 1) for line in path.read_text(encoding="utf-8").splitlines())}
