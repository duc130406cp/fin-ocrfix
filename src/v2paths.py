"""Kiểm tra đường ghi kết quả v2 và chặn các đường chứa dữ liệu hoặc kết quả v1."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_V2 = ROOT / "results" / "v2"
DATA_V2 = ROOT / "data" / "v2"

V1_RESULTS = tuple(
    ROOT / "results" / name
    for name in (
        "predictions",
        "metrics",
        "logs",
        "figures",
        "extended",
        "dev",
        "validation",
        "summary.csv",
    )
)
V1_PROMPTS = tuple(
    ROOT / "prompts" / f"{lang}_{variant}.txt"
    for lang in ("vi", "en")
    for variant in ("basic", "strict")
)


class V1PathError(ValueError):
    """Script v2 định ghi vào một đường dẫn của v1."""


def current_prediction(path: Path) -> Path:
    """Ưu tiên bản L1 đã lọc theo các ID hiện hành (giao thức lần 14)."""
    if path.parts[-3:-1] == ("test", "l1"):
        current = path.parents[1] / "l1_current" / path.name
        if current.is_file():
            return current
    return path


def _key(path: Path) -> str:
    return os.path.normcase(str(path))


def _within(path: Path, base: Path) -> bool:
    p, b = _key(path), _key(base)
    return p == b or p.startswith(b.rstrip(os.sep) + os.sep)


def is_v1_path(path: str | Path) -> bool:
    """True nếu path (đã resolve) nằm trong chỗ của v1 hoặc là thư mục chứa chỗ của v1."""
    resolved = Path(path).resolve()
    data = ROOT / "data"
    if _within(resolved, data) and not _within(resolved, DATA_V2):
        return True
    if any(_within(resolved, v1) for v1 in (*V1_RESULTS, *V1_PROMPTS)):
        return True
    return any(_within(v1, resolved) for v1 in (*V1_RESULTS, data))


def assert_v2_path(path: str | Path) -> None:
    """Báo V1PathError nếu path là chỗ của v1."""
    if is_v1_path(path):
        raise V1PathError(
            f"{path}: không ghi vào chỗ của kết quả hoặc dữ liệu v1; dùng results/v2/ hoặc data/v2/"
        )


def resolve_output(path: str | Path) -> Path:
    """Đường dẫn tuyệt đối cho một đầu ra v2; báo V1PathError nếu trỏ vào chỗ của v1."""
    assert_v2_path(path)
    return Path(path).resolve()
