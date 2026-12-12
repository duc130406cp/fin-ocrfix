"""Portable fingerprints and resume validation for inference runs."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def run_provenance(data_path: Path, runner: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    identity = {
        "data_sha256_lf": file_hash(data_path),
        "runner_sha256_lf": file_hash(runner),
        "shared_code_sha256_lf": {
            name: file_hash(ROOT / "src" / name) for name in ("provenance.py", "metrics.py")
        },
        "kernel_backend": "pytorch",
        **config,
    }
    return {"run_fingerprint": fingerprint(identity), "run_config": identity, "code_commit": commit}


def validate_resume(
    existing: Mapping[str, Mapping[str, Any]],
    group: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
) -> None:
    if not existing:
        return
    expected = {str(row["id"]): row for row in group}
    if set(existing) - expected.keys():
        raise ValueError("Resume có ID ngoài input hiện tại. Dùng thư mục đầu ra mới.")
    for rid, row in existing.items():
        if row.get("source") != expected[rid]["source"]:
            raise ValueError(f"Resume lệch source của {rid}. Dùng thư mục đầu ra mới.")
    previous_fingerprint = previous.get("run_fingerprint")
    if previous_fingerprint is None:
        raise ValueError(
            "Kết quả cũ chưa có fingerprint; không thể resume an toàn. Dùng thư mục đầu ra mới."
        )
    if previous_fingerprint != current["run_fingerprint"]:
        raise ValueError(
            "Cấu hình/input/prompt đã đổi; từ chối trộn kết quả resume. Dùng thư mục đầu ra mới."
        )


def read_meta(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Metadata phải là JSON object: {path}")
    return data


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    existing = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or any(not isinstance(row.get(key), str) for key in ("id", "source", "prediction"))
                or not row["id"]
            ):
                raise ValueError(f"Invalid resume row: {path}:{line_no}")
            if row["id"] in existing:
                raise ValueError(f"Duplicate resume ID {row['id']}: {path}:{line_no}")
            existing[row["id"]] = row
    return existing


def model_revision(model: Any) -> str | None:
    return getattr(getattr(model, "config", None), "_commit_hash", None)


def portable_kernel_options() -> dict[str, bool]:
    from transformers import PreTrainedModel

    return {"use_kernels": False} if hasattr(PreTrainedModel, "set_use_kernels") else {}
