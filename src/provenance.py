"""Dấu vân tay chạy, kiểm tra resume, giao thức v2 và nhật ký truy cập test."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import socket
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# Transformers ưu tiên hub kernel, rồi gói cài sẵn, cuối cùng là PyTorch thuần.
KERNEL_PACKAGES = {
    "fla": "flash-linear-attention",
    "causal_conv1d": "causal-conv1d",
    "kernels": "kernels",
}
CHECKPOINT_SUFFIXES = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".json", ".model", ".txt", ".jinja", ".tiktoken", ".py"}
)
TRAINING_STATE_FILES = frozenset(
    {"optimizer.pt", "scheduler.pt", "scaler.pt", "trainer_state.json", "training_args.bin"}
)
TRAINING_MANIFEST = "training_manifest.json"
PROTOCOL_FILE = "docs/eval_protocol_v2.md"
PROTOCOL_HASH_FILE = "docs/eval_protocol_v2.sha256"
# Bản git archive dùng tệp này để lưu commit, trạng thái remote và SHA-256 từng file.
SOURCE_MANIFEST = "source_manifest.json"
# Hai biến dưới được đọc lúc gọi để kiểm thử thay bằng repo tạm.
PROTOCOL_REPO = ROOT
TEST_ACCESS_LOG = ROOT / "results/v2/test_access.log"
# Gói gốc chỉ chạy trên các loại thiết bị này; ngoài ra transformers dùng đường PyTorch.
PACKAGE_DEVICES = {"fla": ("cuda", "xpu", "mlu", "npu"), "causal_conv1d": ("cuda",)}
RUN_NAME_RE = re.compile(r"[a-z0-9][a-z0-9.+-]*")
_CHUNK = 1 << 20


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stream_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_run_name(name: str | None, option: str = "--run_name") -> str | None:
    """Tên chạy chỉ gồm a-z, 0-9, '.', '+', '-' để tên file {model}_{lang}_{noise} tách được."""
    if name is not None and not RUN_NAME_RE.fullmatch(name):
        raise ValueError(f"{option} không hợp lệ: {name!r} (chỉ dùng a-z, 0-9, '.', '+', '-').")
    return name


def _is_checkpoint_file(relative: Path) -> bool:
    for part in relative.parts[:-1]:
        if part.startswith((".", "checkpoint-")) or part == "runs":
            return False
    name = relative.name
    if name.startswith((".", "rng_state")) or name.endswith("_results.json"):
        return False
    return name not in TRAINING_STATE_FILES and relative.suffix.lower() in CHECKPOINT_SUFFIXES


def checkpoint_files(path: Path) -> dict[str, str]:
    """SHA-256 byte thô của trọng số, config, tokenizer, adapter trong thư mục checkpoint."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"Không phải thư mục checkpoint: {root}")
    hashes = {}
    for file in root.rglob("*"):
        relative = file.relative_to(root)
        if file.is_file() and _is_checkpoint_file(relative):
            hashes[relative.as_posix()] = stream_hash(file)
    if not hashes:
        raise FileNotFoundError(f"Thư mục checkpoint không có file trọng số/config: {root}")
    return dict(sorted(hashes.items()))


def checkpoint_fingerprint(path: Path) -> str:
    listing = "".join(f"{name}\t{digest}\n" for name, digest in checkpoint_files(path).items())
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def is_local_checkpoint(model_id: str | Path | None) -> bool:
    return model_id is not None and Path(model_id).is_dir()


def read_training_manifest(path: str | Path | None) -> dict[str, Any] | None:
    if not is_local_checkpoint(path):
        return None
    manifest = Path(path) / TRAINING_MANIFEST
    return read_meta(manifest) if manifest.is_file() else None


def model_identity(model_id: str, adapter: str | Path | None = None) -> dict[str, Any]:
    """Định danh nội dung cho checkpoint cục bộ và adapter; repo trên Hub dùng revision."""
    identity: dict[str, Any] = {}
    if is_local_checkpoint(model_id):
        identity["checkpoint_sha256"] = checkpoint_fingerprint(Path(model_id))
    if adapter is not None:
        identity["adapter"] = str(adapter)
        identity["adapter_sha256"] = checkpoint_fingerprint(Path(adapter))
    return identity


def installed_version(module: str, distribution: str) -> str | None:
    if importlib.util.find_spec(module) is None:
        return None
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


def kernel_environment() -> dict[str, Any]:
    packages = {
        module: installed_version(module, dist) for module, dist in KERNEL_PACKAGES.items()
    }
    hub_disabled = packages["kernels"] is None
    if not hub_disabled:
        try:
            hub_disabled = portable_kernel_options().get("use_kernels") is False
        except ImportError:
            hub_disabled = True
    local = [module for module in ("fla", "causal_conv1d") if packages[module] is not None]
    return {
        "kernel_backend": "+".join(local) if local else "pytorch",
        "kernel_packages": packages,
        "hub_kernels_disabled": hub_disabled,
    }


def run_provenance(data_path: Path, runner: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = archived_source(ROOT).get("code_commit")
    identity = {
        "data_sha256_lf": file_hash(data_path),
        "runner_sha256_lf": file_hash(runner),
        "shared_code_sha256_lf": {
            name: file_hash(ROOT / "src" / name) for name in ("provenance.py", "metrics.py")
        },
        **kernel_environment(),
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


def importable(module: str) -> bool:
    try:
        importlib.import_module(module)
    except Exception:  # noqa: BLE001
        return False
    return True


def model_kernel_backend(model: Any) -> dict[str, Any]:
    """Backend thật của lớp Gated DeltaNet trong mô hình đã nạp."""
    if not hasattr(model, "modules"):
        return {"model_kernel_backend": None}
    layers = sum(type(module).__name__.endswith("GatedDeltaNet") for module in model.modules())
    if not layers:
        return {"model_kernel_backend": "not_applicable", "linear_attention_layers": 0}
    parameter = next(iter(model.parameters()), None)
    device = parameter.device.type if parameter is not None else "cpu"
    used = [
        package for package, devices in PACKAGE_DEVICES.items()
        if device in devices and importable(package)
    ]
    hub = bool(getattr(model, "use_kernels", False))
    backend = "+".join((["hub"] if hub else []) + used) or "pytorch"
    return {
        "model_kernel_backend": backend,
        "linear_attention_layers": layers,
        "model_device": device,
    }


class ProtocolMismatch(RuntimeError):
    """Giao thức v2 trên đĩa không khớp hash đã đăng ký hoặc chưa được đẩy lên remote."""


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=repo, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ProtocolMismatch(f"Không chạy được git {' '.join(args)} trong {repo}.") from exc


def archived_source(repo: Path) -> dict[str, Any]:
    """source_manifest.json của cây mã không có .git; rỗng nếu là bản clone hoặc không có file."""
    path = Path(repo) / SOURCE_MANIFEST
    if (Path(repo) / ".git").exists() or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def verify_archived_protocol(repo: Path, source: Mapping[str, Any], actual: str) -> dict[str, str]:
    """Bản xuất không có git: giao thức và file hash phải đúng byte đã ghi lúc xuất (thay cho
    kiểm tra thay đổi chưa commit), và commit của giao thức đã có trên remote lúc xuất."""
    files = source.get("files", {})
    for name in (PROTOCOL_FILE, PROTOCOL_HASH_FILE):
        if files.get(name) != stream_hash(Path(repo) / name):
            raise ProtocolMismatch(f"{name} khác bản đã xuất ở commit {source.get('code_commit')}.")
    commit = source.get("protocol_commit")
    if not commit:
        raise ProtocolMismatch("Giao thức chưa được commit.")
    if not source.get("protocol_on_remote"):
        raise ProtocolMismatch(f"Commit giao thức {commit[:12]} chưa có trên remote.")
    return {"protocol_sha256": actual, "protocol_commit": commit,
            "git_head": source.get("code_commit"), "source": "archive"}


def verify_protocol(repo: Path | None = None) -> dict[str, str]:
    """Kiểm tra hash và trạng thái commit của giao thức trước khi truy cập test."""
    repo = Path(repo or PROTOCOL_REPO)
    protocol = repo / PROTOCOL_FILE
    hash_path = repo / PROTOCOL_HASH_FILE
    if not protocol.is_file() or not hash_path.is_file():
        raise ProtocolMismatch(f"Thiếu {PROTOCOL_FILE} hoặc {PROTOCOL_HASH_FILE} trong {repo}.")
    tokens = hash_path.read_text(encoding="utf-8").split()
    expected = tokens[0].lower() if tokens else ""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ProtocolMismatch(f"{PROTOCOL_HASH_FILE} không chứa SHA-256 hợp lệ.")
    actual = file_hash(protocol)
    if actual != expected:
        raise ProtocolMismatch(
            f"Hash giao thức {actual} khác giá trị đã đăng ký {expected}; không chạy test."
        )
    source = archived_source(repo)
    if source:
        return verify_archived_protocol(repo, source, actual)
    if _git(repo, "status", "--porcelain", "--", PROTOCOL_FILE, PROTOCOL_HASH_FILE):
        raise ProtocolMismatch("Giao thức hoặc file hash có thay đổi chưa commit.")
    commit = _git(repo, "log", "-1", "--format=%H", "--", PROTOCOL_FILE)
    if not commit:
        raise ProtocolMismatch("Giao thức chưa được commit.")
    if not _git(repo, "branch", "-r", "--contains", commit):
        raise ProtocolMismatch(f"Commit giao thức {commit[:12]} chưa có trên remote.")
    return {
        "protocol_sha256": actual,
        "protocol_commit": commit,
        "git_head": _git(repo, "rev-parse", "HEAD"),
    }


def log_test_access(event: Mapping[str, Any], path: Path | None = None) -> None:
    """Ghi thêm một dòng JSON vào nhật ký truy cập test, cùng định dạng với evaluate_v2."""
    path = Path(path or TEST_ACCESS_LOG)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        **event,
    }
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
