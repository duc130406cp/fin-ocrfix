"""v2 · Chấm lại các lệnh test chính thức từ dự đoán đã lưu và so với chỉ số trong results/v2/metrics/selected.

Cần tải dự đoán trước: python tools/download_data.py --predictions

    python -X utf8 src/recompute_v2.py --match s2s-b-
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v2paths import RESULTS_V2, current_prediction  # noqa: E402

OUTPUT_FLAGS = {"--metrics_dir", "--summary", "--access_log"}


def same_value(stored: Any, fresh: Any) -> bool:
    if isinstance(stored, dict) and isinstance(fresh, dict):
        return stored.keys() == fresh.keys() and all(same_value(v, fresh[k]) for k, v in stored.items())
    if isinstance(stored, list) and isinstance(fresh, (list, tuple)):
        return len(stored) == len(fresh) and all(map(same_value, stored, fresh))
    if stored is None or (isinstance(stored, float) and math.isnan(stored)):
        return fresh is None or (isinstance(fresh, float) and math.isnan(fresh))
    if isinstance(stored, (int, float)) and isinstance(fresh, (int, float)):
        return math.isclose(stored, fresh, rel_tol=1e-9, abs_tol=1e-12)
    return stored == fresh


def portable(arg: str) -> str:
    """Đổi đường dẫn tuyệt đối đã ghi lúc chạy sang đường dẫn trong repo hiện tại."""
    text = arg.replace("\\", "/")
    for anchor in ("/results/", "/data/", "/src/"):
        if anchor in text and (text[1:3] == ":/" or text.startswith("/")):
            return str(ROOT / text[text.index(anchor) + 1:])
    return arg


def rewrite(command: list[str], out: Path) -> list[str]:
    args, skip = [], False
    for index, arg in enumerate(command):
        if skip:
            skip = False
            continue
        if arg == "--out" and index + 1 < len(command):
            filename = Path(command[index + 1].replace("\\", "/")).name
            args += [arg, str(out / "metrics" / filename)]
            skip = True
            continue
        if arg in OUTPUT_FLAGS:
            name = {"--metrics_dir": "metrics", "--summary": "summary.csv", "--access_log": "access.log"}[arg]
            args += [arg, str(out / name)]
            skip = index + 1 < len(command)
            continue
        value = portable(arg)
        args.append(str(current_prediction(Path(value))) if value.endswith(".jsonl") else value)
    if "--access_log" not in command:
        args += ["--access_log", str(out / "access.log")]
    return args


def compare(saved: dict, fresh: dict, name: str) -> list[str]:
    errors = []
    pairs = [("metrics", saved.get("metrics", {}), fresh.get("metrics", {}))]
    for key in ("overall", "by_origin"):
        if key in saved:
            pairs.append((key, saved[key], fresh.get(key, {})))
    for variant, block in saved.get("variants", {}).items():
        pairs.append((variant, block.get("metrics", {}), fresh.get("variants", {}).get(variant, {}).get("metrics", {})))
    for label, old, new in pairs:
        for key, value in old.items():
            if key not in new or not same_value(value, new[key]):
                errors.append(f"{name} [{label}] {key}: đã lưu {value!r}, tính lại {new.get(key)!r}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--selections", type=Path, default=RESULTS_V2 / "selections_v2.json")
    parser.add_argument("--metrics_dir", type=Path, default=RESULTS_V2 / "metrics/selected")
    parser.add_argument("--match", nargs="*", default=[], help="chỉ chạy lệnh có dự đoán chứa một trong các chuỗi này")
    args = parser.parse_args(argv)

    commands = json.loads(args.selections.read_text(encoding="utf-8"))["official_test_commands"]
    if args.match:
        commands = [c for c in commands if any(m in arg for arg in c for m in args.match)]
    if not commands:
        print("Không có lệnh nào khớp.", file=sys.stderr)
        return 1
    errors: list[str] = []
    checked = 0
    with tempfile.TemporaryDirectory() as directory:
        for index, command in enumerate(commands):
            out = Path(directory) / str(index)
            run = rewrite(command, out)
            missing = [arg for arg in run if arg.endswith(".jsonl") and "evaluation" in arg and not Path(arg).is_file()]
            if missing:
                print(f"Thiếu {len(missing)} file dự đoán; chạy python tools/download_data.py --predictions",
                      file=sys.stderr)
                return 1
            result = subprocess.run([sys.executable, *run], cwd=ROOT, capture_output=True, text=True,
                                    encoding="utf-8")
            if result.returncode:
                errors.append(f"lệnh {index} lỗi: {result.stderr.strip()[-400:]}")
                continue
            outputs = sorted((out / "metrics").glob("*.json"))
            if not outputs:
                errors.append(f"lệnh {index} không tạo tệp chỉ số")
            for fresh_path in outputs:
                saved_path = args.metrics_dir / fresh_path.name
                if not saved_path.is_file():
                    errors.append(f"{fresh_path.name}: không có trong {args.metrics_dir}")
                    continue
                saved = json.loads(saved_path.read_text(encoding="utf-8"))
                fresh = json.loads(fresh_path.read_text(encoding="utf-8"))
                errors += compare(saved, fresh, fresh_path.name)
                checked += 1
    for line in errors:
        print(line, file=sys.stderr)
    if errors:
        return 1
    print(f"Khớp {checked} file chỉ số từ {len(commands)} lệnh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
