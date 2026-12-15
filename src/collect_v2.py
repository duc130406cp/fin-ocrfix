"""Gom bản chạy thành công và kiểm tra gói niêm phong, không đọc gold.

    python -X utf8 src/collect_v2.py collect

Đầu ra: evaluation/val, evaluation/fingram_dev, evaluation/test/<split>,
evaluation/artifacts và sources.json trong results/v2. Chỉ chép file.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import artifacts
from v2paths import RESULTS_V2, assert_v2_path


CELL = re.compile(r"^(.+)_(vi|en)_(light|heavy|scan|gram|dia|rand)\.jsonl$")
ROLES = {"val": "val", "fingram-dev": "fingram_dev", "test": "test_v1",
         "test-b": "test_b", "scan": "scan", "l1": "l1",
         "l2": "l2", "l3": "l3", "l4": "l4", "l5": "l5", "scan-app": "scan_app",
         "fingram-test": "fingram_test", "rq3b-test": "rq3b"}
MAIN = ("s2s-b", "llm-0.8")
ARMS = ("a0", "a1", "a1-pm", "a2")


@dataclass
class Output:
    run: str
    source: str
    origin: str
    stamp: str
    files: dict[str, bytes] = field(default_factory=dict)
    seals: dict[str, str] = field(default_factory=dict)


LOCAL = "local"

def safe_name(name: str) -> PurePosixPath:
    path = artifacts.safe_member(name)
    if "\\" in name or ":" in name:
        raise ValueError(f"Đường dẫn không an toàn: {name}")
    return path


def role_of(name: str) -> tuple[str, str] | None:
    match = CELL.fullmatch(name)
    if not match:
        return None
    system = match[1]
    for role in sorted(ROLES, key=len, reverse=True):
        if system.endswith("-" + role):
            run = system[:-(len(role) + 1)]
            if re.fullmatch(r"l[1-5]", role):
                while run.endswith("-" + role):
                    run = run[:-(len(role) + 1)]
            return run, ROLES[role]
    return None


def canonical(run: str) -> str:
    return run.removeprefix("lite-")


def notebook_of(run: str) -> str | None:
    family = re.sub(r"-s\d+$", "", canonical(run))
    if family in (*ARMS, "a1-mlp", "a1-p10", "a2-p10") or family.startswith("a0-lr"):
        return "K4"
    if family in (*MAIN, "byt5-base-ctx") or family.startswith(("byt5-base-lr", "llm-0.8-lr")):
        return "K5"
    return None


def read_sums(path: Path) -> dict[str, str]:
    sums = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ValueError(f"{path}: dòng SHA256SUMS không hợp lệ")
        name = safe_name(match[2]).as_posix()
        if name in sums:
            raise ValueError(f"{path}: SHA256SUMS có tên file trùng")
        sums[name] = match[1]
    return sums


def sealed_files(base: Path) -> tuple[dict[str, bytes], dict[str, str]]:
    """Kiểm tra toàn bộ SHA256SUMS trước khi đọc thành viên gói."""
    directory = base / "sealed"
    if not directory.exists():
        return {}, {}
    sums = read_sums(directory / artifacts.SUMS_FILE)
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
              if p.is_file() and p.name != artifacts.SUMS_FILE}
    if actual != set(sums):
        raise ValueError(f"{directory}: file niêm phong khác SHA256SUMS")
    for name, digest in sums.items():
        safe_name(name)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{directory}: SHA-256 không hợp lệ: {name}")
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{directory}: sai hash {name}")
    files = {}
    for name in sorted(sums):
        path = directory / name
        if not name.endswith(".tar.gz"):
            raise ValueError(f"Gói niêm phong không hỗ trợ: {path}")
        with tarfile.open(path, "r:gz") as archive:
            seen = set()
            for member in archive.getmembers():
                part = safe_name(member.name)
                if not part.parts or part.parts[0] not in ("val", "test"):
                    raise ValueError(f"Thành viên lạ: {member.name}")
                if member.isdir():
                    continue
                if not member.isfile() or part.as_posix() in seen:
                    raise ValueError(f"Thành viên không thường hoặc trùng: {member.name}")
                seen.add(part.as_posix())
                key = f"sealed/{name}/{part.as_posix()}"
                files[key] = archive.extractfile(member).read()
    # Scan có một ô theo ngôn ngữ nên dùng làm ô (scan, lang, scan).
    for key in list(files):
        match = re.fullmatch(r"(sealed/.+/test/predictions)/by_lang/(.+-scan_(vi|en))\.jsonl", key)
        if match:
            cell = f"{match[1]}/{match[2]}_scan.jsonl"
            files.setdefault(cell, files[key])
    return files, sums


def verified_manifest(base: Path, source: str, origin: Path) -> dict[str, bytes]:
    if source == LOCAL:
        return {}
    if source == "L4":
        record = artifacts.read_json(origin / "run.json") or {}
        outputs = record.get("outputs") or {}
        manifest_path = origin / "outputs_manifest.json"
        if outputs.get("verified") is not True:
            raise ValueError(f"{origin}: đầu ra Colab chưa xác minh")
        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != outputs.get("manifest_sha256"):
            raise ValueError(f"{origin}: sai hash outputs_manifest.json")
        manifest = artifacts.read_json(manifest_path)
        prefix = base.relative_to(origin / "files").as_posix() + "/"
        entries = {entry["path"][len(prefix):]: entry for entry in manifest["files"]
                   if entry.get("archived") and entry["path"].startswith(prefix)}
    else:
        imported = artifacts.read_json(base / "import.json") or {}
        summary = artifacts.read_json(base / "summary.json") or {}
        manifest = artifacts.read_json(base / "results_manifest.json") or {}
        if imported.get("notebook") != source or manifest.get("notebook") != source:
            raise ValueError(f"{base}: thiếu bản nhập hoặc manifest đúng notebook")
        if summary.get("notebook") != source or summary.get("failed_required"):
            raise ValueError(f"{base}: summary thiếu hoặc có job bắt buộc thất bại")
        entries = manifest["files"]
    files = {}
    for name, entry in entries.items():
        part = safe_name(name)
        path = base.joinpath(*part.parts)
        if not path.is_file():
            raise ValueError(f"{path}: thiếu file trong manifest")
        data = path.read_bytes()
        size = entry.get("bytes", entry.get("size"))
        if len(data) != size or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"{path}: sai hash manifest")
        if part.parts[0] in ("val", "train"):
            files[part.as_posix()] = data
    actual = {p.relative_to(base).as_posix() for top in ("val", "train")
              for p in (base / top).rglob("*") if p.is_file()}
    if actual != set(files):
        raise ValueError(f"{base}: file val/train khác manifest")
    return files


def file_run(name: str) -> str | None:
    part = PurePosixPath(name)
    if part.parts[0] == "sealed":
        return re.sub(r"(?:-l[1-5])+$", "", part.parts[1].removesuffix(".tar.gz"))
    if part.parts[0] == "train" and len(part.parts) > 2:
        return part.parts[1]
    item = role_of(part.name)
    if item:
        return item[0]
    match = re.fullmatch(r"(.+)-(?:val|fingram-dev|test-b|test|scan|fingram-test|rq3b-test|l[1-5]|scan-app)_(?:vi|en)(?:\.(?:meta\.json|scores\.jsonl|log)|\.jsonl)", part.name)
    return match[1] if match else None


def read_output(base: Path, source: str, origin: Path, stamp: str) -> list[Output]:
    unsealed = verified_manifest(base, source, origin)
    sealed, sums = sealed_files(base)
    if source not in ("L4", LOCAL):
        imported = artifacts.read_json(base / "import.json")
        summary = artifacts.read_json(base / "summary.json")
        if imported.get("sealed") != sums or {r["file"]: r["sha256"] for r in summary.get("sealed", [])} != sums:
            raise ValueError(f"{base}: bản nhập/summary khác SHA256SUMS")
    files = dict(sealed)
    files.update(unsealed)
    runs = {run for name in files if (run := file_run(name))}
    outputs = []
    for run in sorted(runs):
        if "smoke" in run:
            continue
        selected = {}
        for name, data in files.items():
            if file_run(name) == run:
                selected[name] = data
        packages = {n: h for n, h in sums.items() if file_run(f"sealed/{n}/test") == run}
        outputs.append(Output(run, source, str(origin), stamp, selected, packages))
        for name in packages:
            outputs[-1].files[f"packages/{name}"] = (base / "sealed" / name).read_bytes()
        if packages:
            outputs[-1].files["packages/SHA256SUMS"] = (
                "".join(f"{digest}  {name}\n" for name, digest in packages.items())).encode("utf-8")
    return outputs


def stamp_key(stamp: str) -> tuple:
    base, _, suffix = stamp.partition("-")
    return base, int(suffix) if suffix.isdigit() else 0, suffix


def l4_outputs(root: Path) -> list[Output]:
    outputs = []
    for job in sorted(root.iterdir()) if root.is_dir() else []:
        good = []
        for path in sorted(job.glob("*/run.json")):
            record = artifacts.read_json(path) or {}
            if record.get("status") == "done" and (record.get("job_result") or {}).get("returncode") == 0:
                good.append(path)
        if not good:
            continue
        path = max(good, key=lambda p: stamp_key(p.parent.name))
        base = path.parent / "files/repo/results/v2/l4"
        found = read_output(base, "L4", path.parent, path.parent.name)
        for output in found:
            output.files["run.json"] = path.read_bytes()
            if (path.parent / "job.log").is_file():
                output.files["job.log"] = (path.parent / "job.log").read_bytes()
        outputs.extend(found)
    latest = {}
    for output in sorted(outputs, key=lambda o: (stamp_key(o.stamp), o.origin)):
        latest[canonical(output.run)] = output
    return list(latest.values())


def cells(output: Output, sealed_only: bool = False) -> set[tuple[str, str, str]]:
    found = set()
    for name in output.files:
        if sealed_only and not name.startswith("sealed/"):
            continue
        path = PurePosixPath(name)
        item, match = role_of(path.name), CELL.fullmatch(path.name)
        if item and match and "predictions" in path.parts:
            # Lượt test phải nằm trong gói đã kiểm hash.
            if item[1] in ("val", "fingram_dev") or name.startswith("sealed/"):
                found.add((item[1], match[2], match[3]))
    return found


PASS1 = {("val", lang, noise) for lang in ("vi", "en") for noise in ("light", "heavy")}
PASS1 |= {(split, lang, noise) for split in ("test_v1", "test_b")
          for lang in ("vi", "en") for noise in ("light", "heavy")}
PASS1 |= {("scan", lang, "scan") for lang in ("vi", "en")}


def source_choice(outputs: list[Output], notebook: str, required: list[str]) -> dict:
    indexed = {o.run: o for o in outputs if o.source == notebook}
    missing = {}
    for run in required:
        output = indexed.get(run)
        absent = PASS1 - cells(output, sealed_only=True) if output else PASS1
        if not output or not output.seals or absent:
            missing[run] = sorted(absent) or ["Thiếu gói niêm phong"]
    fallback_missing = {}
    if missing:
        fallback = {canonical(o.run): o for o in outputs if o.source == "L4"}
        families = MAIN if notebook == "K5" else ARMS
        for run in (f"{family}-s{seed}" for family in families for seed in (1, 2, 3)):
            output = fallback.get(run)
            absent = PASS1 - cells(output, sealed_only=True) if output else PASS1
            if not output or not output.seals or absent:
                fallback_missing[run] = sorted(absent) or ["Thiếu gói niêm phong"]
    return {"source": "L4" if missing else notebook, "required_runs": required,
            "missing": missing, "fallback_missing": fallback_missing,
            "status": "incomplete" if fallback_missing else "complete",
            "reason": (f"{notebook} chưa đủ bản chạy và lượt niêm phong 1; dùng L4."
                       + (" L4 còn thiếu; xem fallback_missing." if fallback_missing else "")
                       if missing else f"{notebook} đủ bản chạy và lượt niêm phong 1.")}


def k4_pairs(outputs: list[Output], kaggle: Path) -> int:
    state = artifacts.read_json(kaggle / "K4/selections.json", {}) or {}
    gate = state.get("gate") or {}
    wanted = 8 if (gate.get("dsc-extra-pairs") or {}).get("pass") is True else 6
    summary = artifacts.read_json(kaggle / "K4/summary.json", {}) or {}
    elapsed = summary.get("elapsed_hours")
    time_cut = any(any(token in str(row.get("reason") or "").lower()
                       for token in ("điểm dừng", "deadline", "time", "hard_stop"))
                   for row in summary.get("not_done", []))
    time_cut |= (bool(summary.get("not_done")) and isinstance(elapsed, (int, float))
                 and not isinstance(elapsed, bool) and elapsed >= artifacts.HARD_STOP_HOURS)
    if time_cut:
        indexed = {o.run: o for o in outputs if o.source == "K4"}
        completed = 0
        for seed in range(1, wanted + 1):
            if not all((o := indexed.get(f"{family}-s{seed}")) and o.seals and PASS1 <= cells(o, sealed_only=True)
                       for family in ("a1", "a2")):
                break
            completed = seed
        allowed = [n for n in (5, 6, 8) if n <= completed]
        if allowed:
            return max(allowed)
    return wanted


def collect(colab: Path, kaggle: Path, out: Path, sources: Path, local: Path | None = None) -> dict:
    for path in (out, sources):
        assert_v2_path(path)
    if out.exists():
        raise FileExistsError(f"{out} đã có; chọn thư mục đầu ra mới để tránh lẫn nguồn.")
    if any(out.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(out.resolve())
           for p in (colab, kaggle)):
        raise ValueError("Đầu ra phải tách khỏi thư mục nguồn.")
    outputs = l4_outputs(colab)
    for nb in ("K4", "K5"):
        if (kaggle / nb).is_dir():
            outputs.extend(read_output(kaggle / nb, nb, kaggle / nb, ""))
    if local is not None and (local / "sealed").is_dir():
        outputs.extend(read_output(local, LOCAL, local, ""))
    k5 = source_choice(outputs, "K5", [f"{f}-s{s}" for f in MAIN for s in (1, 2, 3)])
    pairs = k4_pairs(outputs, kaggle)
    k4 = source_choice(outputs, "K4", [f"{f}-s{s}" for f in ARMS
                                    for s in range(1, (pairs if f in ("a1", "a2") else 3) + 1)])
    if k4["source"] == "K4":
        k4["d1_pairs"] = pairs
    decisions = {"K5": k5, "K4": k4}
    chosen, replicas = [], []
    by_run = {canonical(o.run): o for o in outputs
              if (nb := notebook_of(canonical(o.run))) and o.source == decisions[nb]["source"]}
    for output in outputs:
        run = canonical(output.run)
        nb = notebook_of(run)
        if output.source == LOCAL and nb and run in by_run:
            # L1 chạy trên máy từ trọng số K5/K4: bổ sung vào đúng bản chạy đã chọn.
            target = by_run[run]
            sums = "packages/SHA256SUMS"
            extra = {k: v for k, v in output.files.items() if k != sums}
            clash = set(target.files) & set(extra)
            if clash:
                raise ValueError(f"L1 cục bộ trùng file của {run}: {sorted(clash)[:3]}")
            target.files.update(extra)
            target.seals.update(output.seals)
            target.files[sums] = "".join(f"{digest}  {name}\n"
                                         for name, digest in sorted(target.seals.items())).encode("utf-8")
            continue
        if (nb is None and output.source in ("L4", LOCAL)) or (nb and output.source == decisions[nb]["source"]):
            chosen.append(output)
        elif output.source == "L4":
            replicas.append({"run": output.run, "origin": output.origin,
                             "reason": "Bản lặp lại L4; nhóm chính lấy từ Kaggle."})
    plan, runs = {}, {}
    for output in chosen:
        run = canonical(output.run)
        if run in runs:
            raise ValueError(f"Trùng bản chạy: {run}")
        nb = notebook_of(run)
        runs[run] = {"source": output.source, "origin": output.origin, "stamp": output.stamp,
                     "reason": decisions[nb]["reason"] if nb else f"Hệ thống chỉ có đầu ra {output.source}.",
                     "sealed_sha256": output.seals, "files": []}
        run_files = {}
        for name, data in output.files.items():
            part = PurePosixPath(name)
            item = role_of(part.name)
            extra_pair = re.fullmatch(r"a[12]-s(\d+)", run)
            artifact = (run.startswith("rq3b-") or re.search(r"-lr[0-9]", run)
                        or output.source == "K4" and extra_pair and int(extra_pair[1]) > pairs
                        or item and (item[1] == "rq3b" or item[1] == "val"
                                     and CELL.fullmatch(part.name)[3] not in ("light", "heavy")))
            if item and "predictions" in part.parts and not artifact:
                split = item[1]
                relative = Path("test") / split if split not in ("val", "fingram_dev") else Path(split)
                relative /= part.name.removeprefix("lite-")
            else:
                relative = Path("artifacts") / run / Path(*part.parts)
            if relative in plan and plan[relative] != data:
                raise ValueError(f"Hai bản khác nhau cho {relative}")
            plan[relative] = data
            run_files[relative.as_posix()] = {"path": relative.as_posix(),
                                            "sha256": hashlib.sha256(data).hexdigest()}
        runs[run]["files"] = list(run_files.values())
    if not runs:
        raise ValueError("Chưa có đầu ra thành công để gom.")
    # Mọi kiểm tra hoàn tất trước lần ghi đầu tiên.
    for relative, data in plan.items():
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    report = {"layout": str(out.resolve()), "groups": decisions, "runs": runs,
              "l4_replicas": replicas,
              "val_glob": "*.jsonl",
              "rule": "eval_protocol_v2_changes.md: lần 8 và bổ sung cùng ngày"}
    artifacts.write_json(sources, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("collect", help="Gom dự đoán đã kiểm hash.")
    command.add_argument("--colab", type=Path, default=RESULTS_V2 / "colab")
    command.add_argument("--kaggle", type=Path, default=RESULTS_V2 / "kaggle")
    command.add_argument("--local", type=Path, default=RESULTS_V2 / "local",
                         help="lượt niêm phong chạy trên máy (L1 của hệ thống K5)")
    command.add_argument("--out", type=Path, default=RESULTS_V2 / "evaluation")
    command.add_argument("--sources", type=Path, default=RESULTS_V2 / "sources.json")
    args = parser.parse_args(argv)
    try:
        report = collect(args.colab, args.kaggle, args.out, args.sources, args.local)
    except (KeyError, OSError, TypeError, ValueError, tarfile.TarError) as exc:
        print(f"Lỗi gom kết quả: {exc}", file=sys.stderr)
        return 1
    for notebook, group in report["groups"].items():
        if group["status"] == "incomplete":
            print(f"{notebook}: L4 còn thiếu {len(group['fallback_missing'])} bản chạy/lượt niêm phong; xem {args.sources}.",
                  file=sys.stderr)
    print(f"Đã gom {len(report['runs'])} bản chạy vào {args.out}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
