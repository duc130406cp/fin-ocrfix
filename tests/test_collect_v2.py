"""Gom nguồn, retry và tính toàn vẹn của gói niêm phong."""

import hashlib
import io
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import collect_v2 as cv
import artifacts


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def seal_system(run, base):
    """Tạo gói val/test tổng hợp theo định dạng kết quả đã niêm phong."""
    work = base / "sealed_work" / run
    files = {f"test/{path.relative_to(work).as_posix()}": path
             for path in work.rglob("*") if path.is_file()}
    for sub in ("predictions", "logs"):
        for path in (base / "val" / sub).rglob(f"{run}-val_*"):
            if path.is_file():
                files[f"val/{path.relative_to(base / 'val').as_posix()}"] = path
    target = base / "sealed" / f"{run}.tar.gz"
    digest = artifacts.deterministic_tar(files, target)
    sums_path = target.parent / artifacts.SUMS_FILE
    sums = {**artifacts.read_sums(sums_path), target.name: digest}
    sums_path.write_text("".join(f"{sums[name]}  {name}\n" for name in sorted(sums)),
                         encoding="utf-8", newline="\n")
    shutil.rmtree(work)


def certify_kaggle(base):
    sums = cv.read_sums(base / "sealed/SHA256SUMS")
    summary = artifacts.read_json(base / "summary.json", {}) or {}
    summary.update(notebook=base.name, sealed=[{"file": n, "sha256": h} for n, h in sums.items()])
    summary.setdefault("failed_required", [])
    write_json(base / "summary.json", summary)
    listing = {p.relative_to(base).as_posix(): {"bytes": p.stat().st_size,
               "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
               for p in base.rglob("*") if p.is_file() and p.name not in ("results_manifest.json", "import.json")}
    write_json(base / "results_manifest.json", {"notebook": base.name, "files": listing})
    write_json(base / "import.json", {"notebook": base.name, "sealed": sums})


def certify_colab(directory):
    files = directory / "files"
    listing = [{"path": p.relative_to(files).as_posix(), "size": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "archived": True}
               for p in files.rglob("*") if p.is_file()]
    path = directory / "outputs_manifest.json"
    write_json(path, {"files": listing})
    record = artifacts.read_json(directory / "run.json")
    record["outputs"] = {"verified": True, "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write_json(directory / "run.json", record)


def output(base, run, marker="ok", complete=True):
    predictions = base / "val/predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    for lang in ("vi", "en"):
        for noise in ("light", "heavy"):
            write_json(predictions / f"{run}-val_{lang}_{noise}.jsonl",
                       {"id": "x", "prediction": marker})
    write_json(base / f"train/{run}/training_manifest.json", {"run": run})
    work = base / f"sealed_work/{run}/predictions"
    work.mkdir(parents=True, exist_ok=True)
    for split, lang, noise in sorted(cv.PASS1):
        if split == "val" or not complete and split == "scan":
            continue
        tag = {"test_v1": "test", "test_b": "test-b"}.get(split, split)
        write_json(work / f"{run}-{tag}_{lang}_{noise}.jsonl",
                   {"id": "x", "prediction": marker})
    seal_system(run, base)
    if base.name in ("K4", "K5"):
        certify_kaggle(base)


def attempt(root, stamp, run="lite-s2s-b-s1", status="done", code=0, marker="ok"):
    directory = root / ("l4-" + run) / stamp
    write_json(directory / "run.json", {"status": status, "job_result": {"returncode": code}})
    output(directory / "files/repo/results/v2/l4", run, marker)
    certify_colab(directory)
    return directory


def test_latest_success_copy_and_layout(tmp_path):
    colab = tmp_path / "colab"
    attempt(colab, "20261214T000001Z", marker="old")
    good = attempt(colab, "20261214T000002Z", marker="latest")
    attempt(colab, "20261214T000003Z", status="failed", code=1, marker="bad")
    attempt(colab, "20261214T000004Z", status="done", code=9, marker="bad-exit")
    attempt(colab, "20261214T000005Z", run="lite-smoke-s2s-b")
    before = {p: p.read_bytes() for p in colab.rglob("*") if p.is_file()}
    out, sources = tmp_path / "evaluation", tmp_path / "sources.json"
    report = cv.collect(colab, tmp_path / "kaggle", out, sources)
    assert set(report["runs"]) == {"s2s-b-s1"}
    assert report["runs"]["s2s-b-s1"]["origin"] == str(good)
    assert report["groups"]["K5"]["source"] == "L4"
    assert report["groups"]["K5"]["status"] == "incomplete"
    assert "llm-0.8-s3" in report["groups"]["K5"]["fallback_missing"]
    assert "latest" in (out / "val/s2s-b-s1-val_vi_light.jsonl").read_text()
    assert (out / "test/test_b/s2s-b-s1-test-b_en_heavy.jsonl").is_file()
    assert (out / "test/scan/s2s-b-s1-scan_vi_scan.jsonl").is_file()
    assert before == {p: p.read_bytes() for p in colab.rglob("*") if p.is_file()}
    assert json.loads(sources.read_text(encoding="utf-8"))["runs"] == report["runs"]
    paths = [row["path"] for row in report["runs"]["s2s-b-s1"]["files"]]
    assert len(paths) == len(set(paths))
    with pytest.raises(FileExistsError):
        cv.collect(colab, tmp_path / "kaggle", out, sources)


@pytest.mark.parametrize("fault", ["changed", "unlisted", "missing", "unsafe"])
def test_refuse_seal_before_writing(tmp_path, fault):
    colab = tmp_path / "colab"
    path = attempt(colab, "20261214T000001Z") / "files/repo/results/v2/l4/sealed"
    archive = path / "lite-s2s-b-s1.tar.gz"
    if fault == "changed":
        archive.write_bytes(archive.read_bytes() + b"changed")
    elif fault == "unlisted":
        (path / "other.tar.gz").write_bytes(b"extra")
    elif fault == "missing":
        archive.unlink()
    else:
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo("test/../../escape.jsonl")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        (path / "SHA256SUMS").write_text(
            hashlib.sha256(archive.read_bytes()).hexdigest() + "  " + archive.name + "\n")
    out, sources = tmp_path / "evaluation", tmp_path / "sources.json"
    with pytest.raises(ValueError):
        cv.collect(colab, tmp_path / "kaggle", out, sources)
    assert not out.exists()
    assert not sources.exists()


def test_k5_group_all_seeds_and_sealed_pass_one(tmp_path):
    colab, kaggle = tmp_path / "colab", tmp_path / "kaggle"
    attempt(colab, "20261214T000001Z")
    for family in cv.MAIN:
        for seed in (1, 2, 3):
            output(kaggle / "K5", f"{family}-s{seed}", "kaggle",
                   complete=(family, seed) != ("llm-0.8", 3))
    output(kaggle / "K1a", "s2s-b-s1", "forbidden")
    report = cv.collect(colab, kaggle, tmp_path / "fallback", tmp_path / "sources1.json")
    assert report["groups"]["K5"]["source"] == "L4"
    assert report["groups"]["K5"]["missing"]["llm-0.8-s3"]
    assert set(report["runs"]) == {"s2s-b-s1"}
    output(kaggle / "K5", "llm-0.8-s3", "kaggle")
    report = cv.collect(colab, kaggle, tmp_path / "complete", tmp_path / "sources2.json")
    assert report["groups"]["K5"]["source"] == "K5"
    assert len(report["runs"]) == 6
    assert {r["source"] for r in report["runs"].values()} == {"K5"}
    assert len(report["l4_replicas"]) == 1
    assert "kaggle" in (tmp_path / "complete/val/s2s-b-s1-val_vi_light.jsonl").read_text()


def test_k4_requires_original_pairs_and_keeps_groups_independent(tmp_path):
    colab, kaggle = tmp_path / "colab", tmp_path / "kaggle"
    attempt(colab, "20261214T000001Z", run="lite-a0-s1")
    for family in cv.ARMS:
        for seed in range(1, 4):
            output(kaggle / "K4", f"{family}-s{seed}")
    report = cv.collect(colab, kaggle, tmp_path / "first", tmp_path / "sources1.json")
    assert report["groups"]["K4"]["source"] == "L4"
    for family in ("a1", "a2"):
        for seed in range(4, 7):
            output(kaggle / "K4", f"{family}-s{seed}")
    report = cv.collect(colab, kaggle, tmp_path / "second", tmp_path / "sources2.json")
    assert report["groups"]["K4"]["source"] == "K4"
    assert report["groups"]["K5"]["source"] == "L4"
    assert len(report["runs"]) == 18


def test_no_gold_read_and_cli_error(tmp_path, monkeypatch):
    colab = tmp_path / "colab"
    attempt(colab, "20261214T000001Z")
    original = Path.read_bytes

    def no_gold(path):
        assert "data" not in path.parts
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", no_gold)
    assert cv.main(["collect", "--colab", str(colab), "--kaggle", str(tmp_path / "kaggle"),
                    "--out", str(tmp_path / "out"), "--sources", str(tmp_path / "sources.json")]) == 0
    assert cv.main(["collect", "--colab", str(tmp_path / "empty"),
                    "--kaggle", str(tmp_path / "kaggle"),
                    "--out", str(tmp_path / "out2"), "--sources", str(tmp_path / "sources2.json")]) == 1


@pytest.mark.parametrize("notebook,extras", [
    ("K4", ("a1-mlp-s1", "a1-p10-s1", "a2-p10-s1", "a0-lr1e-3")),
    ("K5", ("byt5-base-ctx-s1", "byt5-base-lr2e-4", "llm-0.8-lr2e-5")),
])
def test_extra_families_and_sweeps(tmp_path, notebook, extras):
    kaggle = tmp_path / "kaggle"
    base = kaggle / notebook
    families = cv.ARMS if notebook == "K4" else cv.MAIN
    for family in families:
        for seed in range(1, (6 if family in ("a1", "a2") else 3) + 1):
            output(base, f"{family}-s{seed}")
    for run in extras:
        output(base, run)
    output(kaggle / "K6", "unused-s1")
    out = tmp_path / "evaluation"
    report = cv.collect(tmp_path / "colab", kaggle, out, tmp_path / "sources.json")
    assert report["groups"][notebook]["source"] == notebook
    for run in extras:
        assert report["runs"][run]["source"] == notebook
        if "-lr" in run:
            assert not list((out / "val").glob(run + "*"))
            assert list((out / "artifacts" / run).rglob("*.jsonl"))
        else:
            assert (out / f"val/{run}-val_vi_light.jsonl").is_file()
    assert "unused-s1" not in report["runs"]
    assert "K6" not in report["groups"]


def test_rq3b_and_l4_lr_sweeps_are_artifacts(tmp_path):
    colab = tmp_path / "colab"
    for run in ("rq3b-s-0.25m-lr1e-4", "mbart-50-lr1e-5"):
        directory = attempt(colab, "20261214T000001Z", run=run)
        base = directory / "files/repo/results/v2/l4"
        write_json(base / f"val/predictions/{run}-val_vi_dia.jsonl", {"prediction": "x"})
        certify_colab(directory)
    out = tmp_path / "evaluation"
    report = cv.collect(colab, tmp_path / "kaggle", out, tmp_path / "sources.json")
    assert not (out / "val").exists()
    assert not (out / "test").exists()
    assert list((out / "artifacts").rglob("*_dia.jsonl"))
    assert "val_gold_overrides" not in report


@pytest.mark.parametrize("fault", ["import", "failed", "val", "train", "unlisted"])
def test_reject_unverified_kaggle_before_copy(tmp_path, fault):
    base = tmp_path / "kaggle/K4"
    output(base, "a0-s1")
    if fault == "import":
        (base / "import.json").unlink()
    elif fault == "failed":
        summary = artifacts.read_json(base / "summary.json")
        summary["failed_required"] = ["train-a0-s2"]
        write_json(base / "summary.json", summary)
        certify_kaggle(base)
    elif fault == "val":
        (base / "val/predictions/a0-s1-val_vi_light.jsonl").write_bytes(b"changed")
    elif fault == "train":
        (base / "train/a0-s1/training_manifest.json").write_bytes(b"changed")
    else:
        write_json(base / "val/unlisted.json", {})
    out = tmp_path / "evaluation"
    with pytest.raises(ValueError):
        cv.collect(tmp_path / "colab", base.parent, out, tmp_path / "sources.json")
    assert not out.exists()


@pytest.mark.parametrize("fault", ["verified", "manifest", "val", "train"])
def test_reject_unverified_colab(tmp_path, fault):
    directory = attempt(tmp_path / "colab", "20261214T000001Z")
    if fault == "verified":
        record = artifacts.read_json(directory / "run.json")
        record["outputs"]["verified"] = False
        write_json(directory / "run.json", record)
    elif fault == "manifest":
        (directory / "outputs_manifest.json").write_bytes(b"{}")
    else:
        base = directory / "files/repo/results/v2/l4"
        path = (base / "val/predictions/lite-s2s-b-s1-val_vi_light.jsonl" if fault == "val"
                else base / "train/lite-s2s-b-s1/training_manifest.json")
        path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        cv.l4_outputs(tmp_path / "colab")


def test_colab_null_result_suffix_and_canonical_retry(tmp_path):
    root = tmp_path / "colab"
    attempt(root, "20261214T000001Z", run="lite-a0-s1", marker="old")
    newest = attempt(root, "20261214T000002Z-custom", run="a0-s1", marker="new")
    write_json(newest.parent / "20261214T000003Z/run.json", {"status": "done", "job_result": None})
    outputs = cv.l4_outputs(root)
    assert len(outputs) == 1 and outputs[0].origin == str(newest)


@pytest.mark.parametrize("state", [None, {"gate": None}, {"gate": {"dsc-extra-pairs": None}}])
def test_null_gate(tmp_path, state):
    write_json(tmp_path / "K4/selections.json", state)
    assert cv.k4_pairs([], tmp_path) == 6


@pytest.mark.parametrize("count", [4, 5, 6, 7, 8])
@pytest.mark.parametrize("time_cut", ["reason", "elapsed"])
def test_time_cut_pairs_only_allowed_counts(tmp_path, count, time_cut):
    base = tmp_path / "K4"
    write_json(base / "selections.json", {"gate": {"dsc-extra-pairs": {"pass": True}}})
    outputs = []
    for family in ("a1", "a2"):
        for seed in range(1, count + 1):
            run = f"{family}-s{seed}"
            files = {f"sealed/{run}.tar.gz/test/predictions/{run}-{next(k for k, v in cv.ROLES.items() if v == split)}_{lang}_{noise}.jsonl": b"x"
                     for split, lang, noise in cv.PASS1}
            outputs.append(cv.Output(run, "K4", "", "", files, {run + ".tar.gz": "hash"}))
    assert cv.k4_pairs(outputs, tmp_path) == 8
    summary = ({"not_done": [{"reason": "không kịp trước điểm dừng"}]} if time_cut == "reason"
               else {"not_done": [{"status": "pending", "reason": None}], "elapsed_hours": 10.5})
    write_json(base / "summary.json", summary)
    assert cv.k4_pairs(outputs, tmp_path) == {4: 8, 5: 5, 6: 6, 7: 6, 8: 8}[count]


def rewrite_archive(base, run, members):
    path = base / f"sealed/{run}.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    sums = cv.read_sums(base / "sealed/SHA256SUMS")
    sums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (base / "sealed/SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()), encoding="utf-8")


@pytest.fixture
def k5_local(tmp_path):
    kaggle, local = tmp_path / "k", tmp_path / "l"
    for family in cv.MAIN:
        for seed in (1, 2, 3):
            output(kaggle / "K5", f"{family}-s{seed}", "kaggle")
    (local / "sealed").mkdir(parents=True)
    members = [(f"test/predictions/s2s-b-s1-l1_{lang}_{noise}.jsonl",
                json.dumps({"prediction": f"local-{lang}-{noise}"}).encode("utf-8"))
               for lang in ("vi", "en") for noise in ("gram", "dia", "rand")]
    rewrite_archive(local, "s2s-b-s1-l1", members)
    return kaggle, local


def test_local_merge(tmp_path, k5_local):
    kaggle, local = k5_local
    out, sources = tmp_path / "evaluation", tmp_path / "sources.json"
    assert cv.main(["collect", "--colab", str(tmp_path / "c"), "--kaggle", str(kaggle),
                    "--local", str(local), "--out", str(out), "--sources", str(sources)]) == 0
    report = json.loads(sources.read_text(encoding="utf-8"))
    assert report["groups"]["K5"]["source"] == "K5"
    assert set(report["runs"]) == {f"{f}-s{s}" for f in cv.MAIN for s in (1, 2, 3)}
    run = report["runs"]["s2s-b-s1"]
    assert run["source"] == "K5"
    assert run["origin"] == str(kaggle / "K5")
    paths = {row["path"]: row["sha256"] for row in run["files"]}
    for lang in ("vi", "en"):
        for noise in ("gram", "dia", "rand"):
            path = f"test/l1/s2s-b-s1-l1_{lang}_{noise}.jsonl"
            data = (out / path).read_bytes()
            assert json.loads(data) == {"prediction": f"local-{lang}-{noise}"}
            assert paths[path] == hashlib.sha256(data).hexdigest()
    assert "kaggle" in (out / "val/s2s-b-s1-val_vi_light.jsonl").read_text()
    assert "kaggle" in (out / "test/test_v1/s2s-b-s1-test_vi_light.jsonl").read_text()
    archives = {"s2s-b-s1.tar.gz": kaggle / "K5/sealed/s2s-b-s1.tar.gz",
                "s2s-b-s1-l1.tar.gz": local / "sealed/s2s-b-s1-l1.tar.gz"}
    expected = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                for name, path in archives.items()}
    assert run["sealed_sha256"] == expected
    packages = out / "artifacts/s2s-b-s1/packages"
    assert cv.read_sums(packages / "SHA256SUMS") == expected
    for name, original in archives.items():
        assert (packages / name).read_bytes() == original.read_bytes()


def test_local_clash(tmp_path, k5_local):
    kaggle, local = k5_local
    # The same archive name/member already belongs to the chosen K5 run.
    rewrite_archive(local, "s2s-b-s1", [
        ("test/predictions/s2s-b-s1-test_vi_light.jsonl", b'{"prediction": "clash"}')])
    out, sources = tmp_path / "evaluation", tmp_path / "sources.json"
    with pytest.raises(ValueError, match=r"L1 .*s2s-b-s1"):
        cv.collect(tmp_path / "c", kaggle, out, sources, local=local)
    assert not out.exists()
    assert not sources.exists()


@pytest.mark.parametrize("explicit_local", [False, True])
def test_local_missing(tmp_path, monkeypatch, k5_local, explicit_local):
    kaggle, _ = k5_local
    colab = tmp_path / "c"
    baseline = tmp_path / "base"
    cv.collect(colab, kaggle, baseline, tmp_path / "base.json")
    expected = json.loads((tmp_path / "base.json").read_text(encoding="utf-8"))
    # Keep the CLI default independent of any real repository-local output.
    monkeypatch.setattr(cv, "RESULTS_V2", tmp_path / "r")
    missing = cv.RESULTS_V2 / "local"
    assert not missing.exists()
    out, sources = tmp_path / "evaluation", tmp_path / "sources.json"
    argv = ["collect", "--colab", str(colab), "--kaggle", str(kaggle),
            "--out", str(out), "--sources", str(sources)]
    if explicit_local:
        argv.extend(["--local", str(missing)])
    assert cv.main(argv) == 0
    actual = json.loads(sources.read_text(encoding="utf-8"))
    assert actual == dict(expected, layout=str(out.resolve()))
    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == {
        p.relative_to(baseline): p.read_bytes() for p in baseline.rglob("*") if p.is_file()}
    assert not (out / "test/l1").exists()


def test_sealed_logs_roles_and_run_boundary(tmp_path, monkeypatch):
    base = tmp_path / "K4"
    output(base, "a1-s1")
    output(base, "a1-s1-extra")
    members = [("test/queue.log", b"queue"), ("test/console/infer.log", b"console")]
    for role in ("l1-l1", "l2", "l3", "l4", "l5", "scan-app"):
        members.append((f"test/predictions/a1-s1-{role}_vi_gram.jsonl", b"{}"))
    rewrite_archive(base, "a1-s1", members)
    certify_kaggle(base)
    outputs = {o.run: o for o in cv.read_output(base, "K4", base, "")}
    assert set(outputs) == {"a1-s1", "a1-s1-extra"}
    files = outputs["a1-s1"].files
    assert "sealed/a1-s1.tar.gz/test/queue.log" in files
    assert "sealed/a1-s1.tar.gz/test/console/infer.log" in files
    assert not any("a1-s1-extra" in name for name in files)
    assert cv.role_of("a1-s1-l1-l1_vi_gram.jsonl") == ("a1-s1", "l1")
    assert cv.file_run("sealed/a1-s1-l1.tar.gz/test/queue.log") == "a1-s1"
    assert {s for s, _, _ in cv.cells(outputs["a1-s1"])} >= {"l1", "l2", "l3", "l4", "l5", "scan_app"}
    for result in outputs.values():
        result.source = "L4"
    monkeypatch.setattr(cv, "l4_outputs", lambda root: list(outputs.values()))
    out = tmp_path / "evaluation"
    cv.collect(tmp_path / "colab", tmp_path / "missing", out, tmp_path / "sources.json")
    assert (out / "artifacts/a1-s1/sealed/a1-s1.tar.gz/test/queue.log").read_bytes() == b"queue"
    assert (out / "artifacts/a1-s1/sealed/a1-s1.tar.gz/test/console/infer.log").read_bytes() == b"console"
    assert (out / "test/l2/a1-s1-l2_vi_gram.jsonl").is_file()
    assert (out / "test/scan_app/a1-s1-scan-app_vi_gram.jsonl").is_file()


def test_sums_blank_lines_malformed_and_normalized_duplicates(tmp_path):
    output(tmp_path, "probe-s1")
    sums_path = tmp_path / "sealed/SHA256SUMS"
    sums_path.write_text(sums_path.read_text() + "\n\n", encoding="utf-8")
    assert cv.sealed_files(tmp_path)[0]
    rewrite_archive(tmp_path, "probe-s1", [("./val/foo.jsonl", b"x"), ("val/foo.jsonl", b"x")])
    with pytest.raises(ValueError, match="trùng"):
        cv.sealed_files(tmp_path)
    sums_path.write_text("bad line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="không hợp lệ"):
        cv.sealed_files(tmp_path)


def test_numeric_retry_suffix_across_alias_jobs(tmp_path):
    root = tmp_path / "colab"
    attempt(root, "20261214T000001Z-2", run="a0-s1")
    newest = attempt(root, "20261214T000001Z-10", run="lite-a0-s1")
    assert cv.l4_outputs(root)[0].origin == str(newest)
