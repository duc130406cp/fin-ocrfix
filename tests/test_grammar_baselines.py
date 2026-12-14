"""Kiểm thử baseline ngữ pháp bằng mô hình giả, không tải trọng số."""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import grammar_baselines as gb


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data, out, access = tmp_path / "data", tmp_path / "out", tmp_path / "test_access.log"
    calls, loads, reads = [], [], []
    for split in ("fingram_dev", "fingram_test", "l1"):
        for lang in ("vi", "en"):
            source = "Doanh thu tăng" if lang == "vi" else "Revenue grows"
            write_rows(data / f"{split}_{lang}.jsonl", [
                {"id": f"{lang}-a", "lang": lang, "source": source,
                 "target": "NHÃN BỊ CẤM", "references": ["NHÃN BỊ CẤM"],
                 "noise": "không dùng", "has_number": True, "error_types": ["lỗi"],
                 "doc_id": f"AAA_{lang}_2025", "origin": "rule"},
                {"id": f"{lang}-empty", "lang": lang, "source": "", "target": "cấm"},
            ])

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(gb.en, "set_seed", lambda _: None)
    monkeypatch.setattr(gb, "release_model", lambda: None)
    monkeypatch.setattr(gb.provenance, "TEST_ACCESS_LOG", access)
    monkeypatch.setattr(gb.provenance, "kernel_environment", lambda: {})
    monkeypatch.setattr(gb.provenance, "verify_protocol", lambda: {
        "protocol_sha256": "1" * 64, "protocol_commit": "2" * 40})

    class Tokenizer:
        def __call__(self, source, **kwargs):
            assert isinstance(source, str) and "NHÃN" not in source
            return {"input_ids": list(range(len(source.split())))}

    def load(kind, model_id, **kwargs):
        loads.append((kind, model_id, kwargs))
        model = SimpleNamespace(device=kwargs["device"],
                                config=SimpleNamespace(_commit_hash=kwargs["revision"]))
        tokenizer = Tokenizer()
        if kind == "qwen":
            return model, tokenizer, "Qwen3_5ForCausalLM", kwargs["dtype_arg"], False
        if kind == "en":
            return model, tokenizer, "T5ForConditionalGeneration", kwargs["dtype_arg"]
        return model, tokenizer, kwargs["dtype_arg"], kwargs["device"]

    monkeypatch.setattr(gb.en, "load_seq2seq_model_and_tokenizer",
                        lambda model_id, **kw: load("en", model_id, **kw))
    monkeypatch.setattr(gb.vi, "load_model_and_tokenizer",
                        lambda model_id, **kw: load("vi", model_id, **kw))
    monkeypatch.setattr(gb.run_llm, "load_model_and_tokenizer",
                        lambda model_id, **kw: load("qwen", model_id, **kw))

    def generate(kind, sources, kwargs):
        assert all(isinstance(text, str) and "NHÃN" not in text for text in sources)
        assert kwargs["num_beams"] == 1
        assert kwargs["row_budgets"] == [22 if "Doanh thu" in text else 20 for text in sources]
        calls.append((kind, sources, kwargs))
        kwargs["score_rows"].extend({"text": text, "token_ids": [1], "logprobs": [-0.1]}
                                    for text in sources)
        return ["Đã sửa" for _ in sources]

    def generate_en(model, tokenizer, sources, **kwargs):
        assert kwargs["prefix"] == gb.en.DEFAULT_COEDIT_PREFIX
        return generate("en", sources, kwargs)

    def generate_vi(model, tokenizer, sources, **kwargs):
        return generate("vi", sources, kwargs)

    def generate_qwen(model, tokenizer, prompts, **kwargs):
        assert kwargs["is_multimodal"] is False and kwargs["stop_at_newline"] is True
        assert all("{source}" not in text and "Dòng đã sửa:" in text for text in prompts)
        return [(text, text) for text in generate("qwen", prompts, kwargs)]

    monkeypatch.setattr(gb.en, "generate_seq2seq_batch", generate_en)
    monkeypatch.setattr(gb.vi, "generate_batch", generate_vi)
    monkeypatch.setattr(gb.run_llm, "generate_batch", generate_qwen)
    reader = gb.read_sources

    def read(path, lang):
        reads.append(path.name)
        rows = reader(path, lang)
        assert all(set(row) == {"id", "lang", "source"} for row in rows)
        return rows

    monkeypatch.setattr(gb, "read_sources", read)
    argv = ["--data_dir", str(data), "--out_dir", str(out),
            "--coedit_large_revision", "a" * 40, "--bmd1905_revision", "b" * 40]
    return SimpleNamespace(data=data, out=out, access=access, calls=calls,
                           loads=loads, reads=reads, argv=argv)


def test_dev_names_sources_revisions_and_dtypes(fake_run, monkeypatch):
    state = fake_run
    original_open = Path.open

    def dev_only_open(path, *args, **kwargs):
        if path.parent == state.data:
            assert path.name.startswith("fingram_dev_"), "Đã chạm test khi thiếu cờ"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", dev_only_open)
    gb.main(state.argv)
    names = {path.name for path in (state.out / "dev/predictions").glob("*.jsonl")}
    assert names == {"zs-coedit-large-fingram-dev_en_gram.jsonl",
                     "zs-bmd1905-fingram-dev_vi_gram.jsonl",
                     "zs-qwen3.5-2b-grammar-fingram-dev_vi_gram.jsonl",
                     "zs-qwen3.5-2b-grammar-fingram-dev_en_gram.jsonl"}
    from evaluate_v2 import parse_pred_file

    for path in (state.out / "dev/predictions").glob("*.jsonl"):
        assert parse_pred_file(path).noise == "gram"
        rows = read_rows(path)
        assert rows[0]["prediction"] == "Đã sửa"
        assert rows[1]["prediction"] == ""
        assert all(set(row) == {"id", "source", "prediction"} for row in rows)
        assert (path.parent / "by_lang" / path.name.replace("_gram", "")).read_bytes() == path.read_bytes()
    assert [kw["dtype_arg"] for _, _, kw in state.loads] == ["fp32", "fp16", "fp16"]
    assert state.loads[0][2]["revision"] == "a" * 40
    assert state.loads[1][2]["revision"] == "b" * 40
    pinned = json.loads(gb.REVISION_FILE.read_text(encoding="utf-8"))
    assert state.loads[2][2]["revision"] == pinned["Qwen/Qwen3.5-2B"]
    assert state.loads[2][2]["model_class"] == "Qwen3_5ForCausalLM"
    assert all(kw["device"] == "cuda" for _, _, kw in state.loads)
    assert not state.access.exists()
    assert not (state.out / "sealed").exists()


def test_sealed_pass_dev_first_hashes_layout_and_access(fake_run):
    state = fake_run
    written = gb.main([*state.argv, "--official_test"])
    assert all(name.startswith("fingram_dev_") for name in state.reads[:4])
    assert not any(name.startswith("fingram_dev_") for name in state.reads[4:])
    archives = [path for path in written if path.suffix == ".gz"]
    assert len(archives) == 3
    sums = gb.read_sums(state.out / "sealed/SHA256SUMS")
    for archive in archives:
        assert sums[archive.name] == hashlib.sha256(archive.read_bytes()).hexdigest()
        with tarfile.open(archive) as tar:
            names = tar.getnames()
            assert any(name.startswith("dev/predictions/") for name in names)
            cells = [name for name in names if name.startswith("test/predictions/")
                     and "/by_lang/" not in name]
            langs = ("en",) if "coedit" in archive.name else (
                ("vi",) if "bmd1905" in archive.name else ("vi", "en"))
            assert len(cells) == 2 * len(langs)
            run = archive.name.removesuffix(".tar.gz")
            assert set(cells) == {f"test/predictions/{run}-{split}_{lang}_gram.jsonl"
                                  for split in ("fingram-test", "l1") for lang in langs}
            for name in cells:
                assert b"target" not in tar.extractfile(name).read()
            metas = [name for name in names if name.startswith("test/logs/") and name.endswith(".meta.json")]
            for name in metas:
                meta = json.loads(tar.extractfile(name).read())
                assert meta["official_test"] is True
                assert meta["protocol"]["protocol_sha256"] == "1" * 64
                scores = json.loads(tar.extractfile(name.replace(".meta.json", ".scores.jsonl")).read().splitlines()[1])
                assert scores["skipped"] == "empty_source"
    assert not list((state.out / "sealed_work").rglob("*.jsonl"))
    events = read_rows(state.access)
    starts = [event for event in events if event["event"] == "start"]
    assert len(starts) == 6
    assert {event["split"] for event in starts} == {"fingram-test", "l1"}
    assert len([event for event in events if event["event"] == "done"]) == 6
    assert {event["sha256"] for event in events if event["event"] == "sealed"} == set(sums.values())
    for event in starts:
        assert event["protocol_sha256"] == "1" * 64
        assert all(len(digest) == 64 for digest in event["data_files"].values())
    reads_before = list(state.reads)
    with pytest.raises(FileExistsError):
        gb.main([*state.argv, "--official_test"])
    assert state.reads == reads_before


@pytest.mark.parametrize("split", ["fingram-test", "l1"])
def test_no_test_read_or_hash_without_flag(fake_run, monkeypatch, split):
    args = gb.parse_args(fake_run.argv)

    def forbidden(*args, **kwargs):
        pytest.fail("Không được đọc hoặc hash test khi thiếu --official_test")

    monkeypatch.setattr(gb, "read_sources", forbidden)
    monkeypatch.setattr(gb.provenance, "file_hash", forbidden)
    with pytest.raises(PermissionError):
        gb.infer_split(gb.BASELINES["bmd1905"], split, args, "b" * 40,
                       None, None, fake_run.out)


def test_protocol_rejected_before_test_read(fake_run, monkeypatch):
    args = gb.parse_args([*fake_run.argv, "--official_test"])

    def reject():
        raise gb.provenance.ProtocolMismatch("Giao thức chưa khóa")

    monkeypatch.setattr(gb.provenance, "verify_protocol", reject)
    with pytest.raises(gb.provenance.ProtocolMismatch):
        gb.infer_split(gb.BASELINES["bmd1905"], "fingram-test", args, "b" * 40,
                       None, None, fake_run.out)
    assert fake_run.reads == []
    assert not fake_run.access.exists()


def test_labels_do_not_change_prediction_bytes(fake_run):
    gb.main(fake_run.argv)
    before = {p.name: p.read_bytes() for p in (fake_run.out / "dev/predictions").rglob("*.jsonl")}
    for path in fake_run.data.glob("fingram_dev_*.jsonl"):
        write_rows(path, [{key: row[key] for key in ("id", "lang", "source")}
                          for row in read_rows(path)])
    gb.main(fake_run.argv)
    after = {p.name: p.read_bytes() for p in (fake_run.out / "dev/predictions").rglob("*.jsonl")}
    assert before == after


def test_cpu_dispatch_never_requests_fp16(fake_run):
    gb.main([*fake_run.argv, "--device", "cpu"])
    assert all(kw["device"] == "cpu" and kw["dtype_arg"] == "fp32"
               for _, _, kw in fake_run.loads)


def test_predictions_reach_evaluator_and_analyzer(fake_run, monkeypatch):
    import analyze_v2 as av
    import evaluate_v2 as ev
    import gec_eval as gec

    # Gold tối thiểu chỉ nằm trong thư mục tạm của kiểm thử.
    gold = {"id": "vi-a", "lang": "vi", "source": "Doanh thu tăng",
            "target": "Doanh thu tăng", "references": ["Doanh thu tăng"],
            "doc_id": "AAA_vi_2025", "origin": "correct", "noise": "gram"}
    for split in ("fingram_dev", "fingram_test", "l1"):
        write_rows(fake_run.data / f"{split}_vi.jsonl", [gold])
    gb.main([*fake_run.argv, "--baseline", "bmd1905", "--official_test"])
    with tarfile.open(fake_run.out / "sealed/zs-bmd1905.tar.gz") as tar:
        for split in ("fingram-test", "l1"):
            name = f"zs-bmd1905-{split}_vi_gram.jsonl"
            path = fake_run.out / "opened" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(tar.extractfile(f"test/predictions/{name}").read())
    monkeypatch.setattr(ev, "check_protocol", lambda _: {
        "protocol_sha256": "1" * 64, "protocol_commit": "2" * 40})
    monkeypatch.setattr(ev, "locked_test_hashes", lambda: {})
    metrics_dir = fake_run.out / "metrics"
    summary = fake_run.out / "summary.csv"
    for split in ("fingram_dev", "fingram_test", "l1"):
        tag = split.replace("_", "-")
        name = f"zs-bmd1905-{tag}_vi_gram.jsonl"
        prediction = (fake_run.out / "dev/predictions" / name if split == "fingram_dev"
                      else fake_run.out / "opened" / name)
        gold_path = fake_run.data / f"{split}_vi.jsonl"
        args = ["--split", split, "--pred", str(prediction), "--gold", str(gold_path),
                "--no_terms", "--metrics_dir", str(metrics_dir), "--summary", str(summary),
                "--access_log", str(fake_run.access)]
        if split != "fingram_dev":
            args += ["--official_test"]
        assert ev.main(args) == 0
        if split != "l1":
            items = gec.load_items(gold_path, prediction, "vi")
            report = {"gold": str(gold_path), "prediction": str(prediction),
                      **gec.evaluate_by_origin(items, "vi", gleu_iterations=1)}
            gb.write_json(metrics_dir / f"{prediction.stem}.gec.json", report)
    scores, grammar, _, _ = av.read_inputs(metrics_dir)
    assert {score.split for score in scores} == {"fingram_dev", "fingram_test", "l1"}
    assert {score.system for score in scores} == {"ZS-BMD1905"}
    assert {av.grammar_identity(report) for report in grammar} == {
        ("ZS-BMD1905", "fingram_dev", "vi"), ("ZS-BMD1905", "fingram_test", "vi")}
    l1 = next(score for score in scores if score.split == "l1" and score.variant == "verbatim")
    assert l1.block["documents"]["AAA_vi_2025"]["lines_changed"] == 1


@pytest.mark.parametrize("value", [None, "main", "abc123", "g" * 40])
def test_missing_or_mutable_revision_fails_before_read(fake_run, monkeypatch, value):
    monkeypatch.setattr(gb, "REVISION_FILE", fake_run.out / "revisions.json")
    gb.write_json(gb.REVISION_FILE, {})
    argv = ["--baseline", "bmd1905", "--data_dir", str(fake_run.data),
            "--out_dir", str(fake_run.out)]
    if value is not None:
        argv += ["--bmd1905_revision", value]
    with pytest.raises(ValueError, match="commit SHA"):
        gb.main(argv)
    assert fake_run.reads == [] and fake_run.loads == []
