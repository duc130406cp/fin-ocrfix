"""Unit tests cho src/build_eval_v2.py: tham số dựng theo công thức test v1, kiểm hạn ngạch, collect."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_eval_v2 as be  # noqa: E402

SOURCES = [
    {"doc_id": "AAA_2024_BCTN_VI", "lang": "vi", "sha256": "a" * 64},
    {"doc_id": "BBB_2024_BCTN_VI", "lang": "vi", "sha256": "b" * 64},
    {"doc_id": "CCC_2024_BCTN_EN", "lang": "en", "sha256": "c" * 64},
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records_for(doc_id: str, lang: str, numeric: int, total: int) -> list[dict]:
    rows = []
    for i in range(total):
        base = f"{lang}_{hashlib.sha256(f'{doc_id}{i}'.encode()).hexdigest()[:16]}"
        target = f"Dòng {i} có số" if i < numeric else "Dòng không có chữ số nào"
        for noise in ("light", "heavy"):
            rows.append({"id": f"{base}_{noise}", "lang": lang, "split": "test", "noise": noise,
                         "doc_id": doc_id, "page": 1, "has_number": i < numeric,
                         "source": target if noise == "light" else target[:-1],
                         "target": target, "error_types": []})
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8", newline="\n")


def make_build(root: Path, records: list[dict]) -> tuple[Path, Path]:
    build = root / "build_val"
    build.mkdir()
    sources = root / "sources_val.csv"
    with sources.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["doc_id", "lang", "sha256"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(SOURCES)
    for lang in ("vi", "en"):
        write_jsonl(build / f"{lang}_test.jsonl", [r for r in records if r["lang"] == lang])
        write_jsonl(build / f"{lang}_dev.jsonl", [])
    write_jsonl(build / "line_manifest.jsonl",
                [{"id": r["id"], "filename": "pdf/x.pdf", "page": 1} for r in records])
    meta = {"seed": 42, "base_line_counts": {"vi": 200, "en": 50}, "dev_lines_per_language": 0,
            "split_policy": "stratified_by_document_and_numbers; protected_dev",
            "sources": SOURCES, "versions": {"tesseract": "5.3.4"},
            "output_sha256": {name: sha(build / name) for name in be.BUILD_OUTPUTS}}
    (build / "dataset.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8", newline="\n")
    return build, sources


def valid_records() -> list[dict]:
    return (records_for("AAA_2024_BCTN_VI", "vi", 20, 100)
            + records_for("BBB_2024_BCTN_VI", "vi", 20, 100)
            + records_for("CCC_2024_BCTN_EN", "en", 7, 50))


class TestArgv(unittest.TestCase):
    def test_v1_recipe_per_document(self) -> None:
        pdf, out = Path("/data"), Path("/data/v2/b")
        argv = be.build_argv(SOURCES, Path("s.csv"), pdf, out, 12)
        self.assertEqual(argv, ["--pdf_dir", str(pdf), "--sources", "s.csv", "--out", str(out),
                                "--seed", "42", "--vi_lines", "200", "--en_lines", "50",
                                "--dev_lines", "0", "--stratified", "--workers", "12"])

    def test_testb_sources_give_protocol_counts(self) -> None:
        rows = be.read_sources(ROOT / "data" / "v2" / "sources_testB.csv")
        self.assertEqual(be.docs_per_lang(rows), {"vi": 8, "en": 5})
        self.assertEqual(be.base_line_counts(rows), {"vi": 800, "en": 250})
        rows = be.read_sources(ROOT / "data" / "v2" / "sources_val.csv")
        self.assertEqual(be.base_line_counts(rows), {"vi": 400, "en": 200})

    def test_rejects_unknown_language_and_set(self) -> None:
        with self.assertRaises(ValueError):
            be.docs_per_lang([{"lang": "fr"}])
        with self.assertRaises(ValueError):
            be.sources_path("train")


class TestQuota(unittest.TestCase):
    def test_accepts_exact_quota(self) -> None:
        be.check_quota(valid_records(), SOURCES)

    def test_rejects_wrong_numeric_share_missing_noise_and_extra_doc(self) -> None:
        wrong = (records_for("AAA_2024_BCTN_VI", "vi", 19, 100)
                 + records_for("BBB_2024_BCTN_VI", "vi", 20, 100)
                 + records_for("CCC_2024_BCTN_EN", "en", 0, 50))
        with self.assertRaises(ValueError):
            be.check_quota(wrong, SOURCES)
        with self.assertRaises(ValueError):
            be.check_quota(valid_records()[:-1], SOURCES)
        with self.assertRaises(ValueError):
            be.check_quota(valid_records() + records_for("DDD", "en", 0, 1), SOURCES)
        short = valid_records()[:-2]
        with self.assertRaises(ValueError):
            be.check_quota(short, SOURCES)


class TestCollect(unittest.TestCase):
    def run_collect(self, root: Path, build: Path, sources: Path) -> int:
        args = be.parse_args(["collect", "--set", "val", "--sources", str(sources),
                              "--build_dir", str(build), "--out_dir", str(root / "out")])
        with mock.patch("builtins.print"):
            return be.command_collect(args)

    def test_copies_bytes_and_writes_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build, sources = make_build(root, valid_records())
            self.assertEqual(self.run_collect(root, build, sources), 0)
            out = root / "out"
            self.assertEqual((out / "val_vi.jsonl").read_bytes(),
                             (build / "vi_test.jsonl").read_bytes())
            self.assertEqual((out / "val_build_meta.json").read_bytes(),
                             (build / "dataset.meta.json").read_bytes())
            stats = json.loads((out / "val_stats.json").read_text(encoding="utf-8"))
            vi_sha = sha(build / "vi_test.jsonl")
            with self.assertRaises(FileExistsError):
                self.run_collect(root, build, sources)
        cells = stats["stats"]["cells"]
        self.assertEqual(sorted(cells), ["en_heavy", "en_light", "vi_heavy", "vi_light"])
        self.assertEqual(cells["vi_light"]["records"], 200)
        self.assertEqual(cells["vi_light"]["has_number"], 40)
        self.assertEqual(cells["vi_light"]["source_cer"], 0.0)
        self.assertGreater(cells["vi_heavy"]["source_cer"], 0.0)
        self.assertEqual(cells["en_heavy"]["unchanged_source"], 0)
        self.assertEqual(stats["stats"]["documents"]["CCC_2024_BCTN_EN_light"]["records"], 50)
        self.assertEqual(stats["files_sha256"]["val_vi.jsonl"], vi_sha)
        self.assertIsNone(stats["build"])

    def test_rejects_tampered_output_and_wrong_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build, sources = make_build(root, valid_records())
            with (build / "en_test.jsonl").open("a", encoding="utf-8") as stream:
                stream.write("\n")
            with self.assertRaises(ValueError):
                self.run_collect(root, build, sources)
            self.assertFalse((root / "out").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build, sources = make_build(root, valid_records())
            meta = json.loads((build / "dataset.meta.json").read_text(encoding="utf-8"))
            meta["seed"] = 7
            (build / "dataset.meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.run_collect(root, build, sources)

    def test_rejects_non_nfc_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(unicodedata.normalize("NFD", "Đồng") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                be.check_text(path)
            path.write_bytes(b"a\r\n")
            with self.assertRaises(ValueError):
                be.check_text(path)


if __name__ == "__main__":
    unittest.main()
