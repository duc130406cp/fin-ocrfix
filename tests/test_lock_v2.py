"""Unit tests cho src/lock_v2.py: δ của C1, tập RQ3b dẫn xuất, mốc khóa và lock đã commit."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lock_v2 as lock  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from download_data import FILES as DOWNLOADED  # noqa: E402

LOCK = ROOT / "data" / "v2" / lock.LOCK_NAME


def record(doc: str, index: int, noise: str, source: str, target: str) -> dict:
    return {"id": f"vi_{doc}{index}_{noise}", "doc_id": doc, "noise": noise, "source": source,
            "target": target}


def write_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class DeltaTests(unittest.TestCase):
    def test_doc_cer_uses_light_only(self) -> None:
        rows = [record("A", 0, "light", "abcx", "abcd"), record("A", 0, "heavy", "", "abcd"),
                record("B", 0, "light", "wxyz", "wxyz")]
        self.assertEqual(lock.doc_cer(rows), {"A": 0.25, "B": 0.0})

    def test_c1_delta_is_unweighted_mean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            for lang in ("vi", "en"):
                write_lines(data / f"{lang}_test.jsonl",
                            [record("A", 0, "light", "abcx", "abcd"),
                             record("A", 1, "light", "efgh", "efghijkl")])
                write_lines(data / "v2" / f"testB_{lang}.jsonl",
                            [record("B", 0, "light", "wxyz", "wxyz")])
            result = lock.c1_delta(data)
            cell = result["languages"]["vi"]
            # A: (1 + 4) / 12; B: 0; trung bình không trọng số rồi nhân 0,1.
            self.assertAlmostEqual(cell["mean_doc_cer"], (5 / 12) / 2, places=7)
            self.assertAlmostEqual(cell["delta"], 0.1 * (5 / 12) / 2, places=7)
            self.assertEqual(cell["documents"], 2)
            self.assertIn("data/vi_test.jsonl", result["inputs"])


class Rq3bTests(unittest.TestCase):
    def test_eval_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            write_lines(data / "vi_test.jsonl", [record("A", 0, "light", "x", "Doanh thu tăng"),
                                                 record("A", 0, "heavy", "y", "Doanh thu tăng")])
            write_lines(data / "v2" / "testB_vi.jsonl", [record("B", 0, "light", "z", "Lợi nhuận")])
            result = lock.rq3b_eval(data)
            self.assertEqual(result["lines"], 2)
            self.assertEqual(result["documents"], 2)
            expected = ('{"id": "vi_A0", "doc_id": "A", "source": "Doanh thu tang", '
                        '"target": "Doanh thu tăng"}\n{"id": "vi_B0", "doc_id": "B", '
                        '"source": "Loi nhuan", "target": "Lợi nhuận"}\n')
            self.assertEqual(result["sha256"],
                             hashlib.sha256(expected.encode("utf-8")).hexdigest())


class HelperTests(unittest.TestCase):
    def test_lf_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.py"
            path.write_bytes(b"a\r\nb\r\n")
            self.assertEqual(lock.lf_sha256(path), hashlib.sha256(b"a\nb\n").hexdigest())

    def test_artefact_digest_is_order_free(self) -> None:
        files = {"b": {"sha256": "2"}, "a": {"sha256": "1"}}
        self.assertEqual(lock.artefact_digest(files),
                         hashlib.sha256(b"a 1\nb 2\n").hexdigest())

    def test_stage(self) -> None:
        self.assertEqual(lock.stage_of("val_vi.jsonl"), "g1")
        self.assertEqual(lock.stage_of("fingram_pool_test_vi.jsonl"), "g1")
        self.assertNotEqual(lock.stage_of("fingram_test_vi.jsonl"), "g1")
        self.assertNotEqual(lock.stage_of("scan_eval_vi.jsonl"), "g1")
        self.assertNotEqual(lock.stage_of("spotcheck/qa_trainval.csv"), "g1")
        self.assertNotEqual(lock.stage_of("reverse_decontam.json"), "g1")


class CommittedLockTests(unittest.TestCase):
    def setUp(self) -> None:
        if not LOCK.exists():
            self.skipTest("dataset_v2.lock.json chưa có")
        self.lock = json.loads(LOCK.read_text(encoding="utf-8"))

    def test_g1_files_unchanged(self) -> None:
        changed = []
        for name, info in self.lock["files"].items():
            if info["stage"] != "g1":
                continue
            if not (ROOT / name).exists() and Path(name).stem in DOWNLOADED:
                continue
            raw = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(raw).hexdigest() != info["sha256"]:
                changed.append(name)
        self.assertEqual(changed, [])

    def test_amendments_match_code(self) -> None:
        if "amendments" in self.lock:
            self.assertEqual(self.lock["amendments"], list(lock.AMENDMENTS))

    def test_delta_and_counts(self) -> None:
        for lang in ("vi", "en"):
            cell = self.lock["c1_delta"]["languages"][lang]
            self.assertGreater(cell["delta"], 0)
            self.assertAlmostEqual(cell["delta_points"], 100 * cell["delta"], places=4)
        self.assertEqual(self.lock["c1_delta"]["languages"]["vi"]["documents"], 18)
        self.assertEqual(self.lock["c1_delta"]["languages"]["en"]["documents"], 15)
        self.assertEqual(self.lock["rq3b_eval"]["lines"], 1800)
        records = self.lock["counts"]["records"]
        self.assertEqual(records["val_vi"] + records["val_en"], 1200)
        self.assertEqual(records["testB_vi"] + records["testB_en"], 2100)


if __name__ == "__main__":
    unittest.main()
