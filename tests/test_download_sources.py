"""Kiểm tra tải nguồn bằng file tạm, không truy cập mạng."""

import csv
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import download_sources  # noqa: E402


class TestDownloadSources(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sources = self.root / "sources.csv"
        self.pdf_dir = self.root / "pdf"
        self.pdf_dir.mkdir()
        self.content = b"%PDF-test\n%%EOF"
        self.row = {"doc_id": "REPORT", "filename": "report.pdf", "url": "https://example.com/report.pdf",
                    "sha256": hashlib.sha256(self.content).hexdigest()}

    def write_sources(self) -> None:
        with self.sources.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.row)
            writer.writeheader()
            writer.writerow(self.row)

    def test_resume_and_verify_before_rename(self) -> None:
        self.write_sources()
        partial = self.pdf_dir / "report.pdf.part"
        partial.write_bytes(self.content[:5])

        def complete(command, **kwargs):
            self.assertIn("-C", command)
            partial.write_bytes(self.content)

        with patch.object(subprocess, "run", side_effect=complete) as call:
            download_sources.download_sources(self.sources, self.pdf_dir)
            self.assertEqual((self.pdf_dir / "report.pdf").read_bytes(), self.content)
            download_sources.download_sources(self.sources, self.pdf_dir)
            self.assertEqual(call.call_count, 1)

    def test_download_checksum_mismatch_stays_partial(self) -> None:
        self.write_sources()
        partial = self.pdf_dir / "report.pdf.part"
        with patch.object(subprocess, "run", side_effect=lambda *a, **k: partial.write_bytes(b"wrong")):
            with self.assertRaisesRegex(ValueError, "sai checksum"):
                download_sources.download_sources(self.sources, self.pdf_dir)
        self.assertFalse((self.pdf_dir / "report.pdf").exists())

    def test_existing_file_is_not_overwritten_on_mismatch(self) -> None:
        self.write_sources()
        target = self.pdf_dir / "report.pdf"
        target.write_bytes(b"existing")
        with patch.object(subprocess, "run") as call:
            with self.assertRaisesRegex(ValueError, "sai checksum"):
                download_sources.download_sources(self.sources, self.pdf_dir)
            call.assert_not_called()
        self.assertEqual(target.read_bytes(), b"existing")

    def test_manifest_path_cannot_escape_download_directory(self) -> None:
        self.row["filename"] = "../report.pdf"
        self.write_sources()
        with self.assertRaisesRegex(ValueError, "filename"):
            download_sources.download_sources(self.sources, self.pdf_dir)


if __name__ == "__main__":
    unittest.main()
