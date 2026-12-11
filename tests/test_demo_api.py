"""Test API demo (demo/api/app.py) bằng TestClient, chỉ dùng mô hình baseline (không cần GPU)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from fastapi.testclient import TestClient
except ImportError:  # fastapi/httpx chưa cài
    TestClient = None


def _load_app():
    spec = importlib.util.spec_from_file_location("demo_api_app", ROOT / "demo" / "api" / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_api_app"] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(TestClient is None, "fastapi chưa được cài")
class TestDemoApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_app()
        cls.client = TestClient(cls.mod.app)

    def test_health(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("limits", body)

    def test_models_and_examples(self) -> None:
        models = self.client.get("/api/models").json()
        ids = [m["id"] for m in models["models"]["vi"]]
        self.assertIn("baseline", ids)
        self.assertTrue(all("hf_repo" not in m for m in models["models"]["vi"]))
        ex = self.client.get("/api/examples").json()
        self.assertTrue(ex["vi"] and ex["en"])
        self.assertEqual(set(ex["vi"][0]), {"title", "source", "target"})

    def test_correct_baseline_with_target(self) -> None:
        r = self.client.post(
            "/api/correct",
            json={"lang": "vi", "text": "NĂM 2O24\n  chi phí  ", "target": "NĂM 2024\nchi phí", "models": ["baseline"]},
        )
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["lines"], ["NĂM 2O24", "chi phí"])
        res = body["results"][0]
        self.assertIsNone(res["error"])
        self.assertEqual(res["predictions"], ["NĂM 2O24", "chi phí"])
        self.assertEqual([s["exact"] for s in res["stats"]], [False, True])

    def test_target_line_mismatch_is_warning_not_error(self) -> None:
        r = self.client.post(
            "/api/correct", json={"lang": "vi", "text": "a b\nc d", "target": "a b", "models": ["baseline"]}
        )
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(r.json()["targets"])
        self.assertTrue(r.json()["warnings"])

    def test_validation_errors(self) -> None:
        cases = [
            {"lang": "vi", "text": "   ", "models": ["baseline"]},
            {"lang": "vi", "text": "\n".join(["x"] * 21), "models": ["baseline"]},
            {"lang": "vi", "text": "x" * 601, "models": ["baseline"]},
            {"lang": "vi", "text": "abc", "models": ["grammarly/coedit-large"]},  # model EN cho tiếng Việt
            {"lang": "fr", "text": "abc", "models": ["baseline"]},
            {"lang": "vi", "text": "abc", "models": []},
        ]
        for body in cases:
            with self.subTest(body=str(body)[:60]):
                self.assertEqual(self.client.post("/api/correct", json=body).status_code, 422)

    def test_ocr_rejects_non_image_or_reports_missing_tesseract(self) -> None:
        r = self.client.post("/api/ocr", files={"file": ("a.txt", b"not an image", "text/plain")}, data={"lang": "vi"})
        # 503 khi máy chưa cài Tesseract, 415 khi đã cài nhưng tệp không phải ảnh.
        self.assertIn(r.status_code, (415, 503))
        self.assertIn("detail", r.json())


if __name__ == "__main__":
    unittest.main()
