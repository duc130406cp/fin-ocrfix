"""Test API demo (demo/api/app.py) bằng TestClient, chỉ dùng mô hình baseline (không cần GPU)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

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
        engines = body["ocr_engines"]
        self.assertIn(engines["default"]["vi"], engines["options"]["vi"])
        self.assertIn(engines["default"]["en"], engines["options"]["en"])
        self.assertNotIn("rapidocr+vietocr", engines["options"]["en"])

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

    def test_target_line_mismatch_requires_correction(self) -> None:
        r = self.client.post(
            "/api/correct", json={"lang": "vi", "text": "a b\nc d", "target": "a b", "models": ["baseline"]}
        )
        self.assertEqual(r.status_code, 422)
        self.assertIn("detail", r.json())

    def test_validation_errors(self) -> None:
        cases = [
            {"lang": "vi", "text": "   ", "models": ["baseline"]},
            {"lang": "vi", "text": "\n".join(["x"] * 2001), "models": ["baseline"]},
            {"lang": "vi", "text": "x" * 601, "models": ["baseline"]},
            {"lang": "vi", "text": "abc", "models": ["grammarly/coedit-large"]},  # model EN cho tiếng Việt
            {"lang": "fr", "text": "abc", "models": ["baseline"]},
            {"lang": "vi", "text": "abc", "models": []},
        ]
        for body in cases:
            with self.subTest(body=str(body)[:60]):
                self.assertEqual(self.client.post("/api/correct", json=body).status_code, 422)

    def test_ocr_rejects_non_image_or_reports_missing_tesseract(self) -> None:
        with patch.dict(self.mod.settings.ocr_engine, {"vi": "tesseract"}):
            r = self.client.post("/api/ocr", files={"file": ("a.txt", b"not an image", "text/plain")},
                                 data={"lang": "vi"})
        # 503 khi máy chưa cài Tesseract, 415 khi đã cài nhưng tệp không phải ảnh.
        self.assertIn(r.status_code, (415, 503))
        self.assertIn("detail", r.json())

    def test_whole_page_batches_twenty_lines_in_order(self) -> None:
        calls = []

        def fake(model, lines, **kwargs):
            calls.append(list(lines))
            return [line.replace("thuan", "thuần") for line in lines]

        lines = [f"phan thu thuan trong bao cao {index}" for index in range(45)]
        with patch.object(self.mod.core, "run_model_on_lines", side_effect=fake), \
                patch.object(self.mod.core, "last_edit_scores", return_value=[]):
            response = self.client.post("/api/correct", json={
                "lang": "vi", "text": "\n".join(lines), "models": ["byt5-base"],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([len(batch) for batch in calls], [20, 20, 5])
        self.assertEqual([line for batch in calls for line in batch], lines)
        result = response.json()["results"][0]
        self.assertIsNone(result["error"])
        self.assertEqual(result["predictions"], [line.replace("thuan", "thuần") for line in lines])
        self.assertEqual(len(result["review_edits"]), 45)
        self.assertEqual(len({edit["id"] for edit in result["review_edits"]}), 45)
        self.assertIn("stats", result)
        self.assertIn("seconds", result)

    def test_review_fields_confidences_and_default_catalog_selection(self) -> None:
        source = "phan chi phi nam nay 2O24"
        prediction = "phần chi phi nam nay 2024"
        with patch.object(self.mod.core, "run_model_on_lines", return_value=[prediction]) as run, \
                patch.object(self.mod.core, "last_edit_scores", return_value=[[0.999, 0.999]]):
            response = self.client.post("/api/correct", json={
                "lang": "vi", "text": source,
                "line_boxes": [{"text": source, "words": [{"text": w, "conf": 25} for w in source.split()]}],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(run.call_args.args[0], "byt5-base")
        body = response.json()
        result = body["results"][0]
        self.assertIsNone(result["error"])
        edits = result["review_edits"]
        self.assertEqual(edits[0]["type"], "Dấu")
        self.assertEqual(edits[0]["ocr_confidence"], {"min": 25, "mean": 25})
        self.assertEqual(edits[0]["model_confidence"], 0.999)
        self.assertEqual(edits[0]["decision"], "auto_apply")
        self.assertEqual(edits[1]["decision"], "pending")
        self.assertEqual(result["review_text"], "phần chi phi nam nay 2O24")
        for edit in edits:
            self.assertEqual(source[edit["span"]["start"]:edit["span"]["end"]], edit["source"])
        choices = {edit["id"]: "accept" for edit in edits}
        exported = self.client.post("/api/export", json={
            "source": source, "prediction": prediction, "decisions": choices,
        })
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertEqual(exported.json()["text"], prediction)
        self.assertEqual(self.client.get("/api/models").json()["defaults"]["vi"], ["byt5-base"])

    def test_bypass_is_enforced_server_side_and_low_confidence_is_reviewed(self) -> None:
        lines = ["short heading", "1.000 2.000 3.000 4.000 5.000", "phan chi phi nam nay tang"]
        boxes = [{"text": line, "words": [{"text": w, "conf": 20 if i == 0 else 95} for w in line.split()]}
                 for i, line in enumerate(lines)]
        with patch.object(self.mod.core, "run_model_on_lines", side_effect=lambda model, lines, **kw: lines) as run, \
                patch.object(self.mod.core, "last_edit_scores", return_value=[]):
            response = self.client.post("/api/correct", json={
                "lang": "vi", "text": "\n".join(lines), "models": ["byt5-base"], "line_boxes": boxes,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(run.call_args.args[1], [lines[2]])
        self.assertEqual(response.json()["results"][0]["predictions"], lines)
        reviews = response.json()["line_reviews"]
        self.assertTrue(reviews[0]["bypass"] and reviews[0]["needs_review"])
        self.assertIn("number_only", reviews[1]["bypass_reasons"])
        self.assertFalse(reviews[1]["needs_review"])

    def test_export_requires_each_number_decision_even_for_guard_safe_changes(self) -> None:
        source, prediction = "thuan nam 2O24 va 10:000", "thuần nam 2024 va 10.000"
        response = self.client.post("/api/export", json={"source": source, "prediction": prediction})
        self.assertEqual(response.status_code, 409, response.text)
        pending = response.json()["detail"]["pending_number_edits"]
        self.assertEqual(len(pending), 2)
        choices = {pending[0]["id"]: "accept"}
        partial = self.client.post("/api/export", json={
            "source": source, "prediction": prediction, "decisions": choices,
        })
        self.assertEqual(partial.status_code, 409)
        self.assertEqual(len(partial.json()["detail"]["pending_number_edits"]), 1)
        choices[pending[1]["id"]] = "reject"
        response = self.client.post("/api/export", json={
            "source": source, "prediction": prediction, "decisions": choices,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "thuan nam 2024 va 10:000")

    def test_export_accept_reject_and_unknown_id_validation(self) -> None:
        from review import review_edits

        source, prediction = "thuan va phi", "thuần va phí"
        rows = review_edits(source, prediction)
        choices = {rows[0]["id"]: "accept", rows[1]["id"]: "reject"}
        response = self.client.post("/api/export", json={
            "source": source, "prediction": prediction, "decisions": choices,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "thuần va phi")
        invalid = self.client.post("/api/export", json={
            "source": source, "prediction": prediction, "decisions": {"forged": "accept"},
        })
        self.assertEqual(invalid.status_code, 422)

    def test_export_ignores_foreign_ids_and_requires_sign_decisions(self) -> None:
        from review import review_edits

        source, prediction = "lai thuan nam - 1.250 trong", "lai thuần nam 1.250 trong"
        other = review_edits("thuan va phi", "thuần va phí")
        forged = self.client.post("/api/export", json={
            "source": source, "prediction": prediction, "decisions": {other[0]["id"]: "accept"},
        })
        self.assertEqual(forged.status_code, 422)
        pending = self.client.post("/api/export", json={"source": source, "prediction": prediction})
        self.assertEqual(pending.status_code, 409)
        sign = pending.json()["detail"]["pending_number_edits"]
        self.assertEqual([edit["source"] for edit in sign], ["- "])
        rows = review_edits(source, prediction)
        response = self.client.post("/api/export", json={
            "source": source, "prediction": prediction,
            "decisions": {row["id"]: "accept" if row["touches_number"] else "reject" for row in rows},
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "lai thuan nam 1.250 trong")
        too_long = self.client.post("/api/export", json={"source": "x" * 2401, "prediction": "y"})
        self.assertEqual(too_long.status_code, 422)

    def test_multiline_prediction_keeps_source_line_and_warns(self) -> None:
        lines = ["phan chi phi nam nay tang", "phan thu thuan nam nay giam"]
        with patch.object(self.mod.core, "run_model_on_lines",
                          return_value=["phần chi\nphí nam nay tăng", "phần thu thuần nam nay giảm"]), \
                patch.object(self.mod.core, "last_edit_scores", return_value=[]):
            response = self.client.post("/api/correct", json={"lang": "vi", "text": "\n".join(lines)})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        result = body["results"][0]
        self.assertIsNone(result["error"])
        self.assertEqual(result["predictions"], [lines[0], "phần thu thuần nam nay giảm"])
        self.assertTrue(all(edit["span"]["start"] > len(lines[0]) for edit in result["review_edits"]))
        self.assertEqual(len(body["warnings"]), 1)

    def test_ocr_word_metadata_must_match_source(self) -> None:
        response = self.client.post("/api/correct", json={
            "lang": "vi", "text": "phan chi phi nam nay tang", "models": ["baseline"],
            "line_boxes": [{"text": "phan chi phi nam nay tang", "words": [{"text": "wrong", "conf": 90}]}],
        })
        self.assertEqual(response.status_code, 422)

    def test_grammar_suggestions_remain_pending_with_high_confidence(self) -> None:
        source, prediction = "these company reports are complete", "these companies reports are complete"
        with patch.object(self.mod.core, "run_model_on_lines", return_value=[prediction]), \
                patch.object(self.mod.core, "last_edit_scores", return_value=[[0.999]]):
            response = self.client.post("/api/correct", json={
                "lang": "en", "mode": "grammar", "models": ["grammarly/coedit-large"], "text": source,
                "line_boxes": [{"text": source, "words": [{"text": w, "conf": 20} for w in source.split()]}],
            })
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()["results"][0]
        self.assertIsNone(result["error"])
        self.assertEqual(result["review_edits"][0]["type"], "Ngữ pháp")
        self.assertEqual(result["review_edits"][0]["decision"], "pending")
        self.assertEqual(result["review_text"], source)

    def test_all_bypassed_lines_do_not_load_default_model(self) -> None:
        with patch.object(self.mod.core, "run_model_on_lines") as run:
            response = self.client.post("/api/correct", json={"lang": "vi", "text": "1.000\nheading"})
        self.assertEqual(response.status_code, 200, response.text)
        run.assert_not_called()
        result = response.json()["results"][0]
        self.assertEqual(result["predictions"], ["1.000", "heading"])
        self.assertEqual(result["review_edits"], [])
        self.assertEqual(result["load_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
