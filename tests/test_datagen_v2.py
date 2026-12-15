"""Unit tests cho src/datagen_v2.py: nhiễu, hash pixel, OCR, ngữ cảnh, cổng trích, hồi quy với v1."""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import tempfile
import unicodedata
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest import mock

import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_dataset as bd  # noqa: E402
import datagen_v2 as dg  # noqa: E402
from v2paths import V1PathError  # noqa: E402

FROZEN_PIXEL_SHA256 = {
    "vi_c411af61f77e1f7a_light": "77372a5fe10baf6642baa604e486289c10680024150fe7e6c5189d4c22b81e4c",
    "vi_c411af61f77e1f7a_heavy": "5fbcbbac9e3ebfb66abaf4d2e5e9ab5a2b1d6278379f86815253cc6d329c88a8",
    "en_43d10fdc1a4bf8cb_light": "06009f3d99831ea82c64ff952a869160856429041f4ef97fd344f0bc2ed54f39",
    "en_43d10fdc1a4bf8cb_heavy": "16021144f24306ea39293f9a8eaae2364870a75a84d6338ea5416313cbe48b1c",
    # Dòng IMP VI trang 91: lệch ±1 nếu dùng lại Document đang mở.
    "vi_57c8927f5bc0c189_light": "61843b8fbe8c1baccf2ffe48521b1ba363b7e7378e9eb565196103a0f06d9491",
    "vi_57c8927f5bc0c189_heavy": "5ffd86769f3870264db787c8b22079cad1888ad257ac54281291f6f6dde76b01",
}
PROSE = (
    "The Company prepares its financial statements in accordance with accounting standards",
    "and the related statutory requirements applicable to financial reporting in Vietnam.",
    "Revenue is recognised when the significant risks and rewards of ownership are transferred",
    "to the buyer and the amount of revenue can be measured reliably by the management team.",
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def v1_sources() -> list[dict] | None:
    if not all((dg.PDF_V1 / row["filename"]).is_file() for row in read_jsonl_sources()):
        return None
    return bd.load_sources(ROOT / "data" / "sources.csv", dg.PDF_V1)


def read_jsonl_sources() -> list[dict]:
    import csv

    with (ROOT / "data" / "sources.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def text_image(seed: int = 0) -> Image.Image:
    image = Image.new("RGB", (480, 48), "white")
    draw = ImageDraw.Draw(image)
    random.seed(seed)
    for x in range(10, 470, 9):
        draw.rectangle((x, 12, x + 4, 12 + random.randint(10, 24)), fill="black")
    return image


def page_lines(page: pymupdf.Page) -> list[dict]:
    return [line for block in page.get_text("dict")["blocks"] if block["type"] == 0
            for line in block["lines"] if dg.line_text(line)]


def write_prose(page: pymupdf.Page, x: float, y: float, lines=PROSE, **kwargs) -> None:
    for i, text in enumerate(lines):
        page.insert_text((x, y + 16 * i), text, fontsize=9, **kwargs)


def extract_stats(source: dict) -> tuple[str, dict]:
    result = dg.extract_document(source, dg.PDF_V1)
    return source["doc_id"], result.stats


class TestDegrade(unittest.TestCase):
    def test_presets_are_the_v1_add_noise_path(self) -> None:
        image = text_image()
        for preset in ("light", "heavy"):
            seed = bd.stable_seed(42, "vi_0000000000000000", preset)
            expected = bd.add_noise(image, preset, seed)
            actual = dg.degrade(image, {"preset": preset}, seed)
            self.assertEqual(dg.pixel_sha256(actual), dg.pixel_sha256(expected))
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_preset_rejects_extra_parameters(self) -> None:
        with self.assertRaises(ValueError):
            dg.degrade(text_image(), {"preset": "light", "blur": 0.1}, 1)

    def test_rand_is_deterministic_for_seed(self) -> None:
        params = dg.sample_rand_params(random.Random(3))
        params.update(salt_pepper_fraction=0.01, dpi=150)
        first = dg.degrade(text_image(), params, 11)
        second = dg.degrade(text_image(), params, random.Random(11))
        third = dg.degrade(text_image(), params, 12)
        self.assertEqual(dg.pixel_sha256(first), dg.pixel_sha256(second))
        self.assertNotEqual(dg.pixel_sha256(first), dg.pixel_sha256(third))

    def test_rand_resizes_by_dpi(self) -> None:
        params = {"preset": "rand", "dpi": 150, "blur": 0.0, "jpeg_quality": 90,
                  "rotation_degrees": 0.0, "salt_pepper_fraction": 0.0, "gamma": 1.0,
                  "contrast": 1.0, "morph": None, "morph_strength": 0.0}
        self.assertEqual(dg.degrade(text_image(), params, 0).size, (240, 24))
        params.update(rotation_degrees=1.5, morph="dilate", morph_strength=0.5, gamma=1.3)
        rotated = dg.degrade(text_image(), params, 0)
        self.assertGreater(rotated.height, 24)
        self.assertEqual(rotated.mode, "RGB")

    def test_rand_parameters_follow_plan_ranges(self) -> None:
        samples = [dg.sample_rand_params(random.Random(i)) for i in range(400)]
        for params in samples:
            self.assertEqual(params["preset"], "rand")
            self.assertTrue(90 <= params["dpi"] <= 200)
            self.assertTrue(0 <= params["blur"] <= 0.8)
            self.assertTrue(20 <= params["jpeg_quality"] <= 90)
            self.assertTrue(-1.5 <= params["rotation_degrees"] <= 1.5)
            fraction = params["salt_pepper_fraction"]
            self.assertTrue(fraction == 0 or 0.002 <= fraction <= 0.015)
            self.assertIn(params["morph"], (None, "erode", "dilate"))
        rotated = sum(p["rotation_degrees"] != 0 for p in samples) / len(samples)
        noisy = sum(p["salt_pepper_fraction"] > 0 for p in samples) / len(samples)
        morph = sum(p["morph"] is not None for p in samples) / len(samples)
        self.assertAlmostEqual(rotated, 0.5, delta=0.1)
        self.assertAlmostEqual(noisy, 0.5, delta=0.1)
        self.assertAlmostEqual(morph, 0.2, delta=0.07)

    def test_page_seed_shared_by_lines_of_a_page(self) -> None:
        a = dg.page_rand_seed(42, "DOC", 3, None)
        self.assertEqual(a, dg.page_rand_seed(42, "DOC", 3, None))
        self.assertNotEqual(a, dg.page_rand_seed(42, "DOC", 3, "left"))
        self.assertNotEqual(a, dg.page_rand_seed(42, "DOC", 4, None))

    def test_v1_preset_alternates_by_id_hash(self) -> None:
        presets = {dg.v1_preset_for(f"vi_{i:016x}") for i in range(20)}
        self.assertEqual(presets, {"light", "heavy"})
        self.assertEqual(dg.v1_preset_for("vi_abc"), dg.v1_preset_for("vi_abc"))


class TestHashes(unittest.TestCase):
    def test_pixel_hash_covers_mode_and_size(self) -> None:
        gray = Image.new("L", (4, 2), 255)
        self.assertNotEqual(dg.pixel_sha256(gray), dg.pixel_sha256(Image.new("L", (2, 4), 255)))
        self.assertNotEqual(dg.pixel_sha256(gray), dg.pixel_sha256(gray.convert("P")))
        self.assertEqual(dg.pixel_sha256(gray), dg.pixel_sha256(gray.copy()))

    def test_pixel_hash_ignores_png_encoder(self) -> None:
        image = text_image()
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", compress_level=1)
        with Image.open(io.BytesIO(buffer.getvalue())) as decoded:
            self.assertEqual(dg.pixel_sha256(decoded), dg.pixel_sha256(image))

    def test_base_id_matches_frozen_manifest(self) -> None:
        manifest = {row["id"]: row for row in read_jsonl(ROOT / "data" / "line_manifest.jsonl")}
        rows = read_jsonl(ROOT / "data" / "en_dev.jsonl")[:6] + read_jsonl(
            ROOT / "data" / "vi_test.jsonl")[:6]
        for row in rows:
            entry = manifest[row["id"]]
            base_id = dg.base_id_for(row["lang"], row["doc_id"], entry["page"], entry["bbox"],
                                     row["target"])
            self.assertEqual(f"{base_id}_{row['noise']}", row["id"])


class TestOCR(unittest.TestCase):
    DATA = {
        "text": ["", "Doanh", "thu", " ", "2024", ""],
        "conf": [-1, 91.5, 88.123, -1, 45.0, 95.0],
        "left": [0, 3, 60, 0, 90, 0], "top": [0, 4, 4, 0, 5, 0],
        "width": [200, 50, 25, 0, 40, 0], "height": [30, 20, 20, 0, 18, 0],
    }

    def test_words_text_and_boxes(self) -> None:
        import pytesseract

        with mock.patch.object(pytesseract, "image_to_data", return_value=self.DATA) as call:
            result = dg.ocr_image(text_image(), "vi")
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.kwargs["config"], "--psm 7")
        self.assertEqual(call.call_args.kwargs["lang"], "vie")
        self.assertEqual(result["text"], "Doanh thu 2024")
        self.assertEqual([w["w"] for w in result["words"]], ["Doanh", "thu", "2024"])
        self.assertEqual(result["words"][1], {"w": "thu", "conf": 88.12, "box": [60, 4, 85, 24]})

    def test_record_adds_pixel_hash(self) -> None:
        import pytesseract

        image = text_image()
        with mock.patch.object(pytesseract, "image_to_data", return_value=self.DATA):
            result = dg.ocr_record(image, "en")
        self.assertEqual(result["pixel_sha256"], dg.pixel_sha256(image))

    def test_cer(self) -> None:
        self.assertEqual(dg.cer("abc", "abc"), 0)
        self.assertAlmostEqual(dg.cer("abd", "abcd"), 0.25)
        self.assertEqual(dg.cer("x", ""), 1)


class TestTextGates(unittest.TestCase):
    def test_letter_profile(self) -> None:
        profile = dg.letter_profile("Đồng 2024 abc")
        self.assertEqual(profile["letters"], 7)
        self.assertAlmostEqual(profile["vi_density"], 2 / 7)
        self.assertEqual(profile["foreign_ratio"], 0)
        broken = dg.letter_profile("ćċėëğĉ tieng")
        self.assertGreater(broken["foreign_ratio"], 0.4)

    def test_line_language(self) -> None:
        self.assertEqual(dg.line_language(
            "Doanh thu thuần về bán hàng và cung cấp dịch vụ của Công ty"), "vi")
        self.assertEqual(dg.line_language(
            "Revenue is recognised when the risks and rewards are transferred"), "en")
        self.assertEqual(dg.line_language("Ho Chi Minh City, Vietnam"), "unk")
        self.assertEqual(dg.line_language("72 Nguyễn Huệ, P.Bến Nghé, Quận 1"), "vi")
        self.assertEqual(dg.line_language("12.345.678"), "unk")

    def test_frozen_targets_language(self) -> None:
        mismatches = 0
        for lang in ("vi", "en"):
            for row in read_jsonl(ROOT / "data" / f"{lang}_dev.jsonl"):
                mismatches += dg.line_language(row["target"]) not in {lang, "unk"}
        self.assertEqual(mismatches, 0)

    def test_format_and_foreign_characters(self) -> None:
        self.assertTrue(dg.has_format_chars("\u200eViệt Nam"))
        self.assertTrue(dg.has_format_chars("invest\xad"))
        self.assertTrue(dg.has_format_chars("a\ue000b"))
        self.assertFalse(dg.has_format_chars("Việt Nam năm 2024"))
        self.assertTrue(dg.foreign_line(";OLVâĢ[\\ĞP ćċėë"))
        self.assertFalse(dg.foreign_line("Müller and Nguyễn signed the statements on time"))

    def test_page_section(self) -> None:
        self.assertEqual(dg.page_section("Mẫu số B 09 - DN\nThuyết minh", None), ("notes", "marker"))
        self.assertEqual(dg.page_section("B01-DN/HN\nTài sản", None), ("statements", "marker"))
        self.assertEqual(dg.page_section(
            "NOTES TO THE CONSOLIDATED FINANCIAL STATEMENTS", None)[0], "notes")
        self.assertEqual(dg.page_section("INDEPENDENT AUDITORS' REPORT", None)[0], "statements")
        self.assertEqual(dg.page_section("BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT", "narrative")[0],
                         "statements")
        self.assertEqual(dg.page_section("12. Hàng tồn kho", "notes"), ("notes", "inherited"))
        self.assertEqual(dg.page_section("Thông điệp", "statements"), ("narrative", "default"))


class TestNeighbours(unittest.TestCase):
    @staticmethod
    def line(x0: float, y0: float, x1: float, y1: float, text: str = "t") -> dict:
        return {"bbox": (x0, y0, x1, y1), "dir": (1.0, 0.0),
                "spans": [{"text": text, "bbox": (x0, y0, x1, y1), "size": 10}]}

    def test_nearest_overlapping_lines(self) -> None:
        lines = [
            self.line(50, 80, 300, 90, "far above"),
            self.line(50, 96, 300, 106, "above"),
            self.line(400, 110, 500, 120, "other column"),
            self.line(60, 110, 280, 120, "current"),
            self.line(60, 124, 280, 134, "below"),
        ]
        result = dg.find_neighbours(3, lines)
        self.assertEqual(result["prev"]["text"], "above")
        self.assertEqual(result["next"]["text"], "below")
        self.assertEqual(result["prev"]["bbox"], [50.0, 96.0, 300.0, 106.0])

    def test_gap_limit_and_overlap(self) -> None:
        lines = [self.line(50, 60, 300, 70, "too far"), self.line(50, 100, 300, 110, "current"),
                 self.line(310, 112, 400, 122, "no overlap")]
        self.assertEqual(dg.find_neighbours(1, lines), {"prev": None, "next": None})
        lines[0] = self.line(50, 75, 300, 85, "within 1.5h")
        self.assertEqual(dg.find_neighbours(1, lines)["prev"]["text"], "within 1.5h")


class TestSyntheticExtraction(unittest.TestCase):
    """PDF tổng hợp: so bộ trích v2 (tắt cờ) với extract_candidates, rồi kiểm tra từng cờ, cổng."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)
        write_prose(page, 50, 200)
        page = doc.new_page(width=1190, height=842)
        write_prose(page, 40, 200, lines=[f"Left {line}" for line in PROSE])
        write_prose(page, 640, 200, lines=[f"Right {line}" for line in PROSE])
        page = doc.new_page(width=595, height=842)
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
        pixmap.clear_with(230)
        page.insert_image(page.rect, pixmap=pixmap)
        write_prose(page, 50, 300, lines=[f"Background {line}" for line in PROSE])
        page = doc.new_page(width=595, height=842)
        write_prose(page, 50, 400, lines=[f"Hidden {line}" for line in PROSE], render_mode=3)
        doc.save(cls.dir / "synthetic.pdf")
        doc.close()
        cls.source = {"doc_id": "SYN_2024_EN", "lang": "en", "filename": "synthetic.pdf",
                      "company": "Synthetic", "year": "2024", "split": "train"}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_flags_off_matches_extract_candidates(self) -> None:
        expected, expected_stats = bd.extract_candidates(self.source, self.dir)
        result = dg.extract_document(self.source, self.dir)
        self.assertEqual(result.stats, expected_stats)
        self.assertEqual([(line.page, line.bbox, line.target) for line in result.lines],
                         [(c.page, c.bbox, c.target) for c in expected])
        self.assertEqual({line.extraction_path for line in result.lines}, {"v1"})
        self.assertEqual(result.stats["scan_pages_skipped"], 1)

    def test_hidden_text_page_is_gated(self) -> None:
        result = dg.extract_document(self.source, self.dir)
        hidden = [line for line in result.lines if line.page == 4]
        self.assertTrue(hidden)
        self.assertTrue(all(line.gate == "hidden_ocr" for line in hidden))
        self.assertEqual(result.gates["hidden_ocr_pages"], 1)
        self.assertEqual(result.gates["kept_lines"],
                         sum(line.gate is None for line in result.lines))

    def test_split_spreads_recovers_columns(self) -> None:
        off = dg.extract_document(self.source, self.dir)
        on = dg.extract_document(self.source, self.dir, dg.ExtractConfig(split_spreads=True))
        self.assertFalse([line for line in off.lines if line.page == 2])
        spread = [line for line in on.lines if line.page == 2]
        self.assertEqual({line.extraction_path for line in spread}, {"spread_left", "spread_right"})
        self.assertEqual({line.half for line in spread}, {"left", "right"})
        self.assertEqual(on.gates["spread_pages_split"], 1)
        left = [line for line in spread if line.half == "left"]
        self.assertEqual(left[1].prev["text"], left[0].target)

    def test_allow_bg_image_keeps_vector_text(self) -> None:
        result = dg.extract_document(self.source, self.dir, dg.ExtractConfig(allow_bg_image=True))
        background = [line for line in result.lines if line.page == 3]
        self.assertEqual(len(background), len(PROSE))
        self.assertEqual({line.extraction_path for line in background}, {"bg_image"})
        self.assertNotIn("scan_pages_skipped", result.stats)
        self.assertEqual(result.gates["bg_image_pages_kept"], 1)

    def test_vector_heavy_page_skipped(self) -> None:
        result = dg.extract_document(self.source, self.dir, dg.ExtractConfig(max_drawings=-1))
        self.assertEqual(result.gates["vector_heavy_pages_skipped"], 3)

    def test_line_fields(self) -> None:
        line = dg.extract_document(self.source, self.dir).lines[0]
        self.assertEqual(line.base_id, dg.base_id_for("en", "SYN_2024_EN", line.page, line.bbox,
                                                      line.target))
        self.assertEqual(line.company, "SYN")
        self.assertEqual(line.split, "train")
        self.assertEqual(line.section, "narrative")
        self.assertIsNone(line.prev)
        self.assertEqual(line.next["text"], PROSE[1])

    def test_spread_regions_requires_landscape_and_gutter(self) -> None:
        with pymupdf.open(self.dir / "synthetic.pdf") as doc:
            self.assertIsNone(dg.spread_regions(doc[0], page_lines(doc[0])))
            regions, crossing = dg.spread_regions(doc[1], page_lines(doc[1]))
        self.assertEqual([half for half, _, _ in regions], ["left", "right"])
        self.assertEqual(crossing, [])
        doc = pymupdf.open()
        page = doc.new_page(width=1190, height=842)
        write_prose(page, 400, 200)
        self.assertIsNone(dg.spread_regions(page, page_lines(page)))


class TestExtractCommand(unittest.TestCase):
    def test_page_count_orders_long_documents_first(self) -> None:
        self.assertEqual(dg.page_count({"page_start": "1", "page_end": "92"}), 92)
        self.assertEqual(dg.page_count({"page_start": "86", "page_end": "110"}), 25)
        self.assertEqual(dg.page_count({"page_start": "", "page_end": "", "pages": "30"}), 30)

    @staticmethod
    def extracted(texts: list[tuple[int, str | None, str]]) -> dg.ExtractResult:
        lines = [dg.ExtractedLine(
            base_id=f"vi_{i:016x}", doc_id="SYN_2024_VI", company="SYN", year="2024", lang="vi",
            split="train", filename="x.pdf", page=page, half=half,
            bbox=(0.0, float(i), 10.0, float(i) + 5), target=target, has_number=False,
            section="narrative", extraction_path="v1", prev=None, next=None)
            for i, (page, half, target) in enumerate(texts)]
        return dg.ExtractResult(lines, {}, {}, [{"page": 1}, {"page": 2}])

    def test_pool_text_layer_gates_pages_and_timeouts(self) -> None:
        result = self.extracted([(1, None, "abcdefghij"), (1, None, "klmnopqrst"),
                                 (2, "left", "abcdefghij"), (2, "right", "abcdefghij")])
        result.lines[1].gate = "language"
        dg.pool_text_layer(result, ["abcdefghij", "xxxxxxxxxx", None], 0.1)
        gates = [line.gate for line in result.lines]
        self.assertEqual(gates, [None, "language", "text_layer", "clean_ocr_timeout"])
        self.assertEqual(result.pages[0]["clean_cer"], {"page": 0.0})
        self.assertEqual(result.pages[1]["clean_cer"], {"left": 1.0})
        self.assertEqual(result.gates["text_layer_pages"], 1)
        self.assertEqual(result.gates["clean_ocr_timeout_lines"], 1)
        self.assertEqual(result.gates["kept_lines"], 1)
        with self.assertRaises(ValueError):
            dg.pool_text_layer(self.extracted([(1, None, "abc")]), [], 0.1)

    def test_sources_accepts_several_files(self) -> None:
        args = dg.parse_args(["extract", "--sources", "a.csv", "b.csv", "--pdf_dir", "x"])
        self.assertEqual(args.sources, [Path("a.csv"), Path("b.csv")])


class TestGenerateLine(unittest.TestCase):
    def test_variants_seeds_and_schema(self) -> None:
        line = {"base_id": "en_0123456789abcdef", "doc_id": "SYN_2024_EN", "company": "SYN",
                "year": "2024", "lang": "en", "split": "train", "filename": "x.pdf", "page": 2,
                "half": "left", "bbox": [1.0, 2.0, 3.0, 4.0], "target": "Target text here ok",
                "has_number": False, "section": "notes", "extraction_path": "spread_left",
                "prev": {"bbox": [1.0, 0.0, 3.0, 1.5], "text": "PDF text of the previous line"},
                "next": None}

        def fake_ocr(image: Image.Image, lang: str, timeout: float) -> dict:
            return {"text": "ocr", "words": [], "pixel_sha256": dg.pixel_sha256(image)}

        versions = {"tesseract": "5.3.4"}
        with mock.patch.object(dg, "render_clean", return_value=text_image()), \
                mock.patch.object(dg, "ocr_record", side_effect=fake_ocr), \
                mock.patch.object(dg, "ocr_versions", return_value=versions), \
                mock.patch.dict(dg.os.environ, {"DATAGEN_IMAGE_ID": "sha256:abc"}):
            rows, analysis = dg.generate_line((line, Path("."), 42, 30.0, None))
        self.assertEqual(rows[0]["versions"],
                         {"tesseract": "5.3.4", "docker_image_id": "sha256:abc"})
        preset = dg.v1_preset_for(line["base_id"])
        self.assertEqual([row["id"] for row in rows],
                         [f"en_0123456789abcdef_{preset}", "en_0123456789abcdef_rand"])
        self.assertEqual(rows[0]["seed"], bd.stable_seed(42, line["base_id"], preset))
        self.assertEqual(rows[0]["degradation"], {"preset": preset})
        self.assertEqual(rows[1]["variant"], "rand")
        page_params = dg.sample_rand_params(random.Random(dg.page_rand_seed(42, "SYN_2024_EN", 2,
                                                                           "left")))
        self.assertEqual(rows[1]["degradation"], page_params)
        self.assertEqual(rows[1]["prev"]["seed"],
                         bd.stable_seed(42, line["base_id"], "rand", "prev"))
        self.assertEqual(rows[1]["prev"]["source"], "ocr")
        self.assertIsNone(rows[1]["next"])
        self.assertEqual(analysis["prev_target"], "PDF text of the previous line")
        required = {"id", "lang", "split", "company", "doc_id", "year", "section", "page", "bbox",
                    "variant", "degradation", "seed", "has_number", "source", "target", "words",
                    "prev", "next", "versions", "pixel_sha256", "cluster_id", "decontam",
                    "extraction_path"}
        for row in rows:
            self.assertTrue(required <= set(row))
            self.assertNotIn("PDF text", json.dumps(row))
            self.assertIsNone(row["decontam"])


class TestGate0Command(unittest.TestCase):
    VERSIONS = {"tesseract": "5.3.4", "leptonica": "1.82.0"}

    @staticmethod
    def results(png_match: bool = True) -> dict[str, dict]:
        rows = {}
        for i, noise in enumerate(("light", "heavy")):
            record_id = f"vi_000000000000000{i}_{noise}"
            rows[record_id] = {"id": record_id, "split": "test", "lang": "vi", "noise": noise,
                               "base_id_match": True, "png_match": png_match,
                               "pixel_sha256": f"p{i}", "ocr_match": True,
                               "string_match": True, "data_equals_string": True}
        return rows

    def run_gate0(self, out_dir: Path, results: dict[str, dict]) -> tuple[int, dict]:
        args = argparse.Namespace(out_dir=out_dir, workers=1, seed=42)
        with mock.patch.object(dg, "run_frozen", return_value=results), \
                mock.patch.object(dg, "ocr_versions", return_value=self.VERSIONS), \
                mock.patch("builtins.print"):
            code = dg.command_gate0(args)
        return code, json.loads((out_dir / "gate0_report.json").read_text(encoding="utf-8"))

    def test_writes_pixel_hashes_after_png_match_then_compares(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            code, report = self.run_gate0(out, self.results())
            self.assertEqual(code, 0)
            self.assertEqual(report["pixel_hashes"], "written_after_png_match")
            self.assertEqual(report["summary"]["test_vi_light"]["pixel_match"], 1)
            self.assertEqual(len(read_jsonl(out / "frozen_pixel_sha256.jsonl")), 2)
            changed = self.results(png_match=False)
            code, report = self.run_gate0(out, changed)
            self.assertEqual((code, report["pixel_hashes"]), (0, "compared"))
            changed["vi_0000000000000001_heavy"]["pixel_sha256"] = "other"
            code, report = self.run_gate0(out, changed)
        self.assertEqual(code, 1)
        self.assertFalse(report["passed"])
        self.assertEqual(report["mismatches"]["pixel_match"], ["vi_0000000000000001_heavy"])
        self.assertEqual(report["summary"]["all"]["pixel_match"], 1)

    def test_png_mismatch_without_pixel_file_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, report = self.run_gate0(Path(tmp), self.results(png_match=False))
            self.assertFalse((Path(tmp) / "frozen_pixel_sha256.jsonl").exists())
        self.assertEqual((code, report["pixel_hashes"]), (1, "not_written"))

    def test_require_gate0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gate0_report.json"
            with mock.patch.object(dg, "ocr_versions", return_value=self.VERSIONS):
                with self.assertRaises(RuntimeError):
                    dg.require_gate0(path)
                path.write_text(json.dumps({"passed": True, "versions": self.VERSIONS}),
                                encoding="utf-8")
                dg.require_gate0(path)
                path.write_text(json.dumps({"passed": False, "versions": self.VERSIONS}),
                                encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    dg.require_gate0(path)
                other = dict(self.VERSIONS, tesseract="5.4.0")
                path.write_text(json.dumps({"passed": True, "versions": other}),
                                encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    dg.require_gate0(path)

    def test_images_dir_refuses_v1_paths(self) -> None:
        args = argparse.Namespace(images_dir=ROOT / "data" / "lines")
        with self.assertRaises(V1PathError):
            dg.run_frozen(args, False, False, {})


class TestWriter(unittest.TestCase):
    def test_jsonl_is_nfc_and_lf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "rows.jsonl"
            decomposed = unicodedata.normalize("NFD", "Đồng tiền")
            count = dg.write_jsonl(path, [{"source": decomposed, "words": [{"w": decomposed}]}])
            raw = path.read_bytes()
        self.assertEqual(count, 1)
        self.assertNotIn(b"\r", raw)
        row = json.loads(raw.decode("utf-8"))
        self.assertEqual(row["source"], "Đồng tiền")
        self.assertTrue(unicodedata.is_normalized("NFC", row["words"][0]["w"]))

    def test_refuses_v1_paths(self) -> None:
        with self.assertRaises(V1PathError):
            dg.write_jsonl(ROOT / "data" / "vi_test.jsonl", [])
        with self.assertRaises(V1PathError):
            dg.write_json(ROOT / "data" / "dataset.meta.json", {})


@unittest.skipUnless(v1_sources(), "cần 20 PDF test v1 trong FIN_OCRFIX_DATA/pdf_v1")
class TestV1Regression(unittest.TestCase):
    def test_extraction_stats_match_dataset_meta(self) -> None:
        meta = json.loads((ROOT / "data" / "dataset.meta.json").read_text(encoding="utf-8"))
        sources = v1_sources()
        with ProcessPoolExecutor(max_workers=min(10, len(sources))) as executor:
            stats = dict(executor.map(extract_stats, sources))
        self.assertEqual(set(stats), set(meta["extraction"]))
        for doc_id, expected in meta["extraction"].items():
            self.assertEqual(stats[doc_id], expected, doc_id)

    def test_candidates_equal_extract_candidates(self) -> None:
        source = next(row for row in v1_sources() if row["doc_id"] == "IMP_2024_BCTN_EN")
        expected, _ = bd.extract_candidates(source, dg.PDF_V1)
        result = dg.extract_document(source, dg.PDF_V1)
        self.assertEqual([(line.page, line.bbox, line.target) for line in result.lines],
                         [(c.page, c.bbox, c.target) for c in expected])

    def test_presets_reproduce_frozen_pixels(self) -> None:
        manifest = {row["id"]: row for row in read_jsonl(ROOT / "data" / "line_manifest.jsonl")}
        for record_id, expected in FROZEN_PIXEL_SHA256.items():
            base_id, noise = record_id.rsplit("_", 1)
            entry = manifest[record_id]
            clean = dg.render_clean(dg.PDF_V1 / entry["filename"], entry["page"], entry["bbox"])
            image = dg.degrade(clean, {"preset": noise}, bd.stable_seed(42, base_id, noise))
            self.assertEqual(dg.pixel_sha256(image), expected, record_id)
            v1 = bd.add_noise(clean, noise, bd.stable_seed(42, base_id, noise))
            self.assertEqual(image.tobytes(), v1.tobytes())

    def test_frozen_task_checks_base_id_and_saves_images(self) -> None:
        def fake_ocr(image: Image.Image, lang: str, timeout: float) -> dict:
            self.assertEqual(timeout, 90.0)
            return {"text": "", "words": [], "pixel_sha256": dg.pixel_sha256(image)}

        with tempfile.TemporaryDirectory() as images:
            tasks = dg.frozen_tasks(dg.PDF_V1, images_dir=Path(images), timeout=90.0)
            task = next(task for task in tasks if task[0]["base_id"] == "vi_57c8927f5bc0c189")
            with mock.patch.object(dg, "ocr_record", side_effect=fake_ocr):
                results = dg.frozen_task(task)
            self.assertEqual(len(tasks), 1600)
            self.assertEqual(sorted(path.name for path in Path(images).iterdir()),
                             sorted(f"{result['id']}.png" for result in results))
        for result in results:
            self.assertTrue(result["base_id_match"])
            self.assertEqual(result["pixel_sha256"], FROZEN_PIXEL_SHA256[result["id"]])
        broken = (dict(task[0], target=task[0]["target"] + "."), *task[1:4], None, task[5])
        with mock.patch.object(dg, "ocr_record", side_effect=fake_ocr):
            self.assertFalse(any(result["base_id_match"] for result in dg.frozen_task(broken)))


class TestEvalSetSidecars(unittest.TestCase):
    def test_eval_set_records_and_default_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            for lang in ("vi", "en"):
                (data / f"val_{lang}.jsonl").write_text(
                    json.dumps({"id": f"{lang}_0000000000000000_light", "lang": lang}) + "\n",
                    encoding="utf-8")
            records = dg.frozen_records(data, "val")
        self.assertEqual(list(records), ["val"])
        self.assertEqual([row["lang"] for row in records["val"]], ["vi", "en"])
        args = dg.parse_args(["sidecars", "--eval_set", "testB"])
        self.assertEqual(dg.frozen_inputs(args), (dg.DATA_ROOT, dg.DATA_V2, "testB"))
        self.assertIsNone(args.sources)
        args = dg.parse_args(["sidecars"])
        self.assertEqual(dg.frozen_inputs(args), (dg.PDF_V1, ROOT / "data", None))
        with self.assertRaises(SystemExit), mock.patch("sys.stderr", io.StringIO()):
            dg.parse_args(["gate0", "--eval_set", "val"])

    def test_sidecars_writes_set_prefixed_files(self) -> None:
        context = {"source": "x", "bbox": [0, 0, 1, 1], "seed": 1, "pixel_sha256": "q"}
        results = {}
        for lang in ("vi", "en"):
            for noise in ("light", "heavy"):
                record_id = f"{lang}_000000000000000{len(results)}_{noise}"
                results[record_id] = {
                    "id": record_id, "split": "val", "lang": lang, "noise": noise,
                    "ocr_match": lang == "vi", "png_match": True, "context_matched": True,
                    "pixel_sha256": "p", "words": [{"w": "a", "conf": 90.0, "box": [0, 0, 1, 1]}],
                    "context": {"prev": context, "next": None},
                    "context_targets": {"prev": "t", "next": None}}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            for lang in ("vi", "en"):
                rows = [{"id": key} for key, value in results.items() if value["lang"] == lang]
                (data / f"val_{lang}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            args = argparse.Namespace(eval_set="val", data_dir=data, pdf_dir=None, out_dir=data,
                                      workers=1, seed=42, ocr_timeout=120.0)
            with mock.patch.object(dg, "run_frozen", return_value=results), \
                    mock.patch.object(dg, "ocr_versions", return_value={}), \
                    mock.patch("builtins.print"):
                self.assertEqual(dg.command_sidecars(args), 0)
            features = read_jsonl(data / "val_ocr_features.jsonl")
            meta = json.loads((data / "val_sidecars_meta.json").read_text(encoding="utf-8"))
            names = sorted(path.name for path in data.iterdir())
        self.assertEqual([row["id"] for row in features], list(results))
        self.assertEqual([row["words"] is None for row in features], [False, False, True, True])
        self.assertEqual(meta["eval_set"], "val")
        self.assertEqual(meta["analysis_only"], ["val_context_targets.jsonl"])
        self.assertEqual(meta["coverage"]["val_en_light"]["ocr_match"], 0)
        self.assertEqual(meta["coverage"]["all"]["png_match"], 4)
        self.assertNotIn("sidecars_meta.json", names)
        self.assertEqual(sorted(meta["files_sha256"]), ["val_context.jsonl",
                                                        "val_context_targets.jsonl",
                                                        "val_ocr_features.jsonl"])
        self.assertEqual(meta["ocr_timeout"], 120.0)
        self.assertNotIn("test_context.jsonl", names)


if __name__ == "__main__":
    unittest.main()
