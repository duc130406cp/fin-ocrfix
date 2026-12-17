"""Render uploaded documents and preserve OCR line coordinates on the rendered page."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

from metrics import normalize_text
import ocr_engines

MAX_DOCUMENT_BYTES = 100 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PAGES = 500
MAX_PIXELS = 12_000_000


class DocumentError(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


@dataclass
class DocumentPage:
    image: Image.Image
    kind: str
    page: int
    page_count: int
    digest: str

    def preview(self, name: str) -> dict[str, Any]:
        buffer = io.BytesIO()
        self.image.save(buffer, format="PNG")
        return {
            "name": name,
            "kind": self.kind,
            "page": self.page,
            "page_count": self.page_count,
            "width": self.image.width,
            "height": self.image.height,
            "sha256": self.digest,
            "image_url": "data:image/png;base64,"
            + base64.b64encode(buffer.getvalue()).decode("ascii"),
        }


def is_pdf(data: bytes) -> bool:
    return b"%PDF-" in data[:1024]


def render_document(data: bytes, page: int = 1) -> DocumentPage:
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentError(f"Tài liệu lớn hơn {MAX_DOCUMENT_BYTES // 2**20} MB. Chọn tệp nhỏ hơn.", 413)
    if not data:
        raise DocumentError("Tệp tải lên rỗng.", 415)
    digest = sha256(data).hexdigest()
    if is_pdf(data):
        import pymupdf

        try:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                if document.needs_pass:
                    raise DocumentError("PDF được bảo vệ bằng mật khẩu. Chọn bản PDF đã mở khóa.")
                if not 1 <= document.page_count <= MAX_PAGES:
                    raise DocumentError(f"Tối đa {MAX_PAGES} trang mỗi PDF.", 413)
                if not 1 <= page <= document.page_count:
                    raise DocumentError("Trang được chọn không có trong tài liệu.")
                source = document[page - 1]
                width, height = source.rect.width, source.rect.height
                if width <= 0 or height <= 0:
                    raise DocumentError("Trang PDF không có kích thước hợp lệ.")
                scale = min(
                    200 / 72, 4000 / max(width, height), math.sqrt(MAX_PIXELS / (width * height))
                )
                pixmap = source.get_pixmap(
                    matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB, alpha=False
                )
                image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                return DocumentPage(image, "pdf", page, document.page_count, digest)
        except DocumentError:
            raise
        except (RuntimeError, ValueError) as exc:
            raise DocumentError("Không mở được PDF. Kiểm tra tệp còn nguyên vẹn.", 415) from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise DocumentError("Ảnh lớn hơn 8 MB. Cắt nhỏ hoặc nén ảnh.", 413)
    try:
        with Image.open(io.BytesIO(data)) as source:
            count = getattr(source, "n_frames", 1)
            if count > MAX_PAGES:
                raise DocumentError(f"Tối đa {MAX_PAGES} trang mỗi tài liệu.", 413)
            if not 1 <= page <= count:
                raise DocumentError("Trang được chọn không có trong tài liệu.")
            source.seek(page - 1)
            if source.width * source.height > MAX_PIXELS:
                raise DocumentError("Ảnh vượt 12 triệu pixel. Chọn ảnh có kích thước nhỏ hơn.", 413)
            image = ImageOps.exif_transpose(source)
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                image = Image.alpha_composite(background, rgba).convert("RGB")
            else:
                image = image.convert("RGB")
            return DocumentPage(image, "image", page, count, digest)
    except DocumentError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise DocumentError("Ảnh có kích thước quá lớn.", 413) from exc
    except (OSError, ValueError) as exc:
        raise DocumentError("Tệp không phải ảnh hoặc PDF đọc được.", 415) from exc


def parse_region(value: str | None) -> dict[str, float] | None:
    if value is None or value == "":
        return None
    try:
        region = json.loads(value)
        if not isinstance(region, dict) or set(region) != {"x", "y", "width", "height"}:
            raise ValueError
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in region.values()):
            raise ValueError
        x, y, width, height = (region[k] for k in ("x", "y", "width", "height"))
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > 1.000001
            or y + height > 1.000001
        ):
            raise ValueError
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise DocumentError("Vùng chọn không hợp lệ. Khoanh lại vùng nằm trong trang.") from exc
    return {key: float(region[key]) for key in ("x", "y", "width", "height")}


def bypass_reasons(text: str) -> list[str]:
    reasons = ["short_line"] if len(text.split()) < 5 else []
    if any(ch.isdigit() for ch in text) and re.fullmatch(r"[\dOoIl|SB\s.,:;'()%+−–\-/$€£¥₫]+", text):
        reasons.append("number_only")
    return reasons


def _preprocess(image: Image.Image, deskew: bool, denoise: bool,
                binarise: bool) -> tuple[Image.Image, float]:
    if not (deskew or denoise or binarise):
        return image, 0.0
    image = ImageOps.grayscale(image)
    if denoise:
        image = image.filter(ImageFilter.MedianFilter(3))
    angle = 0.0
    if deskew:
        import numpy as np

        sample = image.copy()
        sample.thumbnail((1000, 1000))

        def score(candidate: float) -> float:
            pixels = np.asarray(sample.rotate(candidate, fillcolor=255)) < 180
            return float(np.var(pixels.sum(axis=1)))

        candidates = [0.0, *(value / 2 for value in range(-10, 11) if value)]
        angle = max(candidates, key=score)
        image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    if binarise:
        image = ImageOps.autocontrast(image).point(lambda pixel: 255 if pixel >= 180 else 0)
    return image, angle


def _words(data: dict[str, Any], x0: int, y0: int) -> list[dict[str, Any]]:
    words = []
    for index, raw in enumerate(data["text"]):
        text = normalize_text(str(raw))
        if not text:
            continue
        try:
            confidence = float(data.get("conf", [None] * len(data["text"]))[index])
        except (TypeError, ValueError):
            confidence = None
        if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 100):
            confidence = None
        words.append({
            "text": text, "conf": confidence,
            "x": int(data["left"][index]) + x0, "y": int(data["top"][index]) + y0,
            "width": int(data["width"][index]), "height": int(data["height"][index]),
            "line_key": tuple(data[field][index] for field in ("block_num", "par_num", "line_num")),
        })
    return words


def _box(words: list[dict[str, Any]]) -> dict[str, int]:
    left, top = min(w["x"] for w in words), min(w["y"] for w in words)
    right = max(w["x"] + w["width"] for w in words)
    bottom = max(w["y"] + w["height"] for w in words)
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def _tesseract_lines(
    cropped: Image.Image, tess_lang: str, tess_config: str, two_pass: bool, padding: int
) -> list[tuple[str, dict[str, int], list[dict[str, Any]]]]:
    import pytesseract
    from demo import configure_tesseract

    with ocr_engines.TESSERACT_LOCK:
        configure_tesseract()

    def recognize(crop: Image.Image, psm: int) -> dict[str, Any]:
        return pytesseract.image_to_data(crop, lang=tess_lang, config=f"--psm {psm}" + tess_config,
                                        timeout=30, output_type=pytesseract.Output.DICT)

    groups: dict[tuple, list[dict[str, Any]]] = {}
    for word in _words(recognize(cropped, 6), 0, 0):
        groups.setdefault(word["line_key"], []).append(word)
    lines = []
    for (block, paragraph, line), words in groups.items():
        box = _box(words)
        if two_pass:
            left, top = max(0, box["x"] - padding), max(0, box["y"] - padding)
            right = min(cropped.width, box["x"] + box["width"] + padding)
            bottom = min(cropped.height, box["y"] + box["height"] + padding)
            words = _words(recognize(cropped.crop((left, top, right, bottom)), 7), left, top)
        for word in words:
            word.pop("line_key")
        lines.append((f"b{block}-r{paragraph}-l{line}", box, words))
    return lines


def _engine_lines(
    cropped: Image.Image, lang: str, engine: str
) -> list[tuple[str, dict[str, int], list[dict[str, Any]]]]:
    lines = []
    for index, row in enumerate(ocr_engines.merge_rows(ocr_engines.recognize(cropped, lang, engine))):
        words = []
        for raw in row:
            for word in ocr_engines.line_words(raw):
                text = normalize_text(word["text"])
                if text:
                    words.append({**word, "text": text})
        boxes = [dict(zip(("x", "y", "width", "height"), raw.box)) for raw in row]
        lines.append((f"l{index}", _box(boxes), words))
    return lines


def recognize_lines(
    page: DocumentPage, lang: str, region: dict[str, float] | None = None, *,
    engine: str = "tesseract", two_pass: bool = True, padding: int = 3, deskew: bool = False,
    denoise: bool = False, binarise: bool = False, tessdata_best: bool = False,
    tessdata_best_path: str | None = None, low_confidence: float = 60.0,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Dòng OCR của trang (hoặc vùng chọn) với hộp theo toạ độ trang."""
    image = page.image
    x0, y0, x1, y1 = 0, 0, image.width, image.height
    if region is not None:
        x0, y0 = math.floor(region["x"] * image.width), math.floor(region["y"] * image.height)
        x1 = min(image.width, math.ceil((region["x"] + region["width"]) * image.width))
        y1 = min(image.height, math.ceil((region["y"] + region["height"]) * image.height))
        if x1 - x0 < 3 or y1 - y0 < 3:
            raise DocumentError("Vùng chọn quá nhỏ để đọc chữ.")
    if (lang not in ("vi", "en") or engine not in ocr_engines.ENGINES or padding < 0
            or not 0 <= low_confidence <= 100):
        raise DocumentError("Tuỳ chọn OCR không hợp lệ.")
    tess_lang = "vie" if lang == "vi" else "eng"
    cropped, angle = _preprocess(image.crop((x0, y0, x1, y1)), deskew, denoise, binarise)

    def page_box(box: dict[str, int]) -> dict[str, int]:
        radians = math.radians(angle)
        cx, cy = cropped.width / 2, cropped.height / 2
        corners = []
        for x in (box["x"], box["x"] + box["width"]):
            for y in (box["y"], box["y"] + box["height"]):
                corners.append((cx + math.cos(radians) * (x - cx) - math.sin(radians) * (y - cy),
                                cy + math.sin(radians) * (x - cx) + math.cos(radians) * (y - cy)))
        left = max(x0, x0 + math.floor(min(x for x, _ in corners)))
        top = max(y0, y0 + math.floor(min(y for _, y in corners)))
        right = min(x1, x0 + math.ceil(max(x for x, _ in corners)))
        bottom = min(y1, y0 + math.ceil(max(y for _, y in corners)))
        return {"x": left, "y": top, "width": max(0, right - left), "height": max(0, bottom - top)}

    used, fallback, raw_lines = engine, None, None
    if engine != "tesseract":
        try:
            raw_lines = _engine_lines(cropped, lang, engine)
        except ocr_engines.EngineUnavailable as exc:
            if not allow_fallback:
                raise
            used, fallback = "tesseract", str(exc)
    if raw_lines is None:
        tess_config = ""
        if tessdata_best:
            directory = tessdata_best_path or os.environ.get("TESSDATA_BEST")
            if not directory or not (Path(directory) / f"{tess_lang}.traineddata").is_file():
                raise DocumentError("Chưa cấu hình tessdata_best cho ngôn ngữ được chọn.")
            if '"' in directory or "\n" in directory or "\r" in directory:
                raise DocumentError("Đường dẫn tessdata_best không hợp lệ.")
            tess_config = f' --tessdata-dir "{directory}" --oem 1'
        raw_lines = _tesseract_lines(cropped, tess_lang, tess_config, two_pass, padding)
    lines = []
    for key, box, words in raw_lines:
        text = " ".join(w["text"] for w in words)
        confidences = [w["conf"] for w in words if w["conf"] is not None]
        confidence = {"min": min(confidences) if confidences else None,
                      "mean": sum(confidences) / len(confidences) if confidences else None}
        reasons = bypass_reasons(text)
        offset = 0
        for word in words:
            word.update(page_box(word))
            word["span"] = {"start": offset, "end": offset + len(word["text"])}
            offset += len(word["text"]) + 1
        lines.append(
            {
                "id": f"p{page.page}-{key}",
                "text": text,
                "bbox": page_box(box), "words": words, "confidence": confidence,
                "bypass": bool(reasons), "bypass_reasons": reasons,
                "needs_review": (bool(reasons) or used != "tesseract") and (
                    len(confidences) != len(words) or not confidences or min(confidences) < low_confidence),
            }
        )
    version = None
    if used == "tesseract":
        import pytesseract

        try:
            version = str(pytesseract.get_tesseract_version())
        except (OSError, RuntimeError):
            version = None
    else:
        version = ocr_engines.engine_version(used, lang)
    return {
        "text": "\n".join(line["text"] for line in lines),
        "lines": len(lines),
        "line_boxes": lines,
        "page": page.page,
        "page_count": page.page_count,
        "lang": lang,
        "sha256": page.digest,
        "width": image.width,
        "height": image.height,
        "region": region,
        "tesseract_version": version if used == "tesseract" else None,
        "engine": used,
        "engine_version": version,
        "engine_fallback": fallback,
        "two_pass": two_pass,
        "preprocessing": {"deskew": deskew, "denoise": denoise, "binarise": binarise,
                          "deskew_angle": angle},
        "tessdata_best": tessdata_best and used == "tesseract",
    }
