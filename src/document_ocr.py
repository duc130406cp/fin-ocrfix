"""Render uploaded documents and preserve OCR line coordinates on the rendered page."""

from __future__ import annotations

import base64
import io
import json
import math
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from PIL import Image, ImageOps

from metrics import normalize_text

MAX_DOCUMENT_BYTES = 20 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_PAGES = 200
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


def render_document(data: bytes, page: int = 1) -> DocumentPage:
    if len(data) > MAX_DOCUMENT_BYTES:
        raise DocumentError("Tài liệu lớn hơn 20 MB. Chọn tệp nhỏ hơn.", 413)
    if not data:
        raise DocumentError("Tệp tải lên rỗng.", 415)
    digest = sha256(data).hexdigest()
    if data.lstrip().startswith(b"%PDF-"):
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


def recognize_lines(
    page: DocumentPage, lang: str, region: dict[str, float] | None = None
) -> dict[str, Any]:
    import pytesseract

    image = page.image
    x0, y0, x1, y1 = 0, 0, image.width, image.height
    if region is not None:
        x0, y0 = math.floor(region["x"] * image.width), math.floor(region["y"] * image.height)
        x1 = min(image.width, math.ceil((region["x"] + region["width"]) * image.width))
        y1 = min(image.height, math.ceil((region["y"] + region["height"]) * image.height))
        if x1 - x0 < 3 or y1 - y0 < 3:
            raise DocumentError("Vùng chọn quá nhỏ để đọc chữ.")
    data = pytesseract.image_to_data(
        image.crop((x0, y0, x1, y1)),
        lang="vie" if lang == "vi" else "eng",
        config="--psm 6",
        timeout=30,
        output_type=pytesseract.Output.DICT,
    )
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for index, raw in enumerate(data["text"]):
        text = normalize_text(str(raw))
        if not text:
            continue
        key = tuple(data[field][index] for field in ("block_num", "par_num", "line_num"))
        groups.setdefault(key, []).append(
            {
                "text": text,
                "x": int(data["left"][index]) + x0,
                "y": int(data["top"][index]) + y0,
                "width": int(data["width"][index]),
                "height": int(data["height"][index]),
            }
        )
    lines = []
    for (block, paragraph, line), words in groups.items():
        left, top = min(w["x"] for w in words), min(w["y"] for w in words)
        right = max(w["x"] + w["width"] for w in words)
        bottom = max(w["y"] + w["height"] for w in words)
        lines.append(
            {
                "id": f"p{page.page}-b{block}-r{paragraph}-l{line}",
                "text": " ".join(w["text"] for w in words),
                "bbox": {"x": left, "y": top, "width": right - left, "height": bottom - top},
            }
        )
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
    }
