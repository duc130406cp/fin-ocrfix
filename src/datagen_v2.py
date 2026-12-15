#!/usr/bin/env python3
"""v2 · Sinh dữ liệu: bộ trích dòng v2, nhiễu theo tham số, OCR kèm độ tin cậy, ngữ cảnh, JSONL.

Theo kế hoạch v2 mục 4.2–4.4 và 4.7. Chạy trong container docker/datagen.Dockerfile (Tesseract
5.3.4, leptonica 1.82.0, tessdata_fast 4.1.0-2, PyMuPDF 1.28.0, Pillow 12.2.0) với
PYTHONPATH=/repo/src, OMP_THREAD_LIMIT=1 và biến FIN_OCRFIX_DATA trỏ tới thư mục dữ liệu lớn.

Lệnh con:
- gate0: tái tạo 3.200 ảnh nhiễu của test/dev đã khóa, so hash ảnh và chuỗi OCR với file đã khóa.
- sidecars: ghi data/v2/{test,dev}_ocr_features.jsonl, data/v2/{test,dev}_context.jsonl và văn bản
  PDF của dòng lân cận (chỉ cho phân tích) vào data/v2/{test,dev}_context_targets.jsonl. Với
  --eval_set val hoặc testB, đọc data/v2/{set}_{vi,en}.jsonl, {set}_line_manifest.jsonl và
  sources_{set}.csv (PDF trong FIN_OCRFIX_DATA) do build_eval_v2 tạo, ghi {set}_ocr_features.jsonl,
  {set}_context.jsonl, {set}_context_targets.jsonl và {set}_sidecars_meta.json.
- extract: trích dòng train/val-train bằng các bộ lọc dòng của extract_candidates, hai cờ
  allow_bg_image và split_spreads, các cổng trang và cổng dòng.
- generate: sinh cặp OCR/đích từ kết quả extract: biến thể v1 (light hoặc heavy theo hash id dòng)
  và biến thể rand lấy tham số theo trang; chỉ chạy khi gate0_report.json đã qua với đúng phiên
  bản OCR hiện tại.
- calibrate: phân bố mật độ dấu và tỷ lệ chữ ngoài bảng chữ theo trang, để đặt ngưỡng cổng.

Không sửa src/build_dataset.py: render_line, add_noise, valid_target, normalize_text, stable_seed
được gọi lại nguyên trạng. Hash ảnh là hash pixel (mode, kích thước, tobytes), không phụ thuộc
zlib. Mọi file ghi ra ở dạng UTF-8, NFC, LF; file gọn nằm ở data/v2/, file lớn ở FIN_OCRFIX_DATA.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import os
import platform
import random
import re
import struct
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import PIL
import pymupdf
from PIL import Image, ImageFilter

import build_dataset as bd
from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
PDF_V1 = DATA_ROOT / "pdf_v1"
SEED = 42
SPLITS = ("test", "dev")
EVAL_SETS = ("val", "testB")
OCR_CONFIG = "--psm 7"
OCR_TIMEOUT = 30.0

MAX_DRAWINGS = 5000
SCAN_IMAGE_AREA = 0.8
HIDDEN_FONTS = ("glyphlessfont", "hiddenhorzocr", "hiddenvertocr")
HIDDEN_SPAN_FRACTION = 0.5
MIN_GATE_LETTERS = 200
# Mật độ dấu p01 = 0,079 trên 427 trang VI; tỷ lệ chữ ngoài bảng chữ tối đa 0,0025 trên 852 trang.
MIN_VI_DENSITY = 0.07
MAX_FOREIGN_RATIO = 0.02
MIN_FOREIGN_LETTERS_LINE = 2
# Ngưỡng chính thức là phân vị 99% CER ảnh sạch của trang val không có ảnh nền.
MAX_PAGE_CLEAN_CER = 0.10
SPREAD_ASPECT = 1.25
SPREAD_MAX_CROSSING = 0.02
CONTEXT_MAX_GAP = 1.5
CONTEXT_OVERLAP_TOLERANCE = 0.3

VI_DECORATED = frozenset(
    "ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ"
)
EN_STOP = frozenset(
    "the of and to in for is are on by with as at from that this be or which an was were has "
    "have its it not been will other our we such these their".split()
)
VI_STOP = frozenset(
    "và của các là cho theo được trong năm với này có không đã tại về từ những một đến khi như "
    "để hoặc bằng trên ngày tài chính công ty số đồng việc các những người thì".split()
)
SECTION_PATTERNS = (
    ("notes", re.compile(r"\bB\s?0[59][a-z]?\s?[-/]\s?(DN|TCTD|CTCK|HN|DNKLT|CTBH)", re.I)),
    ("statements", re.compile(r"\bB\s?0[1-4][a-z]?\s?[-/]\s?(DN|TCTD|CTCK|HN|DNKLT|CTBH)", re.I)),
    ("notes", re.compile(
        r"THUYẾT\s+MINH\s+(CÁC\s+)?BÁO\s+CÁO\s+TÀI\s+CHÍNH|NOTES\s+TO\s+THE\s+"
        r"(SEPARATE\s+|CONSOLIDATED\s+|INTERIM\s+)*FINANCIAL\s+STATEMENTS", re.I)),
    ("statements", re.compile(
        r"BẢNG\s+CÂN\s+ĐỐI\s+KẾ\s+TOÁN|BÁO\s+CÁO\s+KẾT\s+QUẢ\s+(HOẠT\s+ĐỘNG\s+)?KINH\s+DOANH|"
        r"BÁO\s+CÁO\s+LƯU\s+CHUYỂN\s+TIỀN\s+TỆ|BÁO\s+CÁO\s+(TÌNH\s+HÌNH\s+)?(THAY\s+ĐỔI|BIẾN\s+ĐỘNG)"
        r"\s+VỐN\s+CHỦ\s+SỞ\s+HỮU|BÁO\s+CÁO\s+KIỂM\s+TOÁN\s+ĐỘC\s+LẬP|BÁO\s+CÁO\s+CỦA\s+BAN\s+"
        r"(TỔNG\s+)?GIÁM\s+ĐỐC|BALANCE\s+SHEET|STATEMENT\s+OF\s+FINANCIAL\s+POSITION|"
        r"(INCOME|CASH\s+FLOWS?)\s+STATEMENT|STATEMENT\s+OF\s+(CASH\s+FLOWS|INCOME|"
        r"(COMPREHENSIVE\s+)?INCOME|CHANGES\s+IN\s+(OWNERS'?|SHAREHOLDERS'?)\s+EQUITY)|"
        r"INDEPENDENT\s+AUDITORS?'?\s+REPORT|REPORT\s+OF\s+THE\s+(BOARD\s+OF\s+(MANAGEMENT|"
        r"DIRECTORS|GENERAL\s+DIRECTORS)|GENERAL\s+DIRECTORATE|MANAGEMENT)", re.I)),
)
SECTION_HEAD_CHARS = 1500

RAND_RANGES = {
    "dpi": (90, 200),
    "blur": (0.0, 0.8),
    "jpeg_quality": (20, 90),
    "rotation_degrees": (-1.5, 1.5),
    "rotation_probability": 0.5,
    "salt_pepper_fraction": (0.002, 0.015),
    "salt_pepper_probability": 0.5,
    "gamma": (0.7, 1.4),
    "contrast": (0.7, 1.2),
    "morph_probability": 0.2,
    "morph_strength": 0.5,
}
V1_PRESETS = tuple(bd.NOISE_SETTINGS)
RAND_PRESET = "rand"


def pixel_sha256(image: Image.Image) -> str:
    """SHA-256 của mode, kích thước và pixel; giống nhau giữa các bản zlib/zlib-ng của PNG."""
    digest = hashlib.sha256()
    digest.update(image.mode.encode("ascii") + b"\0")
    digest.update(struct.pack(">II", image.width, image.height))
    digest.update(image.tobytes())
    return digest.hexdigest()


def png_sha256(image: Image.Image) -> str:
    """SHA-256 của file PNG như build_dataset ghi; chỉ so được trên cùng bản zlib."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def base_id_for(lang: str, doc_id: str, page: int, bbox: Iterable[float], target: str) -> str:
    """Id dòng gốc theo đúng công thức của build_dataset.process_candidate."""
    key = json.dumps([doc_id, page, tuple(bbox), target], ensure_ascii=False)
    return f"{lang}_{hashlib.sha256(key.encode()).hexdigest()[:16]}"


def v1_preset_for(base_id: str) -> str:
    """Biến thể 1 luân phiên light/heavy theo tính chẵn lẻ của SHA-256 id dòng."""
    return V1_PRESETS[int(hashlib.sha256(base_id.encode()).hexdigest(), 16) % 2]


def sample_rand_params(rng: random.Random) -> dict[str, Any]:
    """Tham số cấu hình rand cho một trang."""
    r = RAND_RANGES
    rotation = 0.0
    if rng.random() < r["rotation_probability"]:
        rotation = round(rng.uniform(*r["rotation_degrees"]), 3)
    salt_pepper = 0.0
    if rng.random() >= r["salt_pepper_probability"]:
        salt_pepper = round(rng.uniform(*r["salt_pepper_fraction"]), 5)
    morph = None
    if rng.random() < r["morph_probability"]:
        morph = rng.choice(("erode", "dilate"))
    return {
        "preset": RAND_PRESET,
        "dpi": rng.randint(*r["dpi"]),
        "blur": round(rng.uniform(*r["blur"]), 3),
        "jpeg_quality": rng.randint(*r["jpeg_quality"]),
        "rotation_degrees": rotation,
        "salt_pepper_fraction": salt_pepper,
        "gamma": round(rng.uniform(*r["gamma"]), 3),
        "contrast": round(rng.uniform(*r["contrast"]), 3),
        "morph": morph,
        "morph_strength": r["morph_strength"] if morph else 0.0,
    }


def page_rand_seed(seed: int, doc_id: str, page: int, half: str | None) -> int:
    return bd.stable_seed(seed, doc_id, str(page), half or "", RAND_PRESET)


def _tone_lut(gamma: float, contrast: float) -> list[int]:
    lut = []
    for value in range(256):
        level = (value / 255) ** gamma
        level = (level - 0.5) * contrast + 0.5
        lut.append(min(255, max(0, round(level * 255))))
    return lut * 3


def degrade(image: Image.Image, params: dict[str, Any], rng: int | random.Random) -> Image.Image:
    """Làm nhiễu ảnh dòng sạch 300 dpi theo tham số."""
    preset = params.get("preset")
    if preset in bd.NOISE_SETTINGS:
        if set(params) != {"preset"}:
            raise ValueError(f"Preset {preset} không nhận tham số khác: {sorted(params)}")
        seed = rng if isinstance(rng, int) else rng.getrandbits(64)
        return bd.add_noise(image, preset, seed)
    generator = rng if isinstance(rng, random.Random) else random.Random(rng)
    ratio = params["dpi"] / 300
    image = image.convert("RGB").resize(
        (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
        Image.Resampling.LANCZOS)
    if params.get("rotation_degrees"):
        image = image.rotate(params["rotation_degrees"], resample=Image.Resampling.BICUBIC,
                             expand=True, fillcolor="white")
    gamma, contrast = params.get("gamma", 1.0), params.get("contrast", 1.0)
    if gamma != 1.0 or contrast != 1.0:
        image = image.point(_tone_lut(gamma, contrast))
    if params.get("morph"):
        # Nét chữ tối trên nền sáng: MinFilter làm nét dày (dilate), MaxFilter làm nét mảnh.
        filtered = image.filter(ImageFilter.MinFilter(3) if params["morph"] == "dilate"
                                else ImageFilter.MaxFilter(3))
        image = Image.blend(image, filtered, params.get("morph_strength", 1.0))
    if params.get("blur"):
        image = image.filter(ImageFilter.GaussianBlur(params["blur"]))
    fraction = params.get("salt_pepper_fraction", 0.0)
    if fraction:
        pixels = image.load()
        for pos in generator.sample(range(image.width * image.height),
                                    round(image.width * image.height * fraction)):
            value = generator.choice((0, 255))
            pixels[pos % image.width, pos // image.width] = (value, value, value)
    compressed = io.BytesIO()
    image.save(compressed, format="JPEG", quality=params["jpeg_quality"])
    compressed.seek(0)
    with Image.open(compressed) as decoded:
        return decoded.copy()


@functools.lru_cache(maxsize=None)
def ocr_versions() -> dict[str, Any]:
    """Phiên bản Tesseract, leptonica, hash traineddata và các thư viện Python."""
    import pytesseract

    command = pytesseract.pytesseract.tesseract_cmd
    run = functools.partial(subprocess.run, capture_output=True, text=True, check=True)
    version = run([command, "--version"])
    text = version.stdout + version.stderr
    tesseract = re.search(r"tesseract\s+v?(\S+)", text)
    leptonica = re.search(r"leptonica-(\S+)", text)
    listing = run([command, "--list-langs"])
    tessdata = re.search(r'"([^"]+)"', listing.stdout + listing.stderr)
    traineddata = {}
    if tessdata:
        for lang in sorted(bd.LANGUAGES.values()):
            path = Path(tessdata.group(1)) / f"{lang}.traineddata"
            if path.is_file():
                traineddata[lang] = bd.file_sha256(path)
    return {
        "tesseract": tesseract.group(1) if tesseract else None,
        "leptonica": leptonica.group(1) if leptonica else None,
        "traineddata_sha256": traineddata,
        "ocr_config": OCR_CONFIG,
        "pytesseract": pytesseract.__version__,
        "pymupdf": pymupdf.VersionBind,
        "pillow": PIL.__version__,
        "python": platform.python_version(),
    }


def row_versions() -> dict[str, Any]:
    """Phiên bản ghi vào từng cặp: ocr_versions cùng id ảnh docker (biến DATAGEN_IMAGE_ID)."""
    return {**ocr_versions(), "docker_image_id": os.environ.get("DATAGEN_IMAGE_ID")}


def require_gate0(report_path: Path) -> None:
    """Kiểm tra điều kiện tái tạo dữ liệu với đúng phiên bản OCR hiện tại."""
    if not report_path.is_file():
        raise RuntimeError(f"Chưa có {report_path}; chạy gate0 trong container trước.")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("passed"):
        raise RuntimeError(f"{report_path}: gate0 chưa qua.")
    current = ocr_versions()
    if report.get("versions") != current:
        raise RuntimeError(f"{report_path}: gate0 chạy với phiên bản khác: "
                           f"{report.get('versions')} != {current}")


def ocr_image(image: Image.Image, lang: str, timeout: float = OCR_TIMEOUT) -> dict[str, Any]:
    """Một lần image_to_data --psm 7: chuỗi (nối các từ, trùng image_to_string), từ, độ tin cậy, hộp."""
    import pytesseract

    data = pytesseract.image_to_data(image, lang=bd.LANGUAGES[lang], config=OCR_CONFIG,
                                     timeout=timeout, output_type=pytesseract.Output.DICT)
    words = []
    for i, word in enumerate(data["text"]):
        word = str(word)
        conf = float(data["conf"][i])
        if not word.strip() or conf < 0:
            continue
        left, top = int(data["left"][i]), int(data["top"][i])
        words.append({"w": word, "conf": round(conf, 2),
                      "box": [left, top, left + int(data["width"][i]),
                              top + int(data["height"][i])]})
    return {"text": bd.normalize_text(" ".join(w["w"] for w in words)), "words": words}


def ocr_record(image: Image.Image, lang: str, timeout: float = OCR_TIMEOUT) -> dict[str, Any]:
    """OCR kèm hash pixel của đúng ảnh đã OCR."""
    result = ocr_image(image, lang, timeout)
    result["pixel_sha256"] = pixel_sha256(image)
    return result


def cer(prediction: str, target: str) -> float:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(prediction, target) / max(1, len(target))


def letter_profile(text: str) -> dict[str, float]:
    """Số chữ cái, tỷ lệ chữ có dấu tiếng Việt và tỷ lệ chữ ngoài bảng chữ tiếng Việt/ASCII."""
    letters = [char for char in unicodedata.normalize("NFC", text).casefold() if char.isalpha()]
    decorated = sum(char in VI_DECORATED for char in letters)
    foreign = sum(1 for char in letters if not char.isascii() and char not in VI_DECORATED)
    count = len(letters)
    return {"letters": count, "vi_density": decorated / count if count else 0.0,
            "foreign_ratio": foreign / count if count else 0.0}


def line_language(text: str) -> str:
    """Ngôn ngữ của một dòng: 'vi', 'en' hoặc 'unk' (tên riêng, số, quá ít tín hiệu)."""
    profile = letter_profile(text)
    if not profile["letters"]:
        return "unk"
    tokens = re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text).casefold())
    en_hits = sum(token in EN_STOP for token in tokens)
    vi_hits = sum(token in VI_STOP for token in tokens)
    if profile["vi_density"] >= 0.10 or vi_hits > en_hits:
        return "vi"
    if en_hits:
        return "en"
    return "vi" if profile["vi_density"] > 0 else "unk"


def has_format_chars(text: str) -> bool:
    """Ký tự định dạng ẩn (Cf) hoặc vùng riêng (Co); valid_target của v1 để lọt Cf."""
    return any(unicodedata.category(char) in {"Cf", "Co"} for char in text)


def foreign_line(text: str, max_ratio: float = MAX_FOREIGN_RATIO) -> bool:
    """Dòng có từ hai chữ ngoài bảng chữ tiếng Việt/ASCII trở lên và vượt tỷ lệ cho phép."""
    profile = letter_profile(text)
    foreign = round(profile["foreign_ratio"] * profile["letters"])
    return foreign >= MIN_FOREIGN_LETTERS_LINE and profile["foreign_ratio"] > max_ratio


def page_section(text: str, previous: str | None) -> tuple[str, str]:
    """Nhãn phần của trang: notes (thuyết minh), statements (các báo cáo chính, báo cáo kiểm toán,
    báo cáo của Ban Giám đốc) hoặc narrative (tường thuật). Trả về (nhãn, dấu hiệu)."""
    head = unicodedata.normalize("NFC", text[:SECTION_HEAD_CHARS])
    for section, pattern in SECTION_PATTERNS:
        if pattern.search(head):
            return section, "marker"
    if previous == "notes":
        return "notes", "inherited"
    return "narrative", "default"


def has_scan_image(page: pymupdf.Page) -> bool:
    """Điều kiện trang scan của extract_candidates: một ảnh phủ hơn 80% trang."""
    return any(pymupdf.Rect(info["bbox"]).get_area() > page.rect.get_area() * SCAN_IMAGE_AREA
               for info in page.get_image_info())


def span_profile(blocks: list[dict]) -> dict[str, Any]:
    """Tỷ lệ span ẩn (alpha 0 hoặc font lớp OCR) và văn bản hiển thị của trang."""
    spans = hidden = 0
    hidden_font = False
    visible = []
    for block in blocks:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                if not span["text"].strip():
                    continue
                spans += 1
                font_hidden = any(name in span["font"].casefold() for name in HIDDEN_FONTS)
                hidden_font = hidden_font or font_hidden
                if span.get("alpha", 255) == 0 or font_hidden:
                    hidden += 1
                else:
                    visible.append(span["text"])
            visible.append("\n")
    return {"spans": spans, "hidden_fraction": hidden / spans if spans else 0.0,
            "hidden_font": hidden_font, "visible_text": "".join(visible)}


def line_text(line: dict) -> str:
    return bd.normalize_text("".join(span["text"] for span in line["spans"]))


def find_neighbours(index: int, lines: list[dict]) -> dict[str, dict | None]:
    """Dòng trên và dòng dưới theo hình học: chồng lấn theo chiều ngang, khoảng cách tới dòng hiện
    tại không quá 1,5 lần chiều cao dòng hiện tại; không có thì None."""
    x0, y0, x1, y1 = lines[index]["bbox"]
    height = y1 - y0
    center = (y0 + y1) / 2
    best: dict[str, tuple] = {}
    for j, other in enumerate(lines):
        if j == index or tuple(other.get("dir", (1.0, 0.0))) != (1.0, 0.0):
            continue
        ox0, oy0, ox1, oy1 = other["bbox"]
        overlap = min(x1, ox1) - max(x0, ox0)
        if overlap <= 0:
            continue
        other_center = (oy0 + oy1) / 2
        if other_center < center and oy1 <= y0 + CONTEXT_OVERLAP_TOLERANCE * height:
            side, gap = "prev", y0 - oy1
        elif other_center > center and oy0 >= y1 - CONTEXT_OVERLAP_TOLERANCE * height:
            side, gap = "next", oy0 - y1
        else:
            continue
        key = (gap, -overlap, ox0, j)
        if side not in best or key < best[side][0]:
            best[side] = (key, other)
    result: dict[str, dict | None] = {"prev": None, "next": None}
    for side, (key, other) in best.items():
        if key[0] <= CONTEXT_MAX_GAP * height:
            result[side] = {"bbox": [float(v) for v in other["bbox"]], "text": line_text(other)}
    return result


def spread_regions(page: pymupdf.Page, lines: list[dict]) -> tuple[list, list[dict]] | None:
    """Tách trang hai mặt theo đường giữa nếu trang nằm ngang, có chữ ở hai nửa và gần như không
    có dòng nào vắt qua đường giữa. Trả về ([(nửa, vùng, dòng)], dòng vắt qua) hoặc None."""
    rect = page.rect
    if rect.width <= rect.height * SPREAD_ASPECT:
        return None
    middle = rect.x0 + rect.width / 2
    tolerance = rect.width * 0.002
    left, right, crossing = [], [], []
    for line in lines:
        lx0, _, lx1, _ = line["bbox"]
        if lx0 < middle - tolerance and lx1 > middle + tolerance:
            crossing.append(line)
        elif (lx0 + lx1) / 2 < middle:
            left.append(line)
        else:
            right.append(line)
    if not left or not right or len(crossing) > SPREAD_MAX_CROSSING * len(lines):
        return None
    regions = [("left", pymupdf.Rect(rect.x0, rect.y0, middle, rect.y1), left),
               ("right", pymupdf.Rect(middle, rect.y0, rect.x1, rect.y1), right)]
    return regions, crossing


@dataclass
class ExtractedLine:
    base_id: str
    doc_id: str
    company: str
    year: str
    lang: str
    split: str
    filename: str
    page: int
    half: str | None
    bbox: tuple[float, float, float, float]
    target: str
    has_number: bool
    section: str
    extraction_path: str
    prev: dict | None
    next: dict | None
    gate: str | None = None
    clean_ocr: str | None = None
    clean_cer: float | None = None

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        row["bbox"] = list(self.bbox)
        return row


@dataclass
class ExtractResult:
    lines: list[ExtractedLine]
    stats: dict[str, int]
    gates: dict[str, int]
    pages: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ExtractConfig:
    allow_bg_image: bool = False
    split_spreads: bool = False
    max_drawings: int | None = MAX_DRAWINGS
    min_vi_density: float = MIN_VI_DENSITY
    max_foreign_ratio: float = MAX_FOREIGN_RATIO
    min_gate_letters: int = MIN_GATE_LETTERS


def source_company(source: dict[str, str]) -> str:
    return (source.get("ticker") or source["doc_id"].split("_")[0]).strip()


def extract_document(source: dict[str, str], pdf_dir: Path,
                     config: ExtractConfig = ExtractConfig()) -> ExtractResult:
    """Trích dòng PDF và gắn lý do loại theo các cổng trang và dòng."""
    stats: Counter[str] = Counter()
    gates: Counter[str] = Counter()
    pending: list[ExtractedLine] = []
    pages: list[dict[str, Any]] = []
    page_gate: dict[tuple[int, str | None], str | None] = {}
    lang = source["lang"]
    previous_section: str | None = None
    with pymupdf.open(pdf_dir / source["filename"]) as doc:
        start = int(source.get("page_start") or 1)
        end = int(source.get("page_end") or len(doc))
        if not 1 <= start <= end <= len(doc):
            raise ValueError(f"Khoảng trang không hợp lệ: {source['doc_id']} {start}–{end}")
        for page_no in range(start, end + 1):
            page = doc[page_no - 1]
            stats["pages"] += 1
            info: dict[str, Any] = {"page": page_no}
            pages.append(info)
            if page.rotation:
                stats["rotated_pages_skipped"] += 1
                info["skipped"] = "rotated"
                continue
            background = has_scan_image(page)
            if background and not config.allow_bg_image:
                stats["scan_pages_skipped"] += 1
                info["skipped"] = "scan"
                continue
            blocks = page.get_text("dict")["blocks"]
            lines = [line for block in blocks if block["type"] == 0
                     for line in block["lines"] if line_text(line)]
            if not lines:
                stats["no_text_pages"] += 1
                info["skipped"] = "no_text"
                continue
            if config.max_drawings is not None:
                drawings = len(page.get_cdrawings())
                info["drawings"] = drawings
                if drawings > config.max_drawings:
                    gates["vector_heavy_pages_skipped"] += 1
                    info["skipped"] = "vector_heavy"
                    continue
            profile = span_profile(blocks)
            letters = letter_profile(profile["visible_text"])
            section, marker = page_section(page.get_text(), previous_section)
            previous_section = section
            reason = None
            if profile["hidden_font"] or profile["hidden_fraction"] > HIDDEN_SPAN_FRACTION:
                reason = "hidden_ocr"
            elif letters["letters"] >= config.min_gate_letters:
                if letters["foreign_ratio"] > config.max_foreign_ratio:
                    reason = "foreign_letters"
                elif lang == "vi" and letters["vi_density"] < config.min_vi_density:
                    reason = "low_vi_density"
            if reason:
                gates[f"{reason}_pages"] += 1
            if background:
                gates["bg_image_pages_kept"] += 1
            info.update({
                "section": section, "section_marker": marker, "bg_image": background,
                "hidden_fraction": round(profile["hidden_fraction"], 4),
                "hidden_font": profile["hidden_font"], "letters": letters["letters"],
                "vi_density": round(letters["vi_density"], 4),
                "foreign_ratio": round(letters["foreign_ratio"], 4), "gate": reason,
            })
            regions = [(None, None, lines)]
            if config.split_spreads:
                split = spread_regions(page, lines)
                if split:
                    regions, crossing = split
                    gates["spread_pages_split"] += 1
                    gates["spread_crossing_lines"] += len(crossing)
                    info["spread"] = True
            for half, clip, region in regions:
                page_gate[(page_no, half)] = reason
                finder = (page.find_tables(strategy="lines_strict") if clip is None
                          else page.find_tables(clip=clip, strategy="lines_strict"))
                tables = [table.bbox for table in finder.tables if table.col_count >= 2]
                path = "+".join(part for part in (
                    "bg_image" if background else "", f"spread_{half}" if half else "") if part)
                for index, line in enumerate(region):
                    stats["raw_lines"] += 1
                    bbox = tuple(line["bbox"])
                    text = line_text(line)
                    if not bd.valid_target(text):
                        stats["invalid_text"] += 1
                        continue
                    if bbox[1] < page.rect.height * 0.06 or bbox[3] > page.rect.height * 0.94:
                        stats["page_margin"] += 1
                        continue
                    if tuple(line["dir"]) != (1.0, 0.0):
                        stats["non_horizontal"] += 1
                        continue
                    center_y = (bbox[1] + bbox[3]) / 2
                    same_row = any(
                        other is not line
                        and abs((other["bbox"][1] + other["bbox"][3]) / 2 - center_y)
                        < min(bbox[3] - bbox[1], other["bbox"][3] - other["bbox"][1]) * 0.35
                        and (other["bbox"][2] < bbox[0] or other["bbox"][0] > bbox[2])
                        for other in region
                    )
                    spans = line["spans"]
                    large_gap = any(right["bbox"][0] - left["bbox"][2] > max(16, left["size"] * 1.8)
                                    for left, right in zip(spans, spans[1:]))
                    if (same_row or large_gap
                            or any(bd.intersects(bbox, table) for table in tables)):
                        stats["table_or_columns"] += 1
                        continue
                    neighbours = find_neighbours(index, region)
                    pending.append(ExtractedLine(
                        base_id=base_id_for(lang, source["doc_id"], page_no, bbox, text),
                        doc_id=source["doc_id"], company=source_company(source),
                        year=str(source.get("year", "")), lang=lang,
                        split=(source.get("split") or "train").strip(),
                        filename=source["filename"], page=page_no, half=half, bbox=bbox,
                        target=text, has_number=bool(re.search(r"\d", text)), section=section,
                        extraction_path=path or "v1", prev=neighbours["prev"],
                        next=neighbours["next"]))
    counts = Counter(line.target for line in pending)
    seen = set()
    unique = []
    for line in pending:
        if counts[line.target] >= 3 or line.target in seen:
            stats["repeated_lines"] += 1
            continue
        seen.add(line.target)
        unique.append(line)
    stats["candidates"] = len(unique)
    for line in unique:
        reason = page_gate.get((line.page, line.half))
        if reason:
            line.gate = reason
        elif has_format_chars(line.target):
            line.gate = "format_chars"
        elif foreign_line(line.target, config.max_foreign_ratio):
            line.gate = "foreign_letters"
        elif line_language(line.target) not in {lang, "unk"}:
            line.gate = "language"
        if line.gate:
            gates[f"{line.gate}_lines"] += 1
    gates["kept_lines"] = sum(line.gate is None for line in unique)
    return ExtractResult(unique, dict(stats), dict(gates), pages)


def render_clean(pdf_path: Path, page: int, bbox: Iterable[float]) -> Image.Image:
    """Ảnh sạch 300 dpi; mở tài liệu mới mỗi lần vì dùng lại Document làm lệch pixel ±1."""
    with pymupdf.open(pdf_path) as doc:
        return bd.render_line(doc[page - 1], tuple(bbox))


def clean_ocr_text(pdf_path: Path, page: int, bbox: Iterable[float], lang: str,
                   timeout: float = OCR_TIMEOUT) -> str | None:
    """OCR ảnh sạch của một dòng; None nếu Tesseract quá thời gian."""
    image = render_clean(pdf_path, page, bbox)
    try:
        return ocr_image(image, lang, timeout)["text"]
    except RuntimeError as error:
        if "timeout" not in str(error).casefold():
            raise
        return None


def clean_ocr_chunk(task: tuple) -> list[str | None]:
    """Tác vụ của pool: OCR ảnh sạch cho một nhóm dòng (pdf, trang, hộp, ngôn ngữ). Bộ nhớ đệm của
    MuPDF được dọn sau mỗi nhóm để tiến trình không giữ ảnh nền đã giải mã."""
    items, timeout = task
    texts = [clean_ocr_text(Path(pdf), page, bbox, lang, timeout)
             for pdf, page, bbox, lang in items]
    pymupdf.TOOLS.store_shrink(100)
    return texts


def text_layer_items(result: ExtractResult, pdf_dir: Path) -> list[tuple]:
    """Các dòng cần OCR ảnh sạch cho cổng lệch lớp văn bản, theo thứ tự trong result.lines."""
    return [(str(pdf_dir / line.filename), line.page, tuple(line.bbox), line.lang)
            for line in result.lines if line.gate is None]


def pool_text_layer(result: ExtractResult, texts: list[str | None], max_page_cer: float) -> None:
    """Ghi OCR ảnh sạch vào dòng, gộp CER theo trang và loại trang vượt ngưỡng."""
    open_lines = [line for line in result.lines if line.gate is None]
    if len(open_lines) != len(texts):
        raise ValueError(f"{len(texts)} chuỗi OCR cho {len(open_lines)} dòng")
    groups: dict[tuple[int, str | None], list[ExtractedLine]] = defaultdict(list)
    for line, text in zip(open_lines, texts):
        if text is None:
            line.gate = "clean_ocr_timeout"
            result.gates["clean_ocr_timeout_lines"] = (
                result.gates.get("clean_ocr_timeout_lines", 0) + 1)
            continue
        line.clean_ocr = text
        line.clean_cer = round(cer(text, line.target), 6)
        groups[(line.page, line.half)].append(line)
    by_page = {info["page"]: info for info in result.pages}
    for (page, half), lines in groups.items():
        edits = sum(cer(line.clean_ocr or "", line.target) * len(line.target) for line in lines)
        pooled = edits / max(1, sum(len(line.target) for line in lines))
        by_page[page].setdefault("clean_cer", {})[half or "page"] = round(pooled, 6)
        if pooled > max_page_cer:
            result.gates["text_layer_pages"] = result.gates.get("text_layer_pages", 0) + 1
            for line in lines:
                line.gate = "text_layer"
            result.gates["text_layer_lines"] = result.gates.get("text_layer_lines", 0) + len(lines)
    result.gates["kept_lines"] = sum(line.gate is None for line in result.lines)


def apply_text_layer_gate(result: ExtractResult, pdf_dir: Path, max_page_cer: float,
                          timeout: float = OCR_TIMEOUT) -> None:
    """Cổng lệch lớp văn bản: OCR ảnh sạch của từng dòng còn giữ, CER gộp theo trang (hoặc nửa
    trang); trang vượt ngưỡng bị loại. CER từng dòng được ghi lại để hiệu chỉnh ngưỡng."""
    pool_text_layer(result, clean_ocr_chunk((text_layer_items(result, pdf_dir), timeout)),
                    max_page_cer)


def nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        return {nfc(key): nfc(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [nfc(item) for item in value]
    return value


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Ghi JSONL NFC, LF qua file tạm rồi đổi tên; chặn mọi đích của v1."""
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(nfc(row), ensure_ascii=False) + "\n")
            count += 1
    temporary.replace(path)
    return count


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(nfc(payload), ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def pair_row(line: dict, preset: str, params: dict, seed: int, ocr: dict,
             context: dict[str, dict | None]) -> dict[str, Any]:
    """Bản ghi JSONL của một cặp OCR và đích, kèm đặc trưng và ngữ cảnh."""
    return {
        "id": f"{line['base_id']}_{preset}", "base_id": line["base_id"], "lang": line["lang"],
        "split": line["split"], "company": line["company"], "doc_id": line["doc_id"],
        "year": line["year"], "section": line["section"], "page": line["page"],
        "half": line.get("half"), "bbox": list(line["bbox"]),
        "extraction_path": line["extraction_path"],
        "variant": "rand" if preset == RAND_PRESET else "v1", "degradation": params,
        "seed": seed, "has_number": line["has_number"], "source": ocr["text"],
        "target": line["target"], "words": ocr["words"], "prev": context.get("prev"),
        "next": context.get("next"), "versions": row_versions(),
        "pixel_sha256": ocr["pixel_sha256"], "cluster_id": line.get("cluster_id"),
        "decontam": line.get("decontam"),
    }


def generate_line(task: tuple) -> tuple[list[dict], dict]:
    """Sinh hai biến thể của một dòng gốc kèm OCR của dòng lân cận ở cùng mức nhiễu."""
    line, pdf_dir, seed, timeout, images_dir = task
    pdf_path = Path(pdf_dir) / line["filename"]
    base_id = line["base_id"]
    clean = render_clean(pdf_path, line["page"], line["bbox"])
    neighbours = {side: render_clean(pdf_path, line["page"], line[side]["bbox"])
                  for side in ("prev", "next") if line.get(side)}
    preset = v1_preset_for(base_id)
    page_rng = random.Random(page_rand_seed(seed, line["doc_id"], line["page"], line.get("half")))
    variants = [(preset, {"preset": preset}), (RAND_PRESET, sample_rand_params(page_rng))]
    rows = []
    for name, params in variants:
        line_seed = bd.stable_seed(seed, base_id, name)
        image = degrade(clean, params, line_seed)
        if images_dir:
            image.save(Path(images_dir) / f"{base_id}_{name}.png")
        ocr = ocr_record(image, line["lang"], timeout)
        context: dict[str, dict | None] = {"prev": None, "next": None}
        for side, neighbour in neighbours.items():
            side_seed = bd.stable_seed(seed, base_id, name, side)
            side_ocr = ocr_record(degrade(neighbour, params, side_seed), line["lang"], timeout)
            context[side] = {"source": side_ocr["text"], "bbox": line[side]["bbox"],
                             "seed": side_seed, "pixel_sha256": side_ocr["pixel_sha256"]}
        rows.append(pair_row(line, name, params, line_seed, ocr, context))
    analysis = {"base_id": base_id, "doc_id": line["doc_id"],
                "prev_target": (line.get("prev") or {}).get("text"),
                "next_target": (line.get("next") or {}).get("text")}
    # Dọn cache MuPDF sau mỗi dòng để các tiến trình không giữ ảnh đã giải mã tới giới hạn bộ nhớ.
    pymupdf.TOOLS.store_shrink(100)
    return rows, analysis


def frozen_records(data_dir: Path = ROOT / "data",
                   eval_set: str | None = None) -> dict[str, list[dict]]:
    """Bản ghi theo split, giữ thứ tự file (vi trước en)."""
    if eval_set:
        return {eval_set: [row for lang in bd.LANGUAGES
                           for row in read_jsonl(data_dir / f"{eval_set}_{lang}.jsonl")]}
    return {split: [row for lang in bd.LANGUAGES
                    for row in read_jsonl(data_dir / f"{lang}_{split}.jsonl")]
            for split in SPLITS}


def frozen_tasks(pdf_dir: Path, data_dir: Path = ROOT / "data", seed: int = SEED,
                 with_context: bool = False, check_string: bool = False,
                 sources_path: Path | None = None, images_dir: Path | None = None,
                 eval_set: str | None = None, timeout: float = OCR_TIMEOUT) -> list[tuple]:
    """Một tác vụ cho mỗi dòng gốc đã khóa: hai mức nhiễu dùng chung một ảnh sạch như v1."""
    manifest_name = f"{eval_set}_line_manifest.jsonl" if eval_set else "line_manifest.jsonl"
    default_sources = f"sources_{eval_set}.csv" if eval_set else "sources.csv"
    manifest = {row["id"]: row for row in read_jsonl(data_dir / manifest_name)}
    sources = {row["filename"]: row for row in
               bd.load_sources(sources_path or data_dir / default_sources, pdf_dir)}
    grouped: dict[str, dict] = {}
    for split, rows in frozen_records(data_dir, eval_set).items():
        for row in rows:
            entry = manifest[row["id"]]
            base_id = row["id"].rsplit("_", 1)[0]
            if entry["filename"] not in sources:
                raise ValueError(f"{row['id']}: PDF không có trong sources.csv")
            item = grouped.setdefault(base_id, {
                "base_id": base_id, "lang": row["lang"], "doc_id": row["doc_id"],
                "pdf": str(pdf_dir / entry["filename"]),
                "page": entry["page"], "bbox": entry["bbox"], "target": row["target"],
                "split": split, "records": {}})
            item["records"][row["noise"]] = {"id": row["id"], "source": row["source"],
                                             "png_sha256": entry["ocr_image_sha256"]}
    images = str(images_dir) if images_dir else None
    return [(item, seed, with_context, check_string, images, timeout)
            for item in grouped.values()]


def frozen_task(task: tuple) -> list[dict]:
    """Tái tạo ảnh nhiễu của một dòng gốc đã khóa, OCR lại; tùy chọn OCR dòng lân cận."""
    import pytesseract

    item, seed, with_context, check_string, images_dir, timeout = task
    base_id, lang = item["base_id"], item["lang"]
    base_id_match = base_id == base_id_for(lang, item["doc_id"], item["page"], item["bbox"],
                                           item["target"])
    with pymupdf.open(item["pdf"]) as doc:
        page = doc[item["page"] - 1]
        clean = bd.render_line(page, tuple(item["bbox"]))
        neighbours: dict[str, dict | None] = {"prev": None, "next": None}
        matched = None
        if with_context:
            lines = [line for block in page.get_text("dict")["blocks"] if block["type"] == 0
                     for line in block["lines"] if line_text(line)]
            matches = [i for i, line in enumerate(lines)
                       if list(line["bbox"]) == list(item["bbox"])]
            matched = len(matches) == 1
            if matched:
                neighbours = find_neighbours(matches[0], lines)
    neighbour_images = {side: render_clean(Path(item["pdf"]), item["page"], value["bbox"])
                        for side, value in neighbours.items() if value}
    results = []
    for noise, record in sorted(item["records"].items()):
        image = degrade(clean, {"preset": noise}, bd.stable_seed(seed, base_id, noise))
        if images_dir:
            image.save(Path(images_dir) / f"{record['id']}.png")
        ocr = ocr_record(image, lang, timeout)
        result = {"id": record["id"], "split": item["split"], "lang": lang, "noise": noise,
                  "base_id_match": base_id_match,
                  "png_match": png_sha256(image) == record["png_sha256"],
                  "pixel_sha256": ocr["pixel_sha256"], "ocr": ocr["text"],
                  "ocr_match": ocr["text"] == record["source"], "words": ocr["words"]}
        if check_string:
            string = bd.normalize_text(pytesseract.image_to_string(
                image, lang=bd.LANGUAGES[lang], config=OCR_CONFIG, timeout=timeout))
            result["string_match"] = string == record["source"]
            result["data_equals_string"] = string == ocr["text"]
        if with_context:
            result["context_matched"] = matched
            context: dict[str, dict | None] = {"prev": None, "next": None}
            targets: dict[str, str | None] = {"prev": None, "next": None}
            for side, neighbour in neighbour_images.items():
                side_seed = bd.stable_seed(seed, base_id, noise, side)
                side_ocr = ocr_record(degrade(neighbour, {"preset": noise}, side_seed), lang,
                                      timeout)
                context[side] = {"source": side_ocr["text"], "bbox": neighbours[side]["bbox"],
                                 "seed": side_seed, "pixel_sha256": side_ocr["pixel_sha256"]}
                targets[side] = neighbours[side]["text"]
            result["context"] = context
            result["context_targets"] = targets
        results.append(result)
    return results


def run_pool(function: Callable, tasks: list, workers: int,
             chunksize: int = 4) -> Iterator:
    if workers <= 1:
        yield from map(function, tasks)
        return
    with ProcessPoolExecutor(max_workers=workers) as executor:
        yield from executor.map(function, tasks, chunksize=chunksize)


def environment() -> dict[str, Any]:
    """Ảnh docker (tên và digest do lệnh docker run truyền qua biến môi trường) và hệ điều hành."""
    os_release = Path("/etc/os-release")
    pretty = None
    if os_release.is_file():
        match = re.search(r'^PRETTY_NAME="?([^"\n]*)', os_release.read_text(encoding="utf-8"), re.M)
        pretty = match.group(1) if match else None
    return {
        "docker_image": os.environ.get("DATAGEN_IMAGE"),
        "docker_image_id": os.environ.get("DATAGEN_IMAGE_ID"),
        "os": pretty or platform.platform(),
        "omp_thread_limit": os.environ.get("OMP_THREAD_LIMIT"),
        "cpu_count": os.cpu_count(),
    }


def frozen_inputs(args: argparse.Namespace) -> tuple[Path, Path, str | None]:
    """pdf_dir và data_dir mặc định: PDF v1 và data/ cho test/dev, FIN_OCRFIX_DATA và data/v2 cho
    tập v2."""
    eval_set = getattr(args, "eval_set", None)
    pdf_dir = args.pdf_dir or (DATA_ROOT if eval_set else PDF_V1)
    data_dir = args.data_dir or (DATA_V2 if eval_set else ROOT / "data")
    return Path(pdf_dir), Path(data_dir), eval_set


def run_frozen(args: argparse.Namespace, with_context: bool, check_string: bool,
               durations: dict[str, float]) -> dict[str, dict]:
    started = time.perf_counter()
    images_dir = getattr(args, "images_dir", None)
    if images_dir:
        assert_v2_path(images_dir)
        Path(images_dir).mkdir(parents=True, exist_ok=True)
    pdf_dir, data_dir, eval_set = frozen_inputs(args)
    tasks = frozen_tasks(pdf_dir, data_dir, args.seed, with_context, check_string,
                         sources_path=getattr(args, "sources", None), images_dir=images_dir,
                         eval_set=eval_set, timeout=args.ocr_timeout)
    durations["load_and_pdf_sha256_s"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    results: dict[str, dict] = {}
    for i, task_results in enumerate(run_pool(frozen_task, tasks, args.workers), 1):
        for result in task_results:
            results[result["id"]] = result
        if i % 100 == 0 or i == len(tasks):
            print(f"[datagen] {i}/{len(tasks)} dòng gốc", flush=True)
    durations["render_noise_ocr_s"] = round(time.perf_counter() - started, 2)
    return results


def summarize(results: Iterable[dict], keys: tuple[str, ...]) -> dict[str, dict[str, int]]:
    summary: dict[str, Counter] = defaultdict(Counter)
    for result in results:
        cell = f"{result['split']}_{result['lang']}_{result['noise']}"
        for name in (cell, "all"):
            summary[name]["records"] += 1
            for key in keys:
                summary[name][key] += bool(result.get(key))
    return {name: dict(counter) for name, counter in sorted(summary.items())}


def command_gate0(args: argparse.Namespace) -> int:
    """Kiểm tra ảnh nhiễu và chuỗi OCR của test/dev được tái tạo đúng."""
    started = time.perf_counter()
    durations: dict[str, float] = {}
    results = run_frozen(args, with_context=False, check_string=True, durations=durations)
    pixel_path = args.out_dir / "frozen_pixel_sha256.jsonl"
    stored = ({row["id"]: row["pixel_sha256"] for row in read_jsonl(pixel_path)}
              if pixel_path.exists() else None)
    for result in results.values():
        # Chưa có file hash pixel: pixel chỉ được coi là khớp khi hash PNG khớp manifest.
        result["pixel_match"] = (result["png_match"] if stored is None
                                 else stored.get(result["id"]) == result["pixel_sha256"])
    keys = ("base_id_match", "png_match", "pixel_match", "ocr_match", "string_match",
            "data_equals_string")
    summary = summarize(results.values(), keys)
    total = len(results)
    pixel_status = "compared"
    if stored is None:
        pixel_status = "not_written"
        if summary["all"]["png_match"] == total:
            write_jsonl(pixel_path, ({"id": key, "pixel_sha256": results[key]["pixel_sha256"]}
                                     for key in sorted(results)))
            pixel_status = "written_after_png_match"
    passed = all(summary["all"][key] == total for key in
                 ("base_id_match", "pixel_match", "ocr_match", "string_match"))
    mismatches = {key: sorted(r["id"] for r in results.values() if not r.get(key))
                  for key in keys}
    durations["total_s"] = round(time.perf_counter() - started, 2)
    report = {
        "passed": passed, "records": total, "base_lines": total // len(bd.NOISE_SETTINGS),
        "summary": summary, "pixel_hashes": pixel_status,
        "hash_rule": {
            "png_match": "sha256 of PNG bytes vs line_manifest.jsonl ocr_image_sha256 "
                         "(zlib-dependent; matches only with the Linux Pillow wheel)",
            "pixel_match": "sha256 of mode, size, tobytes() vs frozen_pixel_sha256.jsonl",
            "base_id_match": "base_id recomputed from (doc_id, page, bbox, target)",
            "ocr_match": "image_to_data --psm 7 words joined and normalized == stored source",
            "string_match": "image_to_string --psm 7 normalized == stored source",
        },
        "mismatches": mismatches, "versions": ocr_versions(), "environment": environment(),
        "workers": args.workers, "durations": durations, "seed": args.seed,
    }
    write_json(args.out_dir / "gate0_report.json", report)
    print(json.dumps({"passed": passed, "all": summary["all"]}, ensure_ascii=False), flush=True)
    return 0 if passed else 1


def command_sidecars(args: argparse.Namespace) -> int:
    """File phụ cho test/dev hoặc tập v2: đặc trưng OCR (chỉ khi chuỗi tái tạo trùng byte) và ngữ
    cảnh. png_match so ảnh tái tạo với hash PNG trong line manifest."""
    started = time.perf_counter()
    durations: dict[str, float] = {}
    results = run_frozen(args, with_context=True, check_string=False, durations=durations)
    coverage = summarize(results.values(), ("ocr_match", "context_matched", "png_match"))
    _, data_dir, eval_set = frozen_inputs(args)
    splits = frozen_records(data_dir, eval_set)
    written = []
    for split, records in splits.items():
        ordered = [results[row["id"]] for row in records]
        write_jsonl(args.out_dir / f"{split}_ocr_features.jsonl", (
            {"id": r["id"], "ocr_match": r["ocr_match"], "pixel_sha256": r["pixel_sha256"],
             "words": r["words"] if r["ocr_match"] else None} for r in ordered))
        write_jsonl(args.out_dir / f"{split}_context.jsonl", (
            {"id": r["id"], "prev": r["context"]["prev"], "next": r["context"]["next"]}
            for r in ordered))
        write_jsonl(args.out_dir / f"{split}_context_targets.jsonl", (
            {"id": r["id"], "prev_target": r["context_targets"]["prev"],
             "next_target": r["context_targets"]["next"]} for r in ordered))
        written += [f"{split}_{kind}.jsonl" for kind in ("ocr_features", "context",
                                                         "context_targets")]
    context_counts = Counter()
    for result in results.values():
        for side in ("prev", "next"):
            context_counts[f"{side}_present"] += result["context"][side] is not None
    durations["total_s"] = round(time.perf_counter() - started, 2)
    meta_name = f"{eval_set}_sidecars_meta.json" if eval_set else "sidecars_meta.json"
    write_json(args.out_dir / meta_name, {
        "eval_set": eval_set,
        "coverage": coverage, "context": dict(context_counts), "records": len(results),
        "context_rule": {"x_overlap": True, "max_gap_line_heights": CONTEXT_MAX_GAP,
                         "overlap_tolerance": CONTEXT_OVERLAP_TOLERANCE,
                         "seed": "stable_seed(42, base_id, noise, side)",
                         "same_noise_as_line": True},
        "analysis_only": [f"{split}_context_targets.jsonl" for split in splits],
        "words_box": "[x0, y0, x1, y1] in OCR image pixels",
        "files_sha256": {name: bd.file_sha256(args.out_dir / name) for name in written},
        "ocr_timeout": args.ocr_timeout,
        "versions": ocr_versions(), "environment": environment(), "workers": args.workers,
        "durations": durations, "seed": args.seed,
    })
    print(json.dumps(coverage["all"], ensure_ascii=False), flush=True)
    return 0


def extract_task(task: tuple) -> tuple[str, dict]:
    source, pdf_dir, config, text_layer, max_page_cer = task
    result = extract_document(source, pdf_dir, config)
    if text_layer:
        apply_text_layer_gate(result, pdf_dir, max_page_cer)
    return source["doc_id"], result_payload(result)


def result_payload(result: ExtractResult) -> dict[str, Any]:
    return {"lines": [line.to_json() for line in result.lines], "stats": result.stats,
            "gates": result.gates, "pages": result.pages}


def extract_only(task: tuple) -> tuple[str, ExtractResult]:
    source, pdf_dir, config = task
    return source["doc_id"], extract_document(source, pdf_dir, config)


def run_extract_pool(todo: list[dict], pdf_dir: Path, config: ExtractConfig, workers: int,
                     max_page_cer: float, chunk: int = 16, extract_workers: int = 2,
                     max_pending: int = 4) -> Iterator[tuple[str, dict]]:
    """Trích tài liệu bằng các tiến trình riêng và OCR dòng qua pool chung, giới hạn số tài liệu đang chờ."""
    # Python 3.12.3 có thể treo pool khi thay tiến trình bằng max_tasks_per_child.
    from concurrent.futures import FIRST_COMPLETED, wait

    queue = list(todo)
    extracting: dict[Any, ProcessPoolExecutor] = {}
    ocr: dict[Any, tuple[str, int]] = {}
    state: dict[str, dict[str, Any]] = {}
    executor = ProcessPoolExecutor(max_workers=workers)
    try:
        while queue or extracting or ocr:
            while queue and len(extracting) < extract_workers and (
                    len(extracting) + len(state) < max_pending):
                single = ProcessPoolExecutor(max_workers=1)
                extracting[single.submit(extract_only, (queue.pop(0), pdf_dir, config))] = single
            done, _ = wait(set(extracting) | set(ocr), return_when=FIRST_COMPLETED)
            for future in done:
                if future in extracting:
                    extracting.pop(future).shutdown()
                    doc_id, result = future.result()
                    items = text_layer_items(result, pdf_dir)
                    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
                    state[doc_id] = {"result": result, "texts": [None] * len(chunks),
                                     "left": len(chunks)}
                    for index, part in enumerate(chunks):
                        ocr[executor.submit(clean_ocr_chunk, (part, OCR_TIMEOUT))] = (doc_id,
                                                                                    index)
                else:
                    doc_id, index = ocr.pop(future)
                    state[doc_id]["texts"][index] = future.result()
                    state[doc_id]["left"] -= 1
            for doc_id in [doc for doc, entry in state.items() if entry["left"] == 0]:
                entry = state.pop(doc_id)
                texts = [text for part in entry["texts"] for text in part]
                pool_text_layer(entry["result"], texts, max_page_cer)
                yield doc_id, result_payload(entry["result"])
    finally:
        for single in extracting.values():
            single.shutdown(cancel_futures=True)
        executor.shutdown(cancel_futures=True)


def page_count(source: dict[str, str]) -> int:
    """Số trang trong khoảng trích; 0 nếu thiếu (khoảng mở thì đọc cột pages)."""
    end = source.get("page_end") or source.get("pages") or "0"
    return max(0, int(end) - int(source.get("page_start") or 1) + 1)


def command_extract(args: argparse.Namespace) -> int:
    sources = [row for path in args.sources for row in bd.load_sources(path, args.pdf_dir)]
    duplicated = sorted(doc for doc, n in Counter(row["doc_id"] for row in sources).items()
                        if n > 1)
    if duplicated:
        raise ValueError(f"doc_id lặp giữa các file nguồn: {', '.join(duplicated)}")
    if args.doc_ids:
        wanted = set(args.doc_ids)
        sources = [row for row in sources if row["doc_id"] in wanted]
    config = ExtractConfig(allow_bg_image=args.allow_bg_image, split_spreads=args.split_spreads,
                           max_drawings=args.max_drawings, min_vi_density=args.min_vi_density,
                           max_foreign_ratio=args.max_foreign_ratio)
    out = args.out
    # Tài liệu dài chạy trước để các tiến trình kết thúc gần nhau; đầu ra không phụ thuộc thứ tự.
    todo = sorted((row for row in sources
                   if args.overwrite or not (out / f"{row['doc_id']}.lines.jsonl").exists()),
                  key=lambda row: (-page_count(row), row["doc_id"]))
    tasks = [(row, args.pdf_dir, config, not args.no_text_layer_gate, args.max_page_clean_cer)
             for row in todo]
    if args.workers > 1 and not args.no_text_layer_gate:
        outputs = run_extract_pool(todo, args.pdf_dir, config, args.workers,
                                   args.max_page_clean_cer,
                                   extract_workers=args.extract_workers,
                                   max_pending=args.extract_workers + 2)
    else:
        outputs = run_pool(extract_task, tasks, args.workers, chunksize=1)
    for doc_id, result in outputs:
        write_jsonl(out / f"{doc_id}.pages.jsonl", result["pages"])
        write_json(out / f"{doc_id}.stats.json", {
            "doc_id": doc_id, "stats": result["stats"], "gates": result["gates"],
            "config": asdict(config), "text_layer_gate": not args.no_text_layer_gate,
            "max_page_clean_cer": args.max_page_clean_cer,
            "versions": ocr_versions() if not args.no_text_layer_gate else None})
        write_jsonl(out / f"{doc_id}.lines.jsonl", result["lines"])
        print(f"[datagen] {doc_id}: {result['stats'].get('candidates', 0)} ứng viên, "
              f"{result['gates'].get('kept_lines', 0)} giữ lại", flush=True)
    return 0


def command_generate(args: argparse.Namespace) -> int:
    require_gate0(args.gate0_report)
    extract_dir = args.extract_dir
    documents = sorted(path.name[:-len(".lines.jsonl")]
                       for path in extract_dir.glob("*.lines.jsonl"))
    if args.doc_ids:
        documents = [doc for doc in documents if doc in set(args.doc_ids)]
    wanted = None
    if args.ids:
        wanted = {line.strip() for line in args.ids.read_text(encoding="utf-8").splitlines()
                  if line.strip()}
    if args.images_dir:
        assert_v2_path(args.images_dir)
        args.images_dir.mkdir(parents=True, exist_ok=True)
    plan: list[tuple[str, list[dict]]] = []
    for doc_id in documents:
        if not args.overwrite and (args.out / f"{doc_id}.jsonl").exists():
            continue
        lines = [line for line in read_jsonl(extract_dir / f"{doc_id}.lines.jsonl")
                 if line["gate"] is None and (wanted is None or line["base_id"] in wanted)]
        if args.limit:
            lines = lines[:args.limit]
        plan.append((doc_id, lines))
    tasks = [(line, args.pdf_dir, args.seed, args.ocr_timeout, args.images_dir)
             for _, lines in plan for line in lines]
    outputs = run_pool(generate_line, tasks, args.workers)
    for doc_id, lines in plan:
        rows, analysis = [], []
        for _ in lines:
            pair_rows, analysis_row = next(outputs)
            rows.extend(pair_rows)
            analysis.append(analysis_row)
        write_jsonl(args.out / f"{doc_id}.analysis.jsonl", analysis)
        write_jsonl(args.out / f"{doc_id}.jsonl", rows)
        print(f"[datagen] {doc_id}: {len(rows)} cặp", flush=True)
    return 0


def command_calibrate(args: argparse.Namespace) -> int:
    """Phân bố mật độ dấu, tỷ lệ chữ ngoài bảng chữ của các trang trong khoảng trang của nguồn."""
    sources = bd.load_sources(args.sources, args.pdf_dir)
    values: dict[str, list[float]] = defaultdict(list)
    for source in sources:
        with pymupdf.open(args.pdf_dir / source["filename"]) as doc:
            start = int(source.get("page_start") or 1)
            end = int(source.get("page_end") or len(doc))
            for page_no in range(start, end + 1):
                profile = span_profile(doc[page_no - 1].get_text("dict")["blocks"])
                letters = letter_profile(profile["visible_text"])
                if letters["letters"] < MIN_GATE_LETTERS:
                    continue
                values["foreign_ratio"].append(letters["foreign_ratio"])
                if source["lang"] == "vi":
                    values["vi_density"].append(letters["vi_density"])

    def quantile(data: list[float], q: float) -> float:
        data = sorted(data)
        return data[min(len(data) - 1, int(q * (len(data) - 1)))] if data else float("nan")

    report = {name: {"pages": len(data), "min": min(data, default=None),
                     "p01": quantile(data, 0.01), "p50": quantile(data, 0.5),
                     "p99": quantile(data, 0.99), "max": max(data, default=None)}
              for name, data in sorted(values.items())}
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def frozen(name: str, help_text: str) -> None:
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--pdf_dir", type=Path,
                             help="Mặc định FIN_OCRFIX_DATA/pdf_v1 (FIN_OCRFIX_DATA với --eval_set).")
        command.add_argument("--data_dir", type=Path,
                             help="Mặc định data/ (data/v2 với --eval_set).")
        command.add_argument("--out_dir", type=Path, default=DATA_V2)
        command.add_argument("--seed", type=int, default=SEED)
        command.add_argument("--workers", type=int, default=os.cpu_count() or 1)
        command.add_argument("--ocr_timeout", type=float, default=OCR_TIMEOUT,
                             help="Giây cho mỗi lần OCR; không đổi kết quả, chỉ chống tải CPU.")
        command.add_argument("--images_dir", type=Path,
                             help="Lưu ảnh nhiễu tái tạo (đặt ngoài repo, ví dụ /data/gate0).")

    frozen("gate0", "Tái tạo ảnh test/dev và so hash, chuỗi OCR với dữ liệu đã khóa.")
    frozen("sidecars", "Ghi file phụ đặc trưng OCR và ngữ cảnh cho test/dev hoặc tập v2.")
    sidecars = sub.choices["sidecars"]
    sidecars.add_argument("--eval_set", choices=EVAL_SETS,
                          help="Tập v2 dựng bằng build_eval_v2 thay cho test/dev v1.")
    sidecars.add_argument("--sources", type=Path,
                          help="Mặc định data_dir/sources.csv (sources_{set}.csv với --eval_set).")

    extract = sub.add_parser("extract", help="Trích dòng train/val-train.")
    extract.add_argument("--sources", type=Path, nargs="+", required=True,
                         help="Một hoặc nhiều CSV theo định dạng data/sources.csv, thêm cột "
                              "split, ticker.")
    extract.add_argument("--pdf_dir", type=Path, required=True)
    extract.add_argument("--out", type=Path, default=DATA_ROOT / "v2" / "extract")
    extract.add_argument("--doc_ids", nargs="*")
    extract.add_argument("--allow_bg_image", action="store_true")
    extract.add_argument("--split_spreads", action="store_true")
    extract.add_argument("--max_drawings", type=int, default=MAX_DRAWINGS)
    extract.add_argument("--min_vi_density", type=float, default=MIN_VI_DENSITY)
    extract.add_argument("--max_foreign_ratio", type=float, default=MAX_FOREIGN_RATIO)
    extract.add_argument("--max_page_clean_cer", type=float, default=MAX_PAGE_CLEAN_CER)
    extract.add_argument("--no_text_layer_gate", action="store_true")
    extract.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    extract.add_argument("--extract_workers", type=int, default=2,
                         help="Số tài liệu trích song song (tốn bộ nhớ); OCR dùng --workers.")
    extract.add_argument("--overwrite", action="store_true")

    generate = sub.add_parser("generate", help="Sinh cặp OCR/đích từ kết quả extract.")
    generate.add_argument("--extract_dir", type=Path, default=DATA_ROOT / "v2" / "extract")
    generate.add_argument("--pdf_dir", type=Path, required=True)
    generate.add_argument("--out", type=Path, default=DATA_ROOT / "v2" / "pairs")
    generate.add_argument("--doc_ids", nargs="*")
    generate.add_argument("--ids", type=Path, help="File id dòng gốc cần sinh, mỗi dòng một id.")
    generate.add_argument("--limit", type=int, default=0, help="Số dòng gốc tối đa mỗi tài liệu.")
    generate.add_argument("--images_dir", type=Path)
    generate.add_argument("--gate0_report", type=Path, default=DATA_V2 / "gate0_report.json",
                          help="Báo cáo gate0 phải qua với đúng phiên bản OCR hiện tại.")
    generate.add_argument("--seed", type=int, default=SEED)
    generate.add_argument("--ocr_timeout", type=float, default=OCR_TIMEOUT)
    generate.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    generate.add_argument("--overwrite", action="store_true")

    calibrate = sub.add_parser("calibrate", help="Phân bố mật độ dấu theo trang.")
    calibrate.add_argument("--sources", type=Path, default=ROOT / "data" / "sources.csv")
    calibrate.add_argument("--pdf_dir", type=Path, default=PDF_V1)
    return parser.parse_args(argv)


COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "gate0": command_gate0,
    "sidecars": command_sidecars,
    "extract": command_extract,
    "generate": command_generate,
    "calibrate": command_calibrate,
}


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    args = parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
