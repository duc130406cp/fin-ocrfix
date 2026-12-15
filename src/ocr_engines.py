"""RapidOCR phát hiện dòng và nhận dạng tiếng Anh; VietOCR vgg_transformer nhận dạng dòng tiếng Việt."""

# Dùng phần suy luận VietOCR riêng vì gói gốc ghim Pillow, gdown và imgaug không tương thích.

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
import threading
import unicodedata
import urllib.request
import warnings
from dataclasses import dataclass
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from typing import Any

from PIL import Image

ENGINES = ("tesseract", "rapidocr", "rapidocr+vietocr")
OCR_MODEL_DIR = Path(
    os.environ.get("FIN_OCRFIX_OCR_MODELS")
    or (Path(os.environ["FIN_OCRFIX_DATA"]) / "models" if os.environ.get("FIN_OCRFIX_DATA")
        else Path.home() / ".cache" / "fin-ocrfix" / "models")
)
VIETOCR_URL = "https://vocr.vn/data/vietocr/vgg_transformer.pth"
VIETOCR_SHA256 = "380512193a8b6cbf6fad80deacdc9b6939d10d473d199892fc6408d13775ea59"
VIETOCR_VOCAB = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆfFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnN"
    "oOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ"
    "0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)
VIETOCR_HEIGHT = 32
VIETOCR_MIN_WIDTH = 32
VIETOCR_MAX_WIDTH = 512
VIETOCR_MAX_CHARS = 256
ROW_OVERLAP = 0.5

_rapid_lock = threading.Lock()
_vietocr_lock = threading.Lock()
_vietocr_weights_lock = threading.Lock()
TESSERACT_LOCK = threading.RLock()


class EngineUnavailable(RuntimeError):
    """Bộ OCR được chọn không nạp được (thiếu gói, thiếu trọng số)."""


@dataclass
class RawLine:
    """Một dòng đọc được, hộp (x, y, width, height) theo toạ độ ảnh đầu vào."""

    box: tuple[int, int, int, int]
    text: str
    conf: float | None
    char_conf: list[float] | None = None

    def __post_init__(self) -> None:
        self.text, self.char_conf = _normalize_output(self.text, self.char_conf)
        if self.char_conf:
            words = [self.char_conf[m.start():m.end()] for m in re.finditer(r"\S+", self.text)]
            self.conf = 100 * sum(sum(p) / len(p) for p in words) / len(words)


def _normalize_output(text: str, probs: list[float] | None) -> tuple[str, list[float] | None]:
    start, end = len(text) - len(text.lstrip()), len(text.rstrip())
    trimmed = text[start:end]
    normalized = unicodedata.normalize("NFC", trimmed)
    if probs is None or len(probs) != len(text):
        return normalized, None
    if normalized == trimmed:
        return normalized, probs[start:end]
    # Gộp xác suất của chữ và dấu khi NFC ghép chúng thành một ký tự.
    decomposed = [p for ch, p in zip(trimmed, probs[start:end])
                  for _ in unicodedata.normalize("NFD", ch)]
    values, offset = [], 0
    for ch in normalized:
        size = len(unicodedata.normalize("NFD", ch))
        values.append(sum(decomposed[offset:offset + size]) / size)
        offset += size
    return normalized, values


def rapidocr_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("rapidocr")
    except Exception:  # noqa: BLE001
        return None


def rapidocr_engine() -> Any:
    with _rapid_lock:
        return _rapidocr_engine()


@lru_cache(maxsize=1)
def _rapidocr_engine() -> Any:
    try:
        from rapidocr import RapidOCR

        return RapidOCR(params={"Global.log_level": "warning", "Global.use_cls": False,
                                "Global.model_root_dir": str(OCR_MODEL_DIR / "rapidocr")})
    except Exception as exc:  # noqa: BLE001
        raise EngineUnavailable(f"Không nạp được RapidOCR: {exc}") from exc


def _axis_box(points: Any, width: int, height: int) -> tuple[int, int, int, int]:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    left, top = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    right, bottom = min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))
    return left, top, max(0, right - left), max(0, bottom - top)


def _detect(image: Image.Image, recognise: bool) -> list[RawLine]:
    engine = rapidocr_engine()
    with _rapid_lock:
        output = engine(image, use_det=True, use_rec=recognise)
    if output.boxes is None or not len(output.boxes):
        return []
    texts = output.txts if recognise else [""] * len(output.boxes)
    scores = output.scores if recognise else [None] * len(output.boxes)
    lines = []
    for points, text, score in zip(output.boxes, texts, scores):
        box = _axis_box(points, image.width, image.height)
        if box[2] and box[3]:
            lines.append(RawLine(box, text, None if score is None else 100 * float(score)))
    return lines


def merge_rows(lines: list[RawLine]) -> list[list[RawLine]]:
    """Gom hộp cùng hàng (chồng dọc >= ROW_OVERLAP chiều cao hộp thấp hơn), trái sang phải."""
    rows: list[list[RawLine]] = []
    for line in sorted(lines, key=lambda item: item.box[1] + item.box[3] / 2):
        top, bottom = line.box[1], line.box[1] + line.box[3]
        for row in rows:
            row_top = min(item.box[1] for item in row)
            row_bottom = max(item.box[1] + item.box[3] for item in row)
            overlap = min(bottom, row_bottom) - max(top, row_top)
            if overlap >= ROW_OVERLAP * min(line.box[3], row_bottom - row_top):
                row.append(line)
                break
        else:
            rows.append([line])
    return [sorted(row, key=lambda item: item.box[0]) for row in rows]


def recognize(image: Image.Image, lang: str, engine: str) -> list[RawLine]:
    """Các dòng của ảnh theo bộ OCR engine ("rapidocr" hoặc "rapidocr+vietocr")."""
    if engine not in ENGINES[1:]:
        raise ValueError(f"Bộ OCR không hỗ trợ: {engine}")
    image = image.convert("RGB")
    use_vietocr = engine == "rapidocr+vietocr" and lang == "vi"
    lines = _detect(image, recognise=not use_vietocr)
    if use_vietocr and lines:
        recognizer = vietocr_recognizer()
        crops = [image.crop((x, y, x + w, y + h)) for x, y, w, h in (line.box for line in lines)]
        for index, (line, (text, probs)) in enumerate(zip(lines, recognizer(crops))):
            line = lines[index] = RawLine(line.box, text, None, probs)
            if not line.text:
                x, y, w, h = line.box
                rapid = rapidocr_engine()
                with _rapid_lock:
                    reread = rapid(image.crop((x, y, x + w, y + h)), use_det=False, use_rec=True)
                line.text = unicodedata.normalize("NFC", " ".join(reread.txts or ())).strip()
                line.char_conf, line.conf = None, 0.0
    return lines


def line_words(line: RawLine) -> list[dict[str, Any]]:
    """Từ của một dòng: hộp chia theo vị trí ký tự, độ tin cậy theo ký tự hoặc theo dòng."""
    x, y, width, height = line.box
    size = max(1, len(line.text))
    words = []
    for match in re.finditer(r"\S+", line.text):
        start, end = match.span()
        conf = line.conf
        if line.char_conf and len(line.char_conf) == len(line.text):
            conf = 100 * sum(line.char_conf[start:end]) / (end - start)
        left = x + math.floor(width * start / size)
        right = x + math.ceil(width * end / size)
        words.append({"text": match.group(0), "conf": conf, "x": left, "y": y,
                      "width": right - left, "height": height})
    return words


# VietOCR vgg_transformer, https://github.com/pbcquoc/vietocr
# SPDX-License-Identifier: Apache-2.0
# Licensed under Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0
# Modified: extracted inference, batched greedy decoding and character probabilities.


def _vietocr_model(vocab_size: int) -> Any:
    import torch
    from torch import nn

    class Vgg(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            pools = iter([(2, 2), (2, 2), (2, 1), (2, 1), (1, 1)])
            layers: list[nn.Module] = []
            channels = 3
            for item in (64, 64, "P", 128, 128, "P", 256, 256, 256, 256, "P",
                         512, 512, 512, 512, "P", 512, 512, 512, 512, "P"):
                if item == "P":
                    size = next(pools)
                    layers.append(nn.AvgPool2d(kernel_size=size, stride=size, padding=0))
                else:
                    layers += [nn.Conv2d(channels, item, 3, padding=1), nn.BatchNorm2d(item),
                               nn.ReLU(inplace=True)]
                    channels = item
            self.features = nn.Sequential(*layers)
            self.dropout = nn.Dropout(0.5)
            self.last_conv_1x1 = nn.Conv2d(512, 256, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            conv = self.last_conv_1x1(self.dropout(self.features(x)))
            return conv.transpose(-1, -2).flatten(2).permute(-1, 0, 1)

    class Cnn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Vgg()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model(x)

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int) -> None:
            super().__init__()
            self.dropout = nn.Dropout(0.1)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0).transpose(0, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.dropout(x + self.pe[: x.size(0), :])

    class LanguageTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_model = 256
            self.embed_tgt = nn.Embedding(vocab_size, 256)
            self.pos_enc = PositionalEncoding(256, 1024)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.transformer = nn.Transformer(256, 8, 6, 6, 2048, 0.1)
            self.fc = nn.Linear(256, vocab_size)

        def encode(self, src: torch.Tensor) -> torch.Tensor:
            return self.transformer.encoder(self.pos_enc(src * math.sqrt(self.d_model)))

        def decode(self, tgt: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
            mask = torch.triu(torch.full((tgt.shape[0],) * 2, float("-inf"), device=tgt.device), 1)
            tgt = self.pos_enc(self.embed_tgt(tgt) * math.sqrt(self.d_model))
            return self.fc(self.transformer.decoder(tgt, memory, tgt_mask=mask).transpose(0, 1))

    class VietOCR(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn = Cnn()
            self.transformer = LanguageTransformer()

    return VietOCR()


class VietOCRRecognizer:
    """Đọc ảnh dòng bằng VietOCR vgg_transformer, giải mã tham lam."""

    def __init__(self, weights: Path, device: str, max_width: int = VIETOCR_MAX_WIDTH) -> None:
        import torch

        self.device = device
        self.max_width = max_width
        self.model = _vietocr_model(len(VIETOCR_VOCAB) + 4)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device).eval()

    def _tensor(self, image: Image.Image) -> Any:
        import numpy as np
        import torch

        width = math.ceil(VIETOCR_HEIGHT * image.width / max(1, image.height) / 10) * 10
        width = min(max(width, VIETOCR_MIN_WIDTH), self.max_width)
        array = np.asarray(image.convert("RGB").resize((width, VIETOCR_HEIGHT), Image.Resampling.LANCZOS))
        return torch.from_numpy(array.transpose(2, 0, 1).astype("float32") / 255)

    def __call__(self, images: list[Image.Image]) -> list[tuple[str, list[float]]]:
        import torch

        tensors = [self._tensor(image) for image in images]
        buckets: dict[int, list[int]] = {}
        for index, tensor in enumerate(tensors):
            buckets.setdefault(tensor.shape[-1], []).append(index)
        results: list[tuple[str, list[float]]] = [("", [])] * len(images)
        with _vietocr_lock, torch.inference_mode():
            for indices in buckets.values():
                batch = torch.stack([tensors[i] for i in indices]).to(self.device)
                for index, result in zip(indices, self._decode(batch)):
                    results[index] = result
        return [_normalize_output(text, probs) for text, probs in results]

    def _decode(self, batch: Any) -> list[tuple[str, list[float]]]:
        import torch

        memory = self.model.transformer.encode(self.model.cnn(batch))
        tokens = torch.ones((1, batch.shape[0]), dtype=torch.long, device=self.device)
        probs = []
        done = torch.zeros(batch.shape[0], dtype=torch.bool, device=self.device)
        for _ in range(VIETOCR_MAX_CHARS + 1):
            step = torch.softmax(self.model.transformer.decode(tokens, memory)[:, -1], dim=-1)
            value, index = step.max(dim=-1)
            tokens = torch.cat([tokens, index.unsqueeze(0)])
            probs.append(value)
            done |= index == 2
            if bool(done.all()):
                break
        ids = tokens[1:].T.tolist()
        values = torch.stack(probs).T.tolist()
        results = []
        for row, row_probs in zip(ids, values):
            chars, char_probs = [], []
            for token, prob in zip(row, row_probs):
                if token == 2:
                    break
                if token >= 4:
                    chars.append(VIETOCR_VOCAB[token - 4])
                    char_probs.append(float(prob))
            results.append(("".join(chars), char_probs))
        return results


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vietocr_weights(directory: Path | None = None, download: bool = False) -> Path:
    """Đường dẫn trọng số VietOCR; download=True thì tải và kiểm sha256 khi chưa có."""
    path = Path(directory or OCR_MODEL_DIR) / "vietocr" / "vgg_transformer.pth"
    if path.is_file():
        return path
    if not download:
        raise EngineUnavailable(f"Chưa có trọng số VietOCR {path}. Chạy python src/ocr_engines.py --download.")
    partial = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
            partial = Path(out.name)
            with urllib.request.urlopen(VIETOCR_URL, timeout=60) as response:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
        if _sha256(partial) != VIETOCR_SHA256:
            raise OSError("sha256 không khớp")
        with _vietocr_weights_lock:
            if not path.is_file():
                partial.replace(path)
    except (OSError, HTTPException) as exc:
        raise EngineUnavailable(f"Không tải được trọng số VietOCR vào {path.parent}: {exc}") from exc
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
    return path


def vietocr_recognizer() -> VietOCRRecognizer:
    with _vietocr_lock:
        return _vietocr_recognizer()


@lru_cache(maxsize=1)
def _vietocr_recognizer() -> VietOCRRecognizer:
    try:
        import torch

        device = os.environ.get("FIN_OCRFIX_OCR_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        return VietOCRRecognizer(vietocr_weights(), device)
    except EngineUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise EngineUnavailable(f"Không nạp được VietOCR: {exc}") from exc


def ensure(engine: str, lang: str) -> None:
    """Nạp trước mô hình của engine cho lang; EngineUnavailable nếu không nạp được."""
    if engine == "tesseract":
        return
    rapidocr_engine()
    if engine == "rapidocr+vietocr" and lang == "vi":
        vietocr_recognizer()


def engine_version(engine: str, lang: str) -> str | None:
    """Mô tả phiên bản bộ OCR đã chạy cho lang."""
    rapid = rapidocr_version()
    if engine == "rapidocr" or (engine == "rapidocr+vietocr" and lang != "vi"):
        return f"RapidOCR {rapid} (PP-OCRv6 small)"
    if engine == "rapidocr+vietocr":
        return f"RapidOCR {rapid} (PP-OCRv6 small, tách dòng) + VietOCR vgg_transformer"
    return None


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Mô hình của bộ OCR ứng dụng.")
    parser.add_argument("--download", action="store_true", help="tải trọng số VietOCR vào OCR_MODEL_DIR")
    parser.add_argument("--dir", type=Path, default=OCR_MODEL_DIR)
    args = parser.parse_args(argv)
    try:
        path = vietocr_weights(args.dir, download=args.download)
    except EngineUnavailable as exc:
        print(exc)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
