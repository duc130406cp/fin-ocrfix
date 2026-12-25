"""PaddleOCR (PP-OCRv5) worker in its own venv, called over local HTTP.

Run: .venv-paddle/Scripts/python.exe src/fin2/paddle_worker.py --port 8010
POST /ocr (multipart: file=PNG/JPEG, lang=vi|en, orientation=true|false; false for single-line crops) -> {"words": [{text, x, y, width, height, conf}], ...}
POST /orientation (multipart: file=PNG/JPEG) -> {"rotation": clockwise turn that makes the page upright, "score": share of the votes, 0-1}
"""

from __future__ import annotations

import argparse
import io
import os
import threading
import time
from collections import Counter
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image

app = FastAPI(title="fin-ocrfix paddle worker")
_lock = threading.Lock()


@lru_cache(maxsize=4)
def engine(lang: str, orientation: bool):
    from paddleocr import PaddleOCR

    return PaddleOCR(lang="vi" if lang == "vi" else "en", ocr_version="PP-OCRv5",
                     text_detection_model_name=os.environ.get("FIN_PADDLE_DET", "PP-OCRv5_mobile_det"),
                     use_doc_orientation_classify=orientation, use_doc_unwarping=False,
                     use_textline_orientation=False)


@lru_cache(maxsize=1)
def orientation_model():
    from paddleocr import DocImgOrientationClassification

    return DocImgOrientationClassification(model_name="PP-LCNet_x1_0_doc_ori")


def recognize(image: Image.Image, lang: str, orientation: bool = True) -> list[dict]:
    with _lock:
        results = engine(lang, orientation).predict(np.asarray(image.convert("RGB"))[:, :, ::-1])
    words = []
    for result in results:
        data = result.json["res"] if hasattr(result, "json") else result
        for text, score, box in zip(data["rec_texts"], data["rec_scores"], data["rec_boxes"]):
            if not str(text).strip():
                continue
            x0, y0, x1, y1 = (float(v) for v in box)
            words.append({"text": str(text), "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0,
                          "conf": round(float(score) * 100, 2)})
    return words


@app.get("/health")
def health() -> dict:
    import paddle
    import paddleocr

    return {"status": "ok", "paddle": paddle.__version__, "paddleocr": paddleocr.__version__}


@app.post("/ocr")
def ocr(file: UploadFile = File(...), lang: str = Form("vi"), orientation: bool = Form(True)) -> dict:
    image = Image.open(io.BytesIO(file.file.read()))
    started = time.perf_counter()
    words = recognize(image, lang, orientation)
    return {"engine": "pp-ocrv5", "width": image.width, "height": image.height, "words": words,
            "seconds": round(time.perf_counter() - started, 3)}


@app.post("/orientation")
def orientation(file: UploadFile = File(...)) -> dict:
    pixels = np.asarray(Image.open(io.BytesIO(file.file.read())).convert("RGB"))[:, :, ::-1]
    # Wide tables can fool the model at one turn, so it sees the page at all four and the answers are added up
    turned = [np.ascontiguousarray(np.rot90(pixels, -quarter)) for quarter in range(4)]
    with _lock:
        results = [next(iter(orientation_model().predict(view))).json["res"] for view in turned]
    votes: Counter[int] = Counter()
    for quarter, result in enumerate(results):
        # The label is how far the view has been turned clockwise
        votes[(quarter * 90 - int(result["label_names"][0])) % 360] += float(result["scores"][0])
    rotation, score = votes.most_common(1)[0]
    return {"rotation": rotation, "score": round(score / votes.total(), 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
