"""Orchestration for the workbench: parse pages, run the audit, optional Hybrid AI layer."""

from __future__ import annotations

import io
import os
import re
import time

from PIL import Image

from .contracts import AuditResult, PageParseResult
from .engine import audit, prose_findings
from .pipeline import parse_words, pdf_words
from .sessions import RENDER_DPI, DocumentStore, SessionError
from .tables import Word

PADDLE_URL = os.environ.get("FIN_PADDLE_URL", "http://127.0.0.1:8010")
OCR_ENGINES = ("pp-ocrv5", "pp-ocrv5+vietocr", "rapidocr", "rapidocr+vietocr", "tesseract")


def paddle_available() -> bool:
    import httpx

    try:
        return httpx.get(f"{PADDLE_URL}/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


NUMERIC_BOX = re.compile(r"^[\d\s.,()%/+\-–—]+$")


def paddle_raw(image: Image.Image, lang: str, orientation: bool = True) -> list[dict]:
    import httpx

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    try:
        response = httpx.post(f"{PADDLE_URL}/ocr", files={"file": ("page.png", buffer.getvalue(), "image/png")},
                              data={"lang": lang, "orientation": str(orientation).lower()}, timeout=600)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise SessionError(f"PaddleOCR worker không phản hồi ở {PADDLE_URL}: {exc}", 503) from exc
    return response.json()["words"]


NUMBER_TOKEN = re.compile(r"\(?[-–]?\d[\d.,]*%?\)?")


def merge_numbers(vietocr: str, paddle: str) -> str:
    """VietOCR letters with PP-OCRv5 numbers: Paddle is the authority for every numeric token.

    Same count of numeric tokens: replace by position. Otherwise keep VietOCR numbers whose digits match
    a Paddle number (taking Paddle's spelling) and drop the rest, which are usually edge hallucinations.
    """
    ours = list(NUMBER_TOKEN.finditer(vietocr))
    theirs = [m.group() for m in NUMBER_TOKEN.finditer(paddle)]
    if not ours:
        return vietocr
    digits = [re.sub(r"\D", "", t) for t in theirs]
    out, last, used = [], 0, 0
    for k, match in enumerate(ours):
        out.append(vietocr[last:match.start()])
        if len(ours) == len(theirs):
            out.append(theirs[k])
        else:
            key = re.sub(r"\D", "", match.group())
            hit = next((j for j in range(used, len(theirs)) if digits[j] == key), None)
            if hit is not None:
                out.append(theirs[hit])
                used = hit + 1
        last = match.end()
    out.append(vietocr[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip()


def route_vietocr(image: Image.Image, words: list[dict]) -> list[tuple[tuple, str]]:
    """Numeric boxes keep the PP-OCRv5 reading; text boxes are re-read by VietOCR, numbers stay Paddle's."""
    import ocr_engines

    boxes = [(w["x"], w["y"], w["width"], w["height"]) for w in words]
    texts = [w["text"] for w in words]
    text_idx = [i for i, w in enumerate(words) if not NUMERIC_BOX.match(w["text"])]
    if text_idx:
        recognizer = ocr_engines.vietocr_recognizer()
        crops = [image.crop((int(boxes[i][0]), int(boxes[i][1]), int(boxes[i][0] + boxes[i][2]),
                             int(boxes[i][1] + boxes[i][3]))) for i in text_idx]
        for i, (text, _) in zip(text_idx, recognizer(crops)):
            texts[i] = merge_numbers(text, words[i]["text"])
    return list(zip(boxes, texts))


def split_line(text: str, box: dict) -> list[Word]:
    """Split a line-level OCR box into word boxes by character position."""
    size = max(1, len(text))
    words = []
    for match in re.finditer(r"\S+", text):
        left = box["x"] + box["width"] * match.start() / size
        right = box["x"] + box["width"] * match.end() / size
        words.append(Word(match.group(0), left, box["y"], right - left, box["height"], box["conf"]))
    return words


def ocr_words(image: Image.Image, lang: str, engine: str) -> list[Word]:
    if engine in ("pp-ocrv5", "pp-ocrv5+vietocr"):
        raw = paddle_raw(image, lang)
        texts = [w["text"] for w in raw]
        if engine == "pp-ocrv5+vietocr" and lang == "vi":
            import ocr_engines

            try:
                texts = [text for _, text in route_vietocr(image, raw)]
            except ocr_engines.EngineUnavailable as exc:
                raise SessionError(str(exc), 503) from exc
        return [word for t, w in zip(texts, raw) for word in split_line(t, w)]
    import ocr_engines
    from document_ocr import DocumentPage, recognize_lines

    try:
        result = recognize_lines(DocumentPage(image, "image", 1, 1, ""), lang, engine=engine,
                                 two_pass=False, allow_fallback=False)
    except ocr_engines.EngineUnavailable as exc:
        raise SessionError(str(exc), 503) from exc
    return [Word(w["text"], w["x"], w["y"], w["width"], w["height"], w["conf"])
            for line in result["line_boxes"] for w in line["words"]]


def parse_page(store: DocumentStore, document_id: str, page: int, *, lang: str = "vi",
               engine: str = "auto", force: bool = False, post_ocr: bool = False) -> PageParseResult:
    """Parse one page; with post_ocr, uncertain OCR lines go through ByT5-base and the number guard."""
    info = store.page_info(document_id, page)
    use_text = info.kind == "digital" and engine in ("auto", "pdf-text")
    key = "pdf-text" if use_text else (engine if engine != "auto" else default_engine(lang))
    if post_ocr and not use_text:
        key = f"{key}+byt5"
    if not force and (cached := store.cached_parse(document_id, page, key)):
        return cached
    started = time.perf_counter()
    with store.lock(document_id):
        if use_text:
            doc, pdf_page = store.pdf_page(document_id, page)
            with doc:
                result = parse_words(document_id, page, pdf_words(pdf_page, RENDER_DPI / 72),
                                     width=info.width, height=info.height, kind=info.kind, engine="pdf-text",
                                     builder="digital", page_text=pdf_page.get_text(), started=started)
        else:
            ocr_key = key.removesuffix("+byt5")
            if ocr_key not in OCR_ENGINES:
                raise SessionError(f"Bộ OCR không hỗ trợ: {ocr_key}")
            image = store.render(document_id, page)
            words = ocr_words(image, lang, ocr_key)
            result = parse_words(document_id, page, words, width=image.width, height=image.height,
                                 kind=info.kind, engine=key, builder="borderless", started=started)
            if post_ocr:
                from . import postocr

                result = postocr.apply(result, lang)
                result.seconds = round(time.perf_counter() - started, 3)
    store.save_parse(result, key)
    return result


def default_engine(lang: str = "vi") -> str:
    """Day-2 decision (a): Vietnamese text by VietOCR, every number by PP-OCRv5 (results/v3/ocr_bench_*)."""
    import ocr_engines

    if not paddle_available():
        return "rapidocr"
    if lang != "vi":
        return "pp-ocrv5"
    try:
        ocr_engines.vietocr_weights()
    except ocr_engines.EngineUnavailable:
        return "pp-ocrv5"
    return "pp-ocrv5+vietocr"


def run_audit(store: DocumentStore, document_id: str, *, mode: str = "local",
              pages: list[int] | None = None, report_year: int | None = None) -> AuditResult:
    parses = [p for p in store.all_parses(document_id) if pages is None or p.page in pages]
    tables = [(p.page, t) for p in parses for t in p.tables]
    prose_lines = [line for p in parses for line in p.prose_lines]
    prose = [(line.corrected_text, p.page, line.id) for p in parses for line in p.prose_lines]
    formulas, extra, explanation, usage = {}, [], None, None
    client = None
    if mode == "hybrid":
        from .llm import LLMClient, LLMUnavailable, induce_formulas, link_prose

        client = LLMClient()
        try:
            for _, table in tables:
                if table.section == "B09":
                    formulas[table.table_id] = induce_formulas(client, table)
            numeric_prose = [line for line in prose_lines if any(ch.isdigit() for ch in line.corrected_text)]
            if numeric_prose and tables:
                links = link_prose(client, numeric_prose[:60], [t for _, t in tables][:12])
                extra = prose_findings(links, prose_lines, tables)
        except LLMUnavailable as exc:
            extra = [{"type": "llm_unavailable", "message": str(exc)}]
    result = audit(document_id, tables, mode=mode, prose=prose, report_year=report_year,
                   formulas=formulas, extra_findings=extra)
    if client is not None:
        from .llm import LLMUnavailable, explain

        try:
            explained = explain(client, result)
            explanation = explained["summary"]
            notes = {item["equation_id"]: item["explanation"] for item in explained["items"]}
            for equation in result.equations:
                if equation.id in notes:
                    equation.reasoning_trace = f"{equation.reasoning_trace}\n{notes[equation.id]}".strip()
        except LLMUnavailable:
            pass
        usage = {**(result.llm_usage or {}), **client.usage, "model": client.model}
    result = result.model_copy(update={"explanation": explanation, "llm_usage": usage})
    store.save_audit(result)
    return result

