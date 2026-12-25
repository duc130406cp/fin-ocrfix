# Orchestration for the workbench: parse pages, run the audit, optional Hybrid AI layer

from __future__ import annotations

import io
import os
import re
import time
import unicodedata
from difflib import SequenceMatcher

from PIL import Image

from .contracts import AuditResult, PageParseResult
from .engine import audit, prose_findings
from .pipeline import parse_words, pdf_words
from .postocr import MODEL_LABEL as POST_OCR_MODEL
from .postocr import MODELS as POST_OCR_MODELS
from .sessions import RENDER_DPI, DocumentStore, SessionError
from .tables import Word

PADDLE_URL = os.environ.get("FIN_PADDLE_URL", "http://127.0.0.1:8010")
MIN_ROTATION_SCORE = 0.5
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


def page_rotation(image: Image.Image) -> int | None:
    # Clockwise turn that makes a scanned page upright; None when the worker cannot tell
    import httpx

    small = image.convert("RGB")
    small.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    small.save(buffer, format="PNG")
    try:
        response = httpx.post(f"{PADDLE_URL}/orientation", files={"file": ("page.png", buffer.getvalue(), "image/png")},
                              timeout=60)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    found = response.json()
    return found["rotation"] if found["score"] >= MIN_ROTATION_SCORE else None


NUMBER_TOKEN = re.compile(r"\(?[-–]?\d[\d.,]*%?\)?")


def align_numbers(ours: list[str], theirs: list[str], max_run: int = 3) -> list[int | tuple[int, int] | None]:
    # Order-preserving alignment with the most exact digit matches
    key = [re.sub(r"\D", "", t) for t in ours]
    digits = [re.sub(r"\D", "", t) for t in theirs]
    n, m = len(ours), len(theirs)
    best = [[0] * (m + 1) for _ in range(n + 1)]

    def runs(i: int, j: int) -> list[int]:
        return [r for r in range(1, min(max_run, m - j) + 1) if key[i] and "".join(digits[j:j + r]) == key[i]]

    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = max([best[i + 1][j], best[i][j + 1]] + [1 + best[i + 1][j + r] for r in runs(i, j)])
    out: list[int | tuple[int, int] | None] = []
    i = j = 0
    while i < n:
        if j < m:
            run = next((r for r in runs(i, j) if best[i][j] == 1 + best[i + 1][j + r]), None)
            if run is not None:
                out.append(j if run == 1 else (j, j + run))
                i, j = i + 1, j + run
                continue
            if best[i][j] == best[i][j + 1]:
                j += 1
                continue
        out.append(None)
        i += 1
    return out


def choose_numbers(vietocr: str, ours: list[re.Match], theirs: list[str],
                   their_words: list[int] | None = None) -> list[str]:
    # Paddle's reading for each VietOCR number where the two readings correspond, VietOCR's own otherwise
    aligned = align_numbers([m.group() for m in ours], theirs)
    chosen = [theirs[link] if isinstance(link, int) else ours[k].group() for k, link in enumerate(aligned)]
    anchors = [-1] + [k for k, link in enumerate(aligned) if link is not None] + [len(ours)]
    used = {j for link in aligned if isinstance(link, int) for j in [link]}
    used |= {j for link in aligned if isinstance(link, tuple) for j in range(*link)}
    our_words = [_word_index(vietocr, m.start()) for m in ours]
    for left, right in zip(anchors, anchors[1:]):
        gap = list(range(left + 1, right))
        if not gap:
            continue
        low = -1 if left < 0 else _paddle_end(aligned[left])
        high = len(theirs) if right >= len(ours) else _paddle_start(aligned[right])
        free = [j for j in range(low + 1, high) if j not in used]
        if len(free) != len(gap):
            continue
        pairs = list(zip(gap, free))
        interior = left >= 0 and right < len(ours)
        if left >= 0:
            origin = (our_words[left], their_words[_paddle_end(aligned[left])] if their_words else 0)
        elif right < len(ours):
            origin = (our_words[right], their_words[_paddle_start(aligned[right])] if their_words else 0)
        else:
            origin = (0, 0)
        if interior or (their_words is not None and all(
                _near(ours[k].group(), theirs[j])
                and abs((our_words[k] - origin[0]) - (their_words[j] - origin[1])) <= 1 for k, j in pairs)):
            for k, j in pairs:
                chosen[k] = theirs[j]
    return chosen


def _word_index(text: str, position: int) -> int:
    return len(text[:position].split()) - (0 if position == 0 or text[position - 1].isspace() else 1)


def _near(a: str, b: str) -> bool:
    # Same digit count and at most one differing digit: a misread, not a different number
    x, y = re.sub(r"\D", "", a), re.sub(r"\D", "", b)
    return len(x) == len(y) and sum(c != d for c, d in zip(x, y)) <= 1


def _paddle_start(link: int | tuple[int, int]) -> int:
    return link if isinstance(link, int) else link[0]


def _paddle_end(link: int | tuple[int, int]) -> int:
    return link if isinstance(link, int) else link[1] - 1


def merge_numbers(vietocr: str, paddle: str) -> str:
    # VietOCR letters with PP-OCRv5 numbers, Paddle being the authority on digits (see choose_numbers)
    ours = list(NUMBER_TOKEN.finditer(vietocr))
    found = list(NUMBER_TOKEN.finditer(paddle))
    if not ours:
        return vietocr
    theirs = [m.group() for m in found]
    their_words = [_word_index(paddle, m.start()) for m in found]
    out, last = [], 0
    for match, token in zip(ours, choose_numbers(vietocr, ours, theirs, their_words)):
        out.append(vietocr[last:match.start()])
        out.append(token)
        last = match.end()
    out.append(vietocr[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip()


UNSURE_WORD = 0.6


def _letters(text: str) -> str:
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return re.sub(r"[^a-z0-9]", "", plain)


def drop_invented(text: str, probs: list[float], paddle: str) -> str:
    # VietOCR may write words before a line starts or after it has ended. Drop the first and last words while
    # it is unsure of them and the line is closer to Paddle's reading without them
    if len(text) != len(probs):
        return text
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    seen = _letters(paddle)

    def closeness(part: list[tuple[int, int]]) -> float:
        return SequenceMatcher(None, _letters(text[part[0][0]:part[-1][1]]), seen, autojunk=False).ratio()

    def invented(word: tuple[int, int], rest: list[tuple[int, int]]) -> bool:
        start, end = word
        return sum(probs[start:end]) / (end - start) < UNSURE_WORD and closeness(rest) > closeness(words)

    while len(words) > 1 and invented(words[-1], words[:-1]):
        words.pop()
    while len(words) > 1 and invented(words[0], words[1:]):
        words.pop(0)
    return text[words[0][0]:words[-1][1]] if words else text


def route_vietocr(image: Image.Image, words: list[dict], trim: bool = False) -> list[tuple[tuple, str]]:
    # Numeric boxes keep the PP-OCRv5 reading; text boxes are re-read by VietOCR, numbers stay Paddle's.
    # trim drops words VietOCR made up; it is off by default so the OCR benchmarks can be reproduced
    import ocr_engines

    boxes = [(w["x"], w["y"], w["width"], w["height"]) for w in words]
    texts = [w["text"] for w in words]
    text_idx = [i for i, w in enumerate(words) if not NUMERIC_BOX.match(w["text"])]
    if text_idx:
        recognizer = ocr_engines.vietocr_recognizer()
        crops = [image.crop((int(boxes[i][0]), int(boxes[i][1]), int(boxes[i][0] + boxes[i][2]),
                             int(boxes[i][1] + boxes[i][3]))) for i in text_idx]
        for i, (text, probs) in zip(text_idx, recognizer(crops)):
            if trim:
                text = drop_invented(text, probs, words[i]["text"])
            texts[i] = merge_numbers(text, words[i]["text"])
    return list(zip(boxes, texts))


# Two bracketed amounts read without the space between them, and the bracket of the amount on the left
TOUCHING = re.compile(r"(?<=\d{3}\))(?=\(\d{1,3}[.,]\d{3})")
STRAY_BRACKET = re.compile(r"^\)(?=\(\d{1,3}(?:[.,]\d{3})+\)$)")


def split_line(text: str, box: dict) -> list[Word]:
    # Split a line-level OCR box into word boxes by character position
    text = TOUCHING.sub(" ", STRAY_BRACKET.sub(" ", text))
    size = max(1, len(text))
    words = []
    for match in re.finditer(r"\S+", text):
        left = box["x"] + box["width"] * match.start() / size
        right = box["x"] + box["width"] * match.end() / size
        words.append(Word(match.group(0), left, box["y"], right - left, box["height"], box["conf"]))
    return words


NUMERIC = re.compile(r"[\d.,()%–-]+")


def digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def reread(image: Image.Image, lang: str, x0: float, y0: float, x1: float, y1: float) -> list[dict]:
    crop = image.crop((max(0, int(x0)), max(0, int(y0)), min(image.width, int(x1)), min(image.height, int(y1))))
    return paddle_raw(crop, lang, orientation=False)


def trim_overlaps(image: Image.Image, lang: str, texts: list[str], raw: list[dict]) -> list[tuple[str, dict]]:
    # A number box that overlaps the number on its left may repeat its last digits; trim only if a re-read agrees
    out = [(t, dict(w)) for t, w in zip(texts, raw)]

    def same_line(a: dict, b: dict) -> bool:
        return abs((a["y"] + a["height"] / 2) - (b["y"] + b["height"] / 2)) < min(a["height"], b["height"]) / 2

    for b, (right, rbox) in enumerate(out):
        if not NUMERIC.fullmatch(right):
            continue
        lefts = [w for i, (t, w) in enumerate(out)
                 if i != b and w["x"] < rbox["x"] and same_line(w, rbox) and NUMERIC.fullmatch(t)]
        if not lefts:
            continue
        lbox = max(lefts, key=lambda w: w["x"] + w["width"])
        left = next(t for t, w in out if w is lbox)
        overlap = lbox["x"] + lbox["width"] - rbox["x"]
        if overlap <= 0:
            continue
        k = round(overlap / (rbox["width"] / max(1, len(right))))
        if 1 <= k <= 3 and k < len(right) and left.endswith(right[:k]):
            rest = right[k:].lstrip(".,")
            if not (rest and rest[0].isdigit()):
                continue
            again = reread(image, lang, rbox["x"] + overlap, rbox["y"] - 2, rbox["x"] + rbox["width"],
                           rbox["y"] + rbox["height"] + 2)
            if digits(" ".join(w["text"] for w in again)) == digits(rest):
                rbox["x"] += overlap
                rbox["width"] -= overlap
                out[b] = (rest, rbox)
    return out


CODE = re.compile(r"\d{1,3}")


def split_tall_boxes(image: Image.Image, lang: str, raw: list[dict]) -> list[dict]:
    # A code column read as one tall box loses its rows; read it again one text line at a time
    if not raw:
        return raw
    heights = sorted(w["height"] for w in raw)
    line = heights[len(heights) // 2]
    out = []
    for box in raw:
        compact = box["text"].replace(" ", "")
        if box["height"] < 1.8 * line or len(compact) < 4 or not compact.isdigit():
            out.append(box)
            continue
        right = box["x"] + box["width"]
        rows: list[list[dict]] = []
        for w in sorted(raw, key=lambda w: w["y"]):
            mid = w["y"] + w["height"] / 2
            if (w is box or not right <= w["x"] <= right + 0.4 * image.width or w["height"] > 1.5 * line
                    or not box["y"] <= mid <= box["y"] + box["height"]):
                continue
            if rows and abs(rows[-1][0]["y"] + rows[-1][0]["height"] / 2 - mid) < line / 2:
                rows[-1].append(w)
            else:
                rows.append([w])
        pieces = []
        for row in rows:
            top = min(w["y"] for w in row)
            bottom = max(w["y"] + w["height"] for w in row)
            found = reread(image, lang, box["x"] - 6, top - 3, right + 6, bottom + 3)
            text = "".join(w["text"] for w in found).replace(" ", "")
            pieces.append({**box, "text": text, "y": top, "height": bottom - top,
                           "conf": min((w["conf"] for w in found), default=0.0)})
        # Keep the split only if every row reads as a code, codes ascend, and no digits are lost
        codes = [int(p["text"]) if CODE.fullmatch(p["text"]) else None for p in pieces]
        ok = (len(pieces) >= 2 and None not in codes and codes == sorted(set(codes))
              and len("".join(p["text"] for p in pieces)) >= len(compact))
        out.extend(pieces if ok else [box])
    return out


def drop_stamp(image: Image.Image) -> Image.Image:
    # Company seals are red ink; clear it so seal text is not read into the lines it overlaps
    import numpy as np

    pixels = np.asarray(image.convert("RGB")).copy()
    r, g, b = (pixels[..., i].astype(int) for i in range(3))
    pixels[(r - np.maximum(g, b) > 60) & (r > 110)] = 255
    return Image.fromarray(pixels)


GROUPED = re.compile(r"\(?-?\d{1,3}(?:[.,]\d{3})+\)?")


def unify_separators(words: list[Word]) -> list[Word]:
    # A number read with both "." and "," as thousands separators takes the page's usual separator
    grouped = [w.text for w in words if GROUPED.fullmatch(w.text)]
    dots = sum("." in t and "," not in t for t in grouped)
    commas = sum("," in t and "." not in t for t in grouped)
    if dots == commas:
        return words
    sep = "." if dots > commas else ","
    for w in words:
        if GROUPED.fullmatch(w.text) and "." in w.text and "," in w.text:
            w.text = re.sub(r"[.,]", sep, w.text)
    return words


def ocr_words(image: Image.Image, lang: str, engine: str) -> list[Word]:
    return unify_separators(read_words(drop_stamp(image), lang, engine))


def read_words(image: Image.Image, lang: str, engine: str) -> list[Word]:
    if engine in ("pp-ocrv5", "pp-ocrv5+vietocr"):
        # Pages are already upright; letting the worker turn them would return boxes that do not fit this image
        raw = split_tall_boxes(image, lang, paddle_raw(image, lang, orientation=False))
        texts = [w["text"] for w in raw]
        if engine == "pp-ocrv5+vietocr" and lang == "vi":
            import ocr_engines

            try:
                texts = [text for _, text in route_vietocr(image, raw, trim=True)]
            except ocr_engines.EngineUnavailable as exc:
                raise SessionError(str(exc), 503) from exc
        return [word for t, w in trim_overlaps(image, lang, texts, raw) for word in split_line(t, w)]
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
               engine: str = "auto", force: bool = False, post_ocr: bool = False,
               model: str = POST_OCR_MODEL) -> PageParseResult:
    # With post_ocr, uncertain OCR lines go through the correction model and the number guard
    info = store.page_info(document_id, page)
    use_text = info.kind == "digital" and engine in ("auto", "pdf-text")
    key = "pdf-text" if use_text else (engine if engine != "auto" else default_engine(lang))
    if post_ocr and model not in POST_OCR_MODELS:
        raise SessionError(f"Mô hình sửa chữ không hỗ trợ: {model}")
    if post_ocr and not use_text:
        key = f"{key}+{model}"
    if not force and (cached := store.cached_parse(document_id, page, f"{lang}.{key}")):
        return cached
    started = time.perf_counter()
    if not use_text and not info.rotation_known:
        rotation = page_rotation(store.render(document_id, page))
        if rotation is not None:
            info = store.set_rotation(document_id, page, rotation).pages[page - 1]
    with store.lock(document_id):
        if use_text:
            doc, pdf_page = store.pdf_page(document_id, page)
            with doc:
                result = parse_words(document_id, page, pdf_words(pdf_page, RENDER_DPI / 72, displayed=True),
                                     width=info.width, height=info.height, kind=info.kind, engine="pdf-text",
                                     builder="digital", page_text=pdf_page.get_text(), started=started)
        else:
            ocr_key = key.removesuffix(f"+{model}")
            if ocr_key not in OCR_ENGINES:
                raise SessionError(f"Bộ OCR không hỗ trợ: {ocr_key}")
            # OCR is cached on its own so switching the correction model does not OCR the page again
            result = None if force else store.cached_ocr(document_id, page, f"{lang}.{ocr_key}")
            if result is None:
                image = store.render(document_id, page)
                words = ocr_words(image, lang, ocr_key)
                result = parse_words(document_id, page, words, width=image.width, height=image.height,
                                     kind=info.kind, engine=ocr_key, builder="borderless", started=started)
                store.save_ocr(result, f"{lang}.{ocr_key}")
            if post_ocr:
                from . import postocr

                result = postocr.apply(result.model_copy(deep=True), lang, model=model)
                result.engine = key
                result.seconds = round(time.perf_counter() - started, 3)
    result.rotation = info.rotation
    store.save_parse(result, f"{lang}.{key}")
    return result


def default_engine(lang: str = "vi") -> str:
    # Vietnamese text by VietOCR, numbers by PP-OCRv5 (results/v3/ocr_bench_*)
    import ocr_engines

    paddle = paddle_available()
    if lang != "vi":
        return "pp-ocrv5" if paddle else "rapidocr"
    try:
        ocr_engines.vietocr_weights(download=True)
    except ocr_engines.EngineUnavailable as exc:
        raise SessionError(f"Thiếu VietOCR cho tiếng Việt: {exc}", 503) from exc
    return "pp-ocrv5+vietocr" if paddle else "rapidocr+vietocr"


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

