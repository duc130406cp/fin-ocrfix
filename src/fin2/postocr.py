# Selective post-OCR: ByT5-base with the number guard, only on OCR lines that look unreliable

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

from .contracts import PageParseResult

ROOT = Path(__file__).resolve().parents[2]
GUARD_PATH = ROOT / "results/v2/guards/a0.json"
MODEL_LABEL = "byt5-base-ocr"
MODELS = ("byt5-base-ocr", "qwen-0.8b", "rule")
RULE_CONFIG = ROOT / "results/v3/rule_baseline/config.json"
CONF_THRESHOLD = 90.0
NUMERIC = re.compile(r"^[\d\s.,()%/+\-–—]+$")
WORD = re.compile(r"[^\W\d_]{2,}")

Runner = Callable[..., list[str]]


@lru_cache(maxsize=2)
def guard_config(lang: str):
    import guardrails

    data = json.loads(GUARD_PATH.read_text(encoding="utf-8"))[lang]
    return guardrails.GuardConfig(**{k: v for k, v in data.items() if hasattr(guardrails.GuardConfig, k)})


def lacks_marks(text: str) -> bool:
    # Vietnamese line of several words with no diacritic at all: OCR usually dropped them
    words = WORD.findall(text)
    if len(words) < 3:
        return False
    decomposed = unicodedata.normalize("NFD", text)
    return not any(unicodedata.combining(ch) for ch in decomposed) and "đ" not in text.lower()


def needs_correction(text: str, conf: float | None, lang: str, threshold: float = CONF_THRESHOLD) -> bool:
    if not WORD.search(text) or NUMERIC.match(text):
        return False
    if conf is not None and conf < threshold:
        return True
    return lang == "vi" and lacks_marks(text)


@lru_cache(maxsize=2)
def rule_corrector(lang: str):
    from .rule_postocr import Lexicon, RuleConfig, correct_lines
    from .sessions import SessionError

    train = ROOT / f"data/v2/train_ocr_mix_{lang}.jsonl"
    if not train.is_file():
        raise SessionError("Chế độ Luật cần dữ liệu huấn luyện: chạy python tools/setup.py", 503)
    cfg = RuleConfig(**json.loads(RULE_CONFIG.read_text(encoding="utf-8"))[lang])
    lexicon = Lexicon.from_jsonl(train, lang, cfg.max_ngram)
    return lambda texts: correct_lines(list(texts), lexicon, cfg)


def correct_texts(texts: Sequence[str], lang: str, runner: Runner | None = None, model: str = MODEL_LABEL) -> list[str]:
    # Model output (by default ByT5-base fine-tuned on real OCR errors) passed through guard-v2
    import guardrails

    if not texts:
        return []
    if model == "rule":
        raw = rule_corrector(lang)(texts)
    else:
        if runner is None:
            from demo import run_model_on_lines as runner
        raw = runner(model, list(texts), lang=lang)
    return [res.text for res in guardrails.apply_guard_batch(list(texts), raw, lang, guard_config(lang))]


def apply(result: PageParseResult, lang: str, *, runner: Runner | None = None,
          threshold: float = CONF_THRESHOLD, model: str = MODEL_LABEL) -> PageParseResult:
    # Correct selected prose lines and text cells in place of corrected_text; the OCR text stays in text
    from review import review_edits

    targets = []
    for line in result.prose_lines:
        if needs_correction(line.text, line.ocr_conf, lang, threshold):
            targets.append(line)
    for table in result.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.numeric_value is None and needs_correction(cell.text, cell.ocr_conf, lang, threshold):
                    targets.append(cell)
    if not targets:
        return result
    fixed = correct_texts([item.text for item in targets], lang, runner, model)
    for item, text in zip(targets, fixed):
        item.corrected_text = text
        if hasattr(item, "edits"):
            item.edits = review_edits(item.text, text, lang=lang) if text != item.text else []
    for table in result.tables:
        for row in table.rows:
            first = next((c for c in row.cells if c.col_index == 0), None)
            if first is not None and first.text == row.label and first.corrected_text:
                row.label = first.corrected_text
    return result
