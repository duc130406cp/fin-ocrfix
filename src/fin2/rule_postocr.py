"""Rule-based post-OCR baseline: Unicode cleanup, digit confusables and a lexicon learned from train targets.

No model: words containing digits are only touched by the digit-confusable rule, every other change
comes from a word or phrase seen in the training targets.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOKEN = re.compile(r"\S+")
EDGE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.UNICODE)
DIGITISH = re.compile(r"^[\dOoIl|.,()%\-–]+$")
DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"})


@dataclass(frozen=True)
class RuleConfig:
    min_count: int = 3
    min_share: float = 0.6
    max_ngram: int = 3
    levenshtein: bool = True
    min_len_edit: int = 5


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def has_marks(text: str) -> bool:
    return any(unicodedata.combining(ch) for ch in unicodedata.normalize("NFD", text)) or "đ" in text.lower()


def split_edges(token: str) -> tuple[str, str, str]:
    match = EDGE.match(token)
    return match.group(1), match.group(2), match.group(3)


def match_case(form: str, original: str) -> str:
    if original.isupper() and len(original) > 1:
        return form.upper()
    if original[:1].isupper():
        return form[:1].upper() + form[1:]
    return form


class Lexicon:
    def __init__(self, targets: list[str], lang: str, max_ngram: int = 3):
        self.lang = lang
        self.words: Counter[str] = Counter()
        self.phrases: dict[str, Counter[str]] = defaultdict(Counter)
        for text in targets:
            words = [split_edges(tok)[1].lower() for tok in TOKEN.findall(unicodedata.normalize("NFC", text))]
            words = [w for w in words if w and not any(ch.isdigit() for ch in w)]
            self.words.update(words)
            for n in range(1, max_ngram + 1):
                for i in range(len(words) - n + 1):
                    gram = " ".join(words[i:i + n])
                    self.phrases[fold(gram)][gram] += 1
        self._choices = [w for w, c in self.words.items() if c >= 3 and len(w) >= 3]

    @classmethod
    def from_jsonl(cls, path: Path, lang: str, max_ngram: int = 3) -> Lexicon:
        with path.open(encoding="utf-8") as stream:
            targets = [json.loads(line)["target"] for line in stream if line.strip()]
        return cls(targets, lang, max_ngram)

    def best(self, folded: str, cfg: RuleConfig) -> str | None:
        forms = self.phrases.get(folded)
        if not forms:
            return None
        form, count = forms.most_common(1)[0]
        if count < cfg.min_count or count / sum(forms.values()) < cfg.min_share:
            return None
        return form

    def gram(self, text: str) -> int:
        return self.phrases.get(fold(text), Counter()).get(text, 0)

    def nearest(self, word: str, prev: str, nxt: str) -> str | None:
        """Train word at edit distance 1, ranked by bigram support with the neighbours, then frequency."""
        from rapidfuzz import process
        from rapidfuzz.distance import Levenshtein

        hits = process.extract(word, self._choices, scorer=Levenshtein.distance, score_cutoff=1, limit=None)
        if not hits:
            return None

        def support(cand: str) -> tuple[int, int]:
            return self.gram(f"{prev} {cand}") + self.gram(f"{cand} {nxt}"), self.words[cand]

        return max((h[0] for h in hits), key=support)


def fix_digits(core: str) -> str:
    if DIGITISH.match(core) and sum(ch.isdigit() for ch in core) >= max(1, len(core) // 2):
        return core.translate(DIGIT_FIX)
    return core


def known(word: str, lexicon: Lexicon, cfg: RuleConfig) -> bool:
    """A frequent train word; in Vietnamese only if it carries marks, since OCR often drops them."""
    return lexicon.words[word] >= cfg.min_count and (lexicon.lang != "vi" or has_marks(word))


def phrase_fix(parts: list[list[str]], i: int, lexicon: Lexicon, cfg: RuleConfig) -> int:
    """Replace the longest phrase at i whose folded form has one dominant spelling in train; 0 if none."""
    for n in range(cfg.max_ngram, 0, -1):
        span = parts[i:i + n]
        if len(span) < n or any(not p[1] or any(ch.isdigit() for ch in p[1]) for p in span):
            continue
        if any(p[2] or p[0] for p in span[:-1]) or (n > 1 and span[-1][0]):
            continue
        words = [p[1].lower() for p in span]
        if all(known(w, lexicon, cfg) for w in words):
            continue
        if n == 1 and lexicon.lang == "vi" and has_marks(words[0]):
            return 0
        form = lexicon.best(fold(" ".join(words)), cfg)
        if form is None:
            continue
        if form == " ".join(words):
            return n
        for p, word in zip(span, form.split()):
            p[1] = match_case(word, p[1])
        return n
    return 0


def correct_line(text: str, lexicon: Lexicon, cfg: RuleConfig) -> str:
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()
    tokens = TOKEN.findall(text)
    parts = [list(split_edges(tok)) for tok in tokens]
    for part in parts:
        part[1] = fix_digits(part[1])
    i = 0
    while i < len(parts):
        core = parts[i][1]
        if not core or any(ch.isdigit() for ch in core):
            i += 1
            continue
        step = phrase_fix(parts, i, lexicon, cfg)
        if step:
            i += step
        else:
            word = core.lower()
            if cfg.levenshtein and len(word) >= cfg.min_len_edit and lexicon.words[word] == 0:
                prev = parts[i - 1][1].lower() if i else ""
                nxt = parts[i + 1][1].lower() if i + 1 < len(parts) else ""
                near = lexicon.nearest(word, prev, nxt)
                if near is not None:
                    parts[i][1] = match_case(near, core)
            i += 1
    return " ".join("".join(p) for p in parts)


def correct_lines(lines: list[str], lexicon: Lexicon, cfg: RuleConfig) -> list[str]:
    return [correct_line(line, lexicon, cfg) for line in lines]


def write_predictions(rows: list[dict], preds: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row, pred in zip(rows, preds):
            stream.write(json.dumps({"id": row["id"], "source": row["source"], "prediction": pred},
                                    ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("vi", "en"), required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="JSONL rows with id and source")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--prefix", default="rule")
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="JSON RuleConfig chosen on validation")
    args = parser.parse_args(argv)

    cfg = RuleConfig(**json.loads(args.config.read_text(encoding="utf-8"))[args.lang]) if args.config else RuleConfig()
    train = args.train or ROOT / f"data/v2/train_ocr_mix_{args.lang}.jsonl"
    lexicon = Lexicon.from_jsonl(train, args.lang, cfg.max_ngram)
    for path in args.input:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        preds = correct_lines([row["source"] for row in rows], lexicon, cfg)
        write_predictions(rows, preds, args.out_dir / f"{args.prefix}-{path.name}")
    print(json.dumps(asdict(cfg), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
