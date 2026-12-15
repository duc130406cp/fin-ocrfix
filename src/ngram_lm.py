"""Mô hình ngôn ngữ âm tiết modified Kneser–Ney, dùng log10 và lưu số đếm bằng JSON."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

try:
    from .v2paths import ROOT, assert_v2_path
except ImportError:
    from v2paths import ROOT, assert_v2_path

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
TOKEN_RE = re.compile(r"[^\W\d_]+|\d+|[^\w\s]|_", re.UNICODE)
State = tuple[str, ...]


def tokenize(text: str) -> list[str]:
    """Chuẩn hóa NFC, viết thường; tách chữ, dãy chữ số và từng dấu câu."""
    return TOKEN_RE.findall(unicodedata.normalize("NFC", text).lower())


def write_json(path: str | Path, data: Any) -> None:
    """Ghi đúng đường dẫn được yêu cầu, kiểm tra vùng v1 nếu nằm trong repo."""
    output = Path(path).resolve()
    if output.is_relative_to(ROOT):
        assert_v2_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        stream.write("\n")


class LanguageModel(Protocol):
    order: int

    def begin_state(self) -> State: ...

    def advance(self, state: State, token: str) -> tuple[State, float]: ...

    def score(self, text: str, bos: bool = True, eos: bool = True) -> float: ...


class NgramLM:
    """Xây mô hình Kneser–Ney cải biên với discount ước lượng từ số đếm, dùng 0.75 khi thiếu dữ liệu."""

    def __init__(self, order: int = 3) -> None:
        if order not in (3, 4):
            raise ValueError("order must be 3 or 4")
        self.order = order
        self.counts: list[Counter[State]] = [Counter() for _ in range(order + 1)]
        self.vocabulary: frozenset[str] = frozenset()
        self._totals: list[Counter[State]] = []
        self._backoff: list[dict[State, float]] = []
        self.discounts: list[tuple[float, float, float]] = []

    @classmethod
    def train(cls, lines: Iterable[str], order: int = 3) -> NgramLM:
        model = cls(order)
        raw: list[Counter[State]] = [Counter() for _ in range(order + 1)]
        n_lines = 0
        for line in lines:
            n_lines += 1
            words = [BOS, *tokenize(line), EOS]
            for size in range(1, order + 1):
                for start in range(len(words) - size + 1):
                    gram = tuple(words[start : start + size])
                    if gram != (BOS,):
                        raw[size][gram] += 1
        if not n_lines:
            raise ValueError("cannot train an LM on an empty iterable")
        model.counts[order] = raw[order]
        for size in range(1, order):
            continuation: Counter[State] = Counter()
            for gram in raw[size + 1]:
                continuation[gram[1:]] += 1
            for gram, count in raw[size].items():
                if gram[0] == BOS:
                    continuation[gram] = count
            model.counts[size] = continuation
        model.counts[1][(UNK,)] = 1
        model._prepare()
        return model

    @staticmethod
    def _discounts(counts: Counter[State]) -> tuple[float, float, float]:
        nr = Counter(counts.values())
        y = nr[1] / (nr[1] + 2 * nr[2]) if nr[1] else 0.0
        values = []
        for r in (1, 2, 3):
            value = r - (r + 1) * y * nr[r + 1] / nr[r] if y and nr[r] and nr[r + 1] else 0.75
            values.append(min(r - 1e-8, max(1e-8, value)))
        return values[0], values[1], values[2]

    def _prepare(self) -> None:
        self.vocabulary = frozenset(gram[0] for gram in self.counts[1])
        self.discounts = [(0.0, 0.0, 0.0)] + [
            self._discounts(self.counts[size]) for size in range(1, self.order + 1)
        ]
        self._totals = [Counter() for _ in range(self.order + 1)]
        self._backoff = [{} for _ in range(self.order + 1)]
        for size in range(2, self.order + 1):
            removed: dict[State, float] = defaultdict(float)
            for gram, count in self.counts[size].items():
                context = gram[:-1]
                self._totals[size][context] += count
                removed[context] += self.discounts[size][min(count, 3) - 1]
            self._backoff[size] = {
                context: mass / self._totals[size][context] for context, mass in removed.items()
            }
        self._unigram_total = sum(self.counts[1].values())

    def _word(self, token: str) -> str:
        token = unicodedata.normalize("NFC", token).lower()
        return token if token in self.vocabulary or token == BOS else UNK

    def probability(self, token: str, context: Sequence[str] = ()) -> float:
        """P(token | context), chuẩn hóa trên vocabulary (gồm EOS và UNK, trừ BOS)."""
        if not self.vocabulary:
            raise ValueError("LM is not trained")
        word = self._word(token)
        if word == BOS:
            return 0.0
        history = tuple(self._word(w) for w in context)[-(self.order - 1) :]
        probability = self.counts[1][(word,)] / self._unigram_total
        for size in range(2, len(history) + 2):
            prefix = history[-(size - 1) :]
            total = self._totals[size][prefix]
            if total:
                count = self.counts[size][(*prefix, word)]
                discount = self.discounts[size][min(count, 3) - 1] if count else 0.0
                probability = max(count - discount, 0.0) / total + (
                    self._backoff[size][prefix] * probability
                )
        return probability

    def log_prob(self, token: str, context: Sequence[str] = ()) -> float:
        probability = self.probability(token, context)
        return math.log10(probability) if probability else -math.inf

    def begin_state(self) -> State:
        return (BOS,)

    def advance(self, state: State, token: str) -> tuple[State, float]:
        return (*state, self._word(token))[-(self.order - 1) :], self.log_prob(token, state)

    def score(self, text: str, bos: bool = True, eos: bool = True) -> float:
        state = self.begin_state() if bos else ()
        score = 0.0
        for word in tokenize(text) + ([EOS] if eos else []):
            state, value = self.advance(state, word)
            score += value
        return score

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "pham-mkn-1",
            "order": self.order,
            "counts": [
                [[list(gram), count] for gram, count in sorted(self.counts[size].items())]
                for size in range(1, self.order + 1)
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NgramLM:
        if data.get("format") != "pham-mkn-1":
            raise ValueError("unsupported LM format")
        model = cls(data["order"])
        if len(data["counts"]) != model.order:
            raise ValueError("invalid LM count orders")
        for size, rows in enumerate(data["counts"], 1):
            for gram, count in rows:
                if len(gram) != size or not isinstance(count, int) or count <= 0:
                    raise ValueError("invalid n-gram count")
                model.counts[size][tuple(gram)] = count
        if not model.counts[1] or (UNK,) not in model.counts[1]:
            raise ValueError("missing unigram distribution")
        model._prepare()
        return model

    def save(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> NgramLM:
        with Path(path).open(encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))


class KenLMLanguageModel:
    """Bộ nối KenLM tùy chọn, dùng cùng dạng trạng thái với LM Python."""

    def __init__(self, path: str | Path) -> None:
        import kenlm

        self.path = str(Path(path).resolve())
        self._kenlm = kenlm
        self.model = kenlm.Model(self.path)
        self.order = self.model.order
        if self.order not in (3, 4):
            raise ValueError("KenLM order must be 3 or 4")

    def begin_state(self) -> State:
        return (BOS,)

    def advance(self, state: State, token: str) -> tuple[State, float]:
        previous = self._kenlm.State()
        if state and state[0] == BOS:
            self.model.BeginSentenceWrite(previous)
            words = state[1:]
        else:
            self.model.NullContextWrite(previous)
            words = state
        for word in words:
            following = self._kenlm.State()
            self.model.BaseScore(previous, word, following)
            previous = following
        following = self._kenlm.State()
        word = unicodedata.normalize("NFC", token).lower()
        value = self.model.BaseScore(previous, word, following)
        canonical = word if word in self.model else UNK
        return (*state, canonical)[-(self.order - 1) :], value

    def score(self, text: str, bos: bool = True, eos: bool = True) -> float:
        return self.model.score(" ".join(tokenize(text)), bos=bos, eos=eos)


def load_lm(path: str | Path | None, fallback: NgramLM) -> LanguageModel:
    """Dùng ARPA/binary khi có KenLM; nếu thiếu module, dùng LM Python đã huấn luyện."""
    if path is None:
        return fallback
    try:
        import kenlm  # noqa: F401
    except ImportError:
        return fallback
    return KenLMLanguageModel(path)
