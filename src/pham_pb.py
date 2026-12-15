"""Các baseline phục hồi dấu dựa trên phương pháp Pham, Tran, Nguyen (2013).

PB-Pham dùng cụm đơn điệu tối đa bốn âm tiết, xác suất dịch hai chiều và LM
3/4-gram. +Dict gán xác suất 1 cho mục từ điển (không phải ràng buộc cứng).
LM-viAccent dùng Viterbi chính xác; OCR thêm thưởng giữ nguyên dạng nguồn.
Đây là triển khai dựa trên phương pháp, không phải tái hiện Moses của bài.

API: PhamPB.train(lines, order=3, dictionary=[("loi nhuan", "lợi nhuận")]);
model.decode(line, system="pb"/"lm"/"ocr"); model.tune(dev_pairs, system="ocr").
CLI: python src/pham_pb.py {train,tune,decode,eval} --help. Dữ liệu JSONL dùng
target để train, source/target để tune/eval; decode nhận text hoặc source JSONL.
Mọi đầu ra đều cần đường dẫn tường minh; model JSON chứa cả LM dự phòng.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

try:
    from .metrics import strip_vi_diacritics
    from .ngram_lm import (
        EOS, TOKEN_RE, KenLMLanguageModel, LanguageModel, NgramLM, State,
        load_lm, tokenize, write_json,
    )
    from .v2paths import ROOT, assert_v2_path
except ImportError:
    from metrics import strip_vi_diacritics
    from ngram_lm import (
        EOS, TOKEN_RE, KenLMLanguageModel, LanguageModel, NgramLM, State,
        load_lm, tokenize, write_json,
    )
    from v2paths import ROOT, assert_v2_path

FEATURES = ("forward", "reverse", "phrase", "lm", "keep")
DEFAULT_WEIGHTS = {"forward": 1.0, "reverse": 1.0, "phrase": -0.2, "lm": 0.5, "keep": 0.0}
SYSTEMS = ("pb", "lm", "ocr")


def _base(token: str) -> str:
    return strip_vi_diacritics(token)


def _aligned(source: Sequence[str], target: Sequence[str]) -> bool:
    return len(source) == len(target) and all(
        _base(s) == _base(t) and (s.isalpha() or s == t)
        for s, t in zip(source, target)
    )


def _render(text: str, words: Sequence[str]) -> str:
    original = unicodedata.normalize("NFC", text)
    matches = list(TOKEN_RE.finditer(original))
    if len(matches) != len(words):
        raise ValueError("decoder changed token count")
    pieces: list[str] = []
    end = 0
    for match, word in zip(matches, words):
        source = match.group()
        if not _aligned([source.lower()], [word]):
            raise ValueError("decoder changed base letters or a protected token")
        pieces.append(original[end : match.start()])
        pieces.append("".join(
            char.upper() if old.isupper() else char
            for old, char in zip(source, word, strict=True)
        ))
        end = match.end()
    pieces.append(original[end:])
    return "".join(pieces)


@dataclass(frozen=True)
class Phrase:
    target: tuple[str, ...]
    forward: float
    reverse: float
    dictionary: bool = False


@dataclass(frozen=True)
class _Hypothesis:
    score: float
    words: tuple[str, ...]


class PhamPB:
    """Bảng cụm từ, lưới ứng viên và giải mã dùng chung một LM âm tiết."""

    def __init__(
        self,
        lm: NgramLM,
        max_phrase: int = 4,
        beam_size: int = 64,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        if not 1 <= max_phrase <= 4 or beam_size < 1:
            raise ValueError("max_phrase must be 1..4 and beam_size must be positive")
        self.builtin_lm = lm
        self.lm: LanguageModel = lm
        self.max_phrase = max_phrase
        self.beam_size = beam_size
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights is not None:
            self._set_weights(weights)
        self.phrase_table: dict[tuple[str, ...], list[Phrase]] = {}
        self.candidates: dict[str, set[str]] = {}
        self.dictionary_candidates: dict[str, set[str]] = {}

    def _set_weights(self, weights: Mapping[str, float]) -> None:
        if set(weights) - set(FEATURES) or not all(math.isfinite(v) for v in weights.values()):
            raise ValueError("unknown feature or nonfinite weight")
        self.weights.update(weights)

    @classmethod
    def train(
        cls,
        lines: Iterable[str],
        order: int = 3,
        max_phrase: int = 4,
        beam_size: int = 64,
        dictionary: Iterable[tuple[str, str]] = (),
        weights: Mapping[str, float] | None = None,
    ) -> PhamPB:
        return cls.from_pairs(
            ((strip_vi_diacritics(line), line) for line in lines),
            order=order, max_phrase=max_phrase, beam_size=beam_size,
            dictionary=dictionary, weights=weights,
        )

    @classmethod
    def from_pairs(
        cls,
        pairs: Iterable[tuple[str, str]],
        order: int = 3,
        max_phrase: int = 4,
        beam_size: int = 64,
        dictionary: Iterable[tuple[str, str]] = (),
        weights: Mapping[str, float] | None = None,
    ) -> PhamPB:
        if not 1 <= max_phrase <= 4:
            raise ValueError("max_phrase must be 1..4")
        counts: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
        source_totals: Counter[tuple[str, ...]] = Counter()
        target_totals: Counter[tuple[str, ...]] = Counter()
        forms: dict[str, set[str]] = defaultdict(set)
        targets = []
        for source_line, target_line in pairs:
            source, target = tokenize(source_line), tokenize(target_line)
            if source != [_base(word) for word in target] or not _aligned(source, target):
                raise ValueError("training pairs must be aligned stripped/original lines")
            targets.append(target_line)
            for word in target:
                if word.isalpha():
                    forms[_base(word)].add(word)
            for start in range(len(source)):
                for size in range(1, min(max_phrase, len(source) - start) + 1):
                    f = tuple(source[start : start + size])
                    e = tuple(target[start : start + size])
                    counts[f, e] += 1
                    source_totals[f] += 1
                    target_totals[e] += 1
        model = cls(NgramLM.train(targets, order), max_phrase, beam_size, weights)
        table: dict[tuple[str, ...], list[Phrase]] = defaultdict(list)
        for (f, e), count in sorted(counts.items()):
            table[f].append(Phrase(
                e, math.log10(count / source_totals[f]), math.log10(count / target_totals[e])
            ))
        model.phrase_table = dict(table)
        model.candidates = dict(forms)
        model.add_dictionary(dictionary)
        return model

    def add_dictionary(self, entries: Iterable[tuple[str, str]]) -> None:
        """Thêm ứng viên từ điển với hai xác suất dịch bằng 1, giữ nguyên số đếm train."""
        for stripped, accented in entries:
            source, target = tuple(tokenize(stripped)), tuple(tokenize(accented))
            if not 1 <= len(source) <= self.max_phrase:
                raise ValueError("dictionary phrase length must be 1..max_phrase")
            if source != tuple(_base(w) for w in target) or not _aligned(source, target):
                raise ValueError("dictionary entries must preserve base letters and protected tokens")
            options = self.phrase_table.setdefault(source, [])
            options[:] = [p for p in options if not (p.target == target and p.dictionary)]
            # Giữ mục train để có thể tắt từ điển khi chạy ablation.
            options.append(Phrase(target, 0.0, 0.0, True))
            options.sort(key=lambda p: (p.target, p.dictionary))
            for word in target:
                if word.isalpha():
                    self.dictionary_candidates.setdefault(_base(word), set()).add(word)

    def use_kenlm(self, path: str | Path | None) -> None:
        self.lm = load_lm(path, self.builtin_lm)

    def _options(
        self, source: list[str], start: int, system: str, use_dictionary: bool,
    ) -> Iterable[tuple[int, Phrase]]:
        if system == "lm":
            word = source[start]
            forms = {word}
            if word.isalpha():
                forms.update(self.candidates.get(_base(word), ()))
                if use_dictionary:
                    forms.update(self.dictionary_candidates.get(_base(word), ()))
            for form in sorted(forms):
                yield 1, Phrase((form,), 0.0, 0.0)
            return
        has_single = False
        for size in range(1, min(self.max_phrase, len(source) - start) + 1):
            segment = source[start : start + size]
            key = tuple(_base(word) for word in segment)
            options = self.phrase_table.get(key, ())
            dict_targets = {p.target for p in options if p.dictionary and use_dictionary}
            for phrase in options:
                if phrase.dictionary and not use_dictionary:
                    continue
                if not phrase.dictionary and phrase.target in dict_targets:
                    continue
                if _aligned(segment, phrase.target):
                    has_single |= size == 1
                    yield size, phrase
        if system == "ocr" or not has_single:
            yield 1, Phrase((source[start],), 0.0, 0.0)

    def decode(self, text: str, system: str = "pb", use_dictionary: bool = True) -> str:
        """Stacks theo vị trí, gộp theo trạng thái LM; LM-only không cắt beam."""
        if system not in SYSTEMS:
            raise ValueError(f"system must be one of {SYSTEMS}")
        source = tokenize(text)
        if not source:
            return unicodedata.normalize("NFC", text)
        stacks: list[dict[State, _Hypothesis]] = [{} for _ in range(len(source) + 1)]
        stacks[0][self.lm.begin_state()] = _Hypothesis(0.0, ())
        for start in range(len(source)):
            active = sorted(stacks[start].items(), key=lambda item: (-item[1].score, item[1].words))
            if system != "lm":
                active = active[: self.beam_size]
            options = list(self._options(source, start, system, use_dictionary))
            for state, hypothesis in active:
                for size, phrase in options:
                    following, lm_score = state, 0.0
                    for word in phrase.target:
                        following, value = self.lm.advance(following, word)
                        lm_score += value
                    if system == "lm":
                        score = hypothesis.score + lm_score
                    else:
                        score = hypothesis.score + (
                            self.weights["forward"] * phrase.forward
                            + self.weights["reverse"] * phrase.reverse
                            + self.weights["phrase"]
                            + self.weights["lm"] * lm_score
                            + (self.weights["keep"] * sum(
                                a == b for a, b in zip(source[start : start + size], phrase.target)
                            ) if system == "ocr" else 0.0)
                        )
                    new = _Hypothesis(score, hypothesis.words + phrase.target)
                    destination = stacks[start + size]
                    old = destination.get(following)
                    if old is None or (-new.score, new.words) < (-old.score, old.words):
                        destination[following] = new
            # Các stack đã mở rộng không còn cần thiết cho đường đi tiếp theo.
            stacks[start].clear()
        final = []
        for state, hypothesis in stacks[-1].items():
            _, end_score = self.lm.advance(state, EOS)
            weight = 1.0 if system == "lm" else self.weights["lm"]
            final.append(_Hypothesis(hypothesis.score + weight * end_score, hypothesis.words))
        best = min(final, key=lambda hyp: (-hyp.score, hyp.words))
        return _render(text, best.words)

    def tune(
        self,
        pairs: Iterable[tuple[str, str]],
        system: str = "pb",
        grid: Sequence[float] = (-2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0),
        passes: int = 4,
        seed: int = 13,
        use_dictionary: bool = True,
    ) -> dict[str, Any]:
        """Leo đồi tọa độ: tái giải mã tại mỗi điểm lưới, EM rồi accuracy âm tiết."""
        if system not in ("pb", "ocr") or passes < 1 or not grid:
            raise ValueError("tuning requires pb/ocr, positive passes and a nonempty grid")
        if not all(math.isfinite(value) for value in grid):
            raise ValueError("grid weights must be finite")
        dev = list(pairs)
        if not dev:
            raise ValueError("empty development set")
        sources, targets = map(list, zip(*dev))

        def objective() -> tuple[float, float]:
            predictions = [self.decode(line, system, use_dictionary) for line in sources]
            return line_exact_match(predictions, targets), syllable_accuracy(predictions, targets)

        initial = best = objective()
        rng = random.Random(seed)
        features = list(FEATURES if system == "ocr" else FEATURES[:-1])
        history = [list(best)]
        for _ in range(passes):
            rng.shuffle(features)
            improved = False
            for feature in features:
                current = chosen = self.weights[feature]
                for value in sorted(set([current, *grid])):
                    self.weights[feature] = value
                    candidate = objective()
                    if candidate > best:
                        best, chosen = candidate, value
                        improved = True
                self.weights[feature] = chosen
            history.append(list(best))
            if not improved:
                break
        return {"initial": list(initial), "best": list(best), "weights": dict(self.weights),
                "history": history, "seed": seed}

    def save(self, path: str | Path) -> None:
        data = {
            "format": "pham-pb-1", "lm": self.builtin_lm.to_dict(),
            "kenlm": self.lm.path if isinstance(self.lm, KenLMLanguageModel) else None,
            "max_phrase": self.max_phrase, "beam_size": self.beam_size, "weights": self.weights,
            "phrases": [
                [list(source), list(p.target), p.forward, p.reverse, p.dictionary]
                for source, entries in sorted(self.phrase_table.items())
                for p in sorted(entries, key=lambda p: (p.target, p.dictionary))
            ],
            "candidates": {k: sorted(v) for k, v in sorted(self.candidates.items())},
            "dictionary_candidates": {
                k: sorted(v) for k, v in sorted(self.dictionary_candidates.items())
            },
        }
        write_json(path, data)

    @classmethod
    def load(cls, path: str | Path) -> PhamPB:
        with Path(path).open(encoding="utf-8") as stream:
            data = json.load(stream)
        if data.get("format") != "pham-pb-1":
            raise ValueError("unsupported phrase model format")
        model = cls(NgramLM.from_dict(data["lm"]), data["max_phrase"], data["beam_size"],
                    data["weights"])
        for source, target, forward, reverse, dictionary in data["phrases"]:
            if not 1 <= len(source) <= model.max_phrase or not _aligned(source, target):
                raise ValueError("invalid phrase alignment")
            model.phrase_table.setdefault(tuple(source), []).append(
                Phrase(tuple(target), forward, reverse, dictionary)
            )
        model.candidates = {k: set(v) for k, v in data["candidates"].items()}
        model.dictionary_candidates = {k: set(v) for k, v in data["dictionary_candidates"].items()}
        for table in (model.candidates, model.dictionary_candidates):
            if any(_base(form) != base for base, forms in table.items() for form in forms):
                raise ValueError("candidate changes base letters")
        model.use_kenlm(data["kenlm"])
        return model


def _check_lines(predictions: Sequence[str], targets: Sequence[str]) -> None:
    if len(predictions) != len(targets):
        raise ValueError("line counts differ")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _syllables(text: str) -> list[str]:
    # Độ chính xác âm tiết phân biệt hoa/thường, bỏ số và dấu câu.
    return [w for w in TOKEN_RE.findall(_nfc(text)) if w.isalpha()]


def line_exact_match(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Tỷ lệ dòng bằng nhau sau NFC; giữ khác biệt hoa/thường và khoảng trắng."""
    _check_lines(predictions, targets)
    return sum(_nfc(p) == _nfc(t) for p, t in zip(predictions, targets)) / len(targets) if targets else 0.0


def syllable_accuracy(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Accuracy theo vị trí; âm tiết thêm/thiếu đều tính sai."""
    _check_lines(predictions, targets)
    correct = total = 0
    for pred, target in zip(predictions, targets):
        for p, t in zip_longest(_syllables(pred), _syllables(target)):
            total += 1
            correct += p == t
    return correct / total if total else 0.0


def ambiguous_syllable_accuracy(
    predictions: Sequence[str], targets: Sequence[str], candidates: Mapping[str, Iterable[str]],
) -> float:
    """Chỉ chấm chữ gốc có nhiều hơn một dạng có dấu trong train, không tính Dict."""
    _check_lines(predictions, targets)
    ambiguous = {base for base, forms in candidates.items() if len(set(forms)) > 1}
    correct = total = 0
    for pred, target in zip(predictions, targets):
        for p, t in zip_longest(_syllables(pred), _syllables(target)):
            if t is not None and _base(t.lower()) in ambiguous:
                total += 1
                correct += p == t
    return correct / total if total else 0.0


def changed_base_letter_rate(predictions: Sequence[str], sources: Sequence[str]) -> float:
    """Tỷ lệ âm tiết đổi chữ gốc (không tính hoa/thường), kể cả thêm/thiếu."""
    _check_lines(predictions, sources)
    changed = total = 0
    for pred, source in zip(predictions, sources):
        for p, s in zip_longest(_syllables(pred), _syllables(source)):
            total += 1
            changed += p is None or s is None or _base(p.lower()) != _base(s.lower())
    return changed / total if total else 0.0


def corpus_bleu(predictions: Sequence[str], targets: Sequence[str]) -> float:
    """Tính corpus BLEU-4 một tham chiếu, không smoothing, với trọng số bằng nhau cho bốn bậc."""
    _check_lines(predictions, targets)
    matches, totals = [0] * 4, [0] * 4
    predicted_length = reference_length = 0
    for pred, target in zip(predictions, targets):
        p, t = TOKEN_RE.findall(_nfc(pred)), TOKEN_RE.findall(_nfc(target))
        predicted_length += len(p)
        reference_length += len(t)
        for n in range(1, 5):
            pc = Counter(tuple(p[i : i + n]) for i in range(len(p) - n + 1))
            tc = Counter(tuple(t[i : i + n]) for i in range(len(t) - n + 1))
            matches[n - 1] += sum((pc & tc).values())
            totals[n - 1] += sum(pc.values())
    precisions = [m / t if t else 0.0 for m, t in zip(matches, totals)]
    if not predicted_length or not precisions or min(precisions) == 0:
        return 0.0
    bp = math.exp(min(0.0, 1 - reference_length / predicted_length))
    return bp * math.exp(sum(math.log(p) for p in precisions) / len(precisions))


def evaluate(
    predictions: Sequence[str], targets: Sequence[str], sources: Sequence[str],
    candidates: Mapping[str, Iterable[str]],
) -> dict[str, float]:
    _check_lines(predictions, sources)
    return {
        "line_exact_match": line_exact_match(predictions, targets),
        "syllable_accuracy": syllable_accuracy(predictions, targets),
        "ambiguous_syllable_accuracy": ambiguous_syllable_accuracy(predictions, targets, candidates),
        "changed_base_letter_rate": changed_base_letter_rate(predictions, sources),
        "bleu": corpus_bleu(predictions, targets),
    }


def _records(path: str | Path) -> Iterable[dict[str, Any]]:
    is_jsonl = Path(path).suffix.lower() in (".jsonl", ".json")
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            line = line.rstrip("\r\n")
            if not is_jsonl:
                yield {"source": line, "target": line}
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: invalid JSON") from error
            if isinstance(record, str):
                record = {"target": record}
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: expected JSON object or string")
            yield record


def _field(record: Mapping[str, Any], name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str):
        raise ValueError(f"record needs string field {name!r}")
    return value


def _dev_pairs(path: str | Path, system: str) -> list[tuple[str, str]]:
    pairs = []
    for record in _records(path):
        target = _field(record, "target")
        source = record.get("source")
        if source is None:
            if system == "ocr":
                raise ValueError("OCR tuning/evaluation requires source and target pairs")
            source = strip_vi_diacritics(target)
        if not isinstance(source, str):
            raise ValueError("source must be a string")
        if Path(path).suffix.lower() not in (".jsonl", ".json"):
            if system == "ocr":
                raise ValueError("OCR tuning/evaluation requires JSONL source/target pairs")
            source = strip_vi_diacritics(target)
        pairs.append((source, target))
    return pairs


def _dictionary(path: str | Path) -> list[tuple[str, str]]:
    """Từ điển JSONL {source,target} hoặc TSV stripped<TAB>accented."""
    if Path(path).suffix.lower() in (".jsonl", ".json"):
        return [(_field(row, "source"), _field(row, "target")) for row in _records(path)]
    with Path(path).open(encoding="utf-8-sig") as stream:
        entries = []
        for line in stream:
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 2:
                raise ValueError("dictionary text must contain stripped<TAB>accented")
            entries.append((fields[0], fields[1]))
        return entries


def _output(path: str | Path) -> Path:
    output = Path(path).resolve()
    if output.is_relative_to(ROOT):
        assert_v2_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train from target text/JSONL")
    train.add_argument("--input", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--order", type=int, choices=(3, 4), default=3)
    train.add_argument("--max-phrase", type=int, choices=range(1, 5), default=4)
    train.add_argument("--dictionary")
    train.add_argument("--kenlm", help="optional ARPA/binary; built-in LM if kenlm is unavailable")
    train.add_argument("--beam-size", type=int, default=64)
    for command in ("tune", "decode", "eval"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--model", required=True)
        cmd.add_argument("--input", required=True)
        cmd.add_argument("--output", required=True)
        cmd.add_argument("--system", choices=SYSTEMS, default="pb")
        cmd.add_argument("--without-dictionary", action="store_true")
        cmd.add_argument("--kenlm")
        cmd.add_argument("--beam-size", type=int)
        if command == "tune":
            cmd.add_argument("--passes", type=int, default=4)
            cmd.add_argument("--seed", type=int, default=13)
            cmd.add_argument("--grid", type=float, nargs="+",
                             default=[-2, -1, -0.5, 0, 0.25, 0.5, 1, 2, 4])
            cmd.add_argument("--report", help="optional JSON tuning report path")
    args = parser.parse_args(argv)
    # Kiểm tra mọi đích trước khi mở dữ liệu hoặc thực hiện huấn luyện.
    _output(args.output)
    if getattr(args, "report", None):
        _output(args.report)
    if args.command == "train":
        model = PhamPB.train(
            (_field(row, "target") for row in _records(args.input)), order=args.order,
            max_phrase=args.max_phrase, beam_size=args.beam_size,
            dictionary=_dictionary(args.dictionary) if args.dictionary else (),
        )
        model.use_kenlm(args.kenlm)
        model.save(args.output)
        return
    model = PhamPB.load(args.model)
    if args.kenlm:
        model.use_kenlm(args.kenlm)
    if args.beam_size is not None:
        if args.beam_size < 1:
            parser.error("--beam-size must be positive")
        model.beam_size = args.beam_size
    use_dictionary = not args.without_dictionary
    if args.command == "tune":
        report = model.tune(_dev_pairs(args.input, args.system), args.system, args.grid,
                            args.passes, args.seed, use_dictionary)
        model.save(args.output)
        if args.report:
            write_json(args.report, report)
    elif args.command == "eval":
        pairs = _dev_pairs(args.input, args.system)
        sources, targets = [p[0] for p in pairs], [p[1] for p in pairs]
        predictions = [model.decode(source, args.system, use_dictionary) for source in sources]
        write_json(args.output, evaluate(predictions, targets, sources, model.candidates))
    else:
        jsonl = Path(args.output).suffix.lower() in (".jsonl", ".json")
        with _output(args.output).open("w", encoding="utf-8", newline="\n") as stream:
            for record in _records(args.input):
                prediction = model.decode(_field(record, "source"), args.system, use_dictionary)
                if jsonl:
                    stream.write(json.dumps({**record, "prediction": prediction}, ensure_ascii=False)
                                 + "\n")
                else:
                    stream.write(prediction + "\n")


if __name__ == "__main__":
    main()
