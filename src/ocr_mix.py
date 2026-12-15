#!/usr/bin/env python3
"""v2 · Thành phần dữ liệu chế độ OCR (kế hoạch v2 mục 4.3).

Đầu vào là cặp Tesseract thật do `datagen_v2 generate` sinh từ dòng gốc đã lọc rò rỉ
(FIN_OCRFIX_DATA/v2/pairs/<doc_id>.jsonl, dòng gốc ở FIN_OCRFIX_DATA/v2/base_decontam). Thành
phần mỗi (tập, ngôn ngữ), cố định trước khi xem kết quả:
- real_v1, real_rand: mọi cặp thật của hai biến thể; cộng lại đúng 77% tổng.
- synthetic: 15% tổng. Nguồn OCR của một cặp thật (lấy mẫu không hoàn lại theo thứ hạng
  sha256("<seed>:synthetic:<tập>:<ngôn ngữ>:<id>")) được chồng thêm nhiễu văn bản theo ma trận nhầm
  lẫn học từ cặp thật của train cùng ngôn ngữ; đích giữ nguyên.
- control: 8% tổng. Dòng gốc đã chọn được chèn đúng một lỗi bằng luật của fingram_build.rule_edits
  (không chạm số, đơn vị, tên riêng, thuật ngữ); luật được lấy xoay vòng theo thứ tự có seed, mỗi
  lượt một dòng chưa dùng có thứ hạng cao nhất mà luật áp được. Dòng có bit cuối của
  sha256("<seed>:control-noise:<id>") bằng 1 được thêm nhiễu văn bản tổng hợp. Đích là chính dòng
  có lỗi.
- Không có phần bỏ dấu toàn phần (thuộc RQ3b), phần dòng ngắn, ô bảng hay tập sửa lỗi chính tả
  công khai; tỷ lệ dòng nguồn trùng đích để tự nhiên và được báo cáo theo từng ô.
- Chữ ghép U+FB00–FB06 của lớp văn bản PDF (ﬁ, ﬂ, ...) được đổi thành chữ thường trong mọi đích
  và trong nguồn của dòng đối chứng (lấy từ lớp văn bản), trước khi chọn luật; chuỗi OCR giữ
  nguyên. Không tập đánh giá nào có các ký tự này.

Ma trận nhầm lẫn: căn chỉnh Levenshtein giữa đích và nguồn của mọi cặp thật train, chỉ giữ bốn
nhóm lỗi của kế hoạch. Tỷ lệ là số lần trên số cơ hội phía đích:
- diacritic: chữ cái bị thay bằng chữ cùng chữ gốc khác dấu (đ tính chữ gốc d), trên số lần xuất
  hiện của chữ đó.
- digit_letter: O/o/0, l/I/i/|/1, S/s/5, B/8 nhầm lẫn trong token có chữ số, trên số lần xuất hiện
  của ký tự trong token có chữ số.
- split: chèn khoảng trắng giữa hai chữ cái của một từ, trên số khe giữa hai chữ cái liền nhau.
- merge: mất khoảng trắng giữa hai token, trên số khoảng trắng.
- punct: chèn dấu câu lạc ở cuối token, trên số token; phân bố theo ký tự.
Khi sinh, mỗi cơ hội trên chuỗi nguồn được kích hoạt độc lập với đúng tỷ lệ đã học; nếu không có
cơ hội nào được kích hoạt, một cơ hội được chọn với xác suất tỷ lệ với tỷ lệ của nó, nên mỗi dòng
có ít nhất một lỗi tổng hợp. Mỗi vị trí ký tự nhận tối đa một lỗi.

Lệnh con:
- confusion: học ma trận nhầm lẫn từ cặp thật train, ghi data/v2/ocr_confusion.json.
- compose: ghi data/v2/{train,valtrain}_ocr_mix_{vi,en}.jsonl (id, nguồn, đích, nguồn gốc),
  data/v2/ocr_mix_summary.json (thành phần, tỷ lệ trùng theo ô, CER, kiểm tra id) và
  data/v2/pairs_manifest.json (sha256 của mọi file cặp).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from decontam import LIGATURES, fold_ligatures
from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
PAIRS = DATA_ROOT / "v2" / "pairs"
BASE = DATA_ROOT / "v2" / "base_decontam"
LANGS = ("vi", "en")
SPLITS = {"train": "train", "val_train": "valtrain"}
SEED = 42
SHARES = {"real": 0.77, "synthetic": 0.15, "control": 0.08}
DIGIT_LETTER = {
    "0": "Oo", "O": "0", "o": "0",
    "1": "lIi|", "l": "1", "I": "1", "i": "1", "|": "1",
    "5": "Ss", "S": "5", "s": "5",
    "8": "B", "B": "8",
}
KINDS = ("diacritic", "digit_letter", "split", "merge", "punct")
CONFUSION_RULE = {
    "alignment": "rapidfuzz Levenshtein.editops(target, source)",
    "diacritic": "letter replaced by a letter with the same base letter (d for đ); rate per "
                 "occurrence of the target letter",
    "digit_letter": "O/o/0, l/I/i/|/1, S/s/5, B/8 inside a whitespace token containing a digit; "
                    "rate per occurrence of the target character in such tokens",
    "split": "space inserted between two letters; rate per letter-letter gap",
    "merge": "space deleted; rate per space",
    "punct": "punctuation inserted at a token end; rate per token, by character",
    "sampling": "each opportunity fires independently at its rate; if none fires one is drawn "
                "with probability proportional to its rate; at most one edit per position",
}
TOKEN = re.compile(r"\S+")


def nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        return {nfc(key): nfc(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [nfc(item) for item in value]
    return value


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> tuple[int, str]:
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    digest = hashlib.sha256()
    count = 0
    with temporary.open("wb") as stream:
        for row in rows:
            data = (json.dumps(nfc(row), ensure_ascii=False) + "\n").encode("utf-8")
            stream.write(data)
            digest.update(data)
            count += 1
    temporary.replace(path)
    return count, digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes((json.dumps(nfc(payload), ensure_ascii=False, indent=2) + "\n")
                          .encode("utf-8"))
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank(seed: int, *parts: str) -> str:
    return hashlib.sha256(":".join([str(seed), *parts]).encode("utf-8")).hexdigest()


def base_letter(char: str) -> str:
    """Chữ gốc không dấu (đ, Đ thành d, D)."""
    if char in "đĐ":
        return "d" if char == "đ" else "D"
    decomposed = unicodedata.normalize("NFD", char)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def is_diacritic_pair(target: str, source: str) -> bool:
    return (target != source and target.isalpha() and source.isalpha()
            and base_letter(target) == base_letter(source))


def is_punct(char: str) -> bool:
    return unicodedata.category(char).startswith("P")


def numeric_mask(text: str) -> list[bool]:
    """True tại mọi ký tự thuộc token (tách theo khoảng trắng) có chữ số."""
    mask = [False] * len(text)
    for match in TOKEN.finditer(text):
        if any(char.isdigit() for char in match.group()):
            for i in range(match.start(), match.end()):
                mask[i] = True
    return mask


def letter_gaps(text: str) -> int:
    return sum(1 for i in range(1, len(text)) if text[i - 1].isalpha() and text[i].isalpha())


class ConfusionCounter:
    """Đếm lỗi và cơ hội của bốn nhóm từ các cặp (đích, nguồn)."""

    def __init__(self) -> None:
        self.errors: dict[str, Counter] = {kind: Counter() for kind in KINDS}
        self.opportunities: dict[str, Counter] = {"char": Counter(), "numeric_char": Counter(),
                                                  "gap": Counter(), "space": Counter(),
                                                  "token": Counter()}
        self.pairs = 0

    def add(self, target: str, source: str) -> None:
        self.pairs += 1
        mask = numeric_mask(target)
        for i, char in enumerate(target):
            if char.isalpha():
                self.opportunities["char"][char] += 1
            if mask[i] and char in DIGIT_LETTER:
                self.opportunities["numeric_char"][char] += 1
            if char == " ":
                self.opportunities["space"][" "] += 1
        self.opportunities["gap"]["gap"] += letter_gaps(target)
        self.opportunities["token"]["token"] += len(target.split())
        for op in Levenshtein.editops(target, source):
            if op.tag == "replace":
                t, s = target[op.src_pos], source[op.dest_pos]
                if is_diacritic_pair(t, s):
                    self.errors["diacritic"][t + s] += 1
                elif mask[op.src_pos] and s in DIGIT_LETTER.get(t, ""):
                    self.errors["digit_letter"][t + s] += 1
            elif op.tag == "delete" and target[op.src_pos] == " ":
                self.errors["merge"][" "] += 1
            elif op.tag == "insert":
                s = source[op.dest_pos]
                inside = (0 < op.src_pos < len(target) and target[op.src_pos - 1].isalpha()
                          and target[op.src_pos].isalpha())
                if s == " " and inside:
                    self.errors["split"][" "] += 1
                elif is_punct(s) and (op.src_pos == len(target) or target[op.src_pos] == " "):
                    self.errors["punct"][s] += 1

    def model(self) -> dict[str, Any]:
        def rates(errors: Counter, opportunities: Counter, key) -> dict[str, float]:
            return {pair: round(count / opportunities[key(pair)], 8)
                    for pair, count in sorted(errors.items()) if opportunities[key(pair)]}

        tokens = self.opportunities["token"]["token"]
        return {
            "pairs": self.pairs,
            "diacritic": rates(self.errors["diacritic"], self.opportunities["char"],
                               lambda pair: pair[0]),
            "digit_letter": rates(self.errors["digit_letter"], self.opportunities["numeric_char"],
                                  lambda pair: pair[0]),
            "split": round(self.errors["split"][" "] / max(1, self.opportunities["gap"]["gap"]), 8),
            "merge": round(self.errors["merge"][" "] / max(1, self.opportunities["space"][" "]),
                           8),
            "punct": {char: round(count / max(1, tokens), 8)
                      for char, count in sorted(self.errors["punct"].items())},
            "counts": {kind: sum(counter.values()) for kind, counter in self.errors.items()},
            "opportunities": {name: sum(counter.values())
                              for name, counter in self.opportunities.items()},
        }


def opportunities(text: str, model: dict[str, Any]) -> list[tuple[int, int, str, float, str]]:
    """Cơ hội lỗi trên chuỗi: (vị trí, số ký tự bị thay, chuỗi thay, xác suất, nhóm)."""
    by_source: dict[str, dict[str, list[tuple[str, float]]]] = {"diacritic": defaultdict(list),
                                                                 "digit_letter": defaultdict(list)}
    for kind in by_source:
        for pair, rate in model[kind].items():
            by_source[kind][pair[0]].append((pair[1], rate))
    mask = numeric_mask(text)
    found = []
    for i, char in enumerate(text):
        for replacement, rate in by_source["diacritic"].get(char, ()):
            found.append((i, 1, replacement, rate, "diacritic"))
        if mask[i]:
            for replacement, rate in by_source["digit_letter"].get(char, ()):
                found.append((i, 1, replacement, rate, "digit_letter"))
        if char == " " and model["merge"]:
            found.append((i, 1, "", model["merge"], "merge"))
        if i and text[i - 1].isalpha() and char.isalpha() and model["split"]:
            found.append((i, 0, " ", model["split"], "split"))
    for match in TOKEN.finditer(text):
        for char, rate in model["punct"].items():
            found.append((match.end(), 0, char, rate, "punct"))
    return found


def synthesize(text: str, model: dict[str, Any], rng: random.Random) -> tuple[str, list[str]]:
    """Chồng nhiễu tổng hợp lên chuỗi; trả về (chuỗi mới, các nhóm lỗi đã áp)."""
    candidates = opportunities(text, model)
    if not candidates:
        return text, []
    fired = [c for c in candidates if rng.random() < c[3]]
    if not fired:
        fired = [rng.choices(candidates, weights=[c[3] for c in candidates])[0]]
    used: set[int] = set()
    chosen = []
    for position, length, replacement, _, kind in sorted(fired, key=lambda c: (c[0], c[1])):
        span = set(range(position, position + max(1, length)))
        if span & used:
            continue
        used |= span
        chosen.append((position, length, replacement, kind))
    result = text
    for position, length, replacement, _ in sorted(chosen, reverse=True):
        result = result[:position] + replacement + result[position + length:]
    return " ".join(result.split()), [kind for _, _, _, kind in chosen]


def learn_confusion(pair_rows: Iterable[dict]) -> dict[str, Any]:
    counters = {lang: ConfusionCounter() for lang in LANGS}
    for row in pair_rows:
        counters[row["lang"]].add(row["target"], row["source"])
    return {lang: counter.model() for lang, counter in counters.items()}


def pick_controls(lines: Sequence[dict], lang: str, count: int, seed: int,
                  terms: Sequence[str]) -> list[tuple[dict, Any]]:
    """Chọn (dòng, chỉnh sửa) cho dòng đối chứng: xoay vòng luật theo thứ tự có seed."""
    from fingram_build import rule_edits

    ordered = sorted(lines, key=lambda line: rank(seed, "control", lang, line["base_id"]))
    by_rule: dict[str, list[tuple[dict, Any]]] = defaultdict(list)
    for line in ordered:
        for edit in rule_edits(line["target"], lang, terms):
            by_rule[edit.rule].append((line, edit))
    rules = sorted(by_rule, key=lambda rule: rank(seed, "control-rule", lang, rule))
    cursor = dict.fromkeys(rules, 0)
    used: set[str] = set()
    chosen: list[tuple[dict, Any]] = []
    while len(chosen) < count and rules:
        progressed = False
        for rule in list(rules):
            items = by_rule[rule]
            while cursor[rule] < len(items) and items[cursor[rule]][0]["base_id"] in used:
                cursor[rule] += 1
            if cursor[rule] >= len(items):
                rules.remove(rule)
                continue
            line, edit = items[cursor[rule]]
            used.add(line["base_id"])
            chosen.append((line, edit))
            progressed = True
            if len(chosen) >= count:
                break
        if not progressed:
            break
    return chosen


def mix_counts(real: int) -> dict[str, int]:
    total = real / SHARES["real"]
    return {"synthetic": round(total * SHARES["synthetic"]),
            "control": round(total * SHARES["control"])}


def real_row(pair: dict, split: str) -> dict:
    preset = pair["degradation"]["preset"]
    return {"id": pair["id"], "lang": pair["lang"], "split": split,
            "component": "real_rand" if pair["variant"] == "rand" else "real_v1",
            "preset": preset, "base_id": pair["base_id"], "company": pair["company"],
            "doc_id": pair["doc_id"], "section": pair["section"], "source": pair["source"],
            "target": fold_ligatures(pair["target"])}


def compose(pairs: Sequence[dict], lines: Sequence[dict], split: str, lang: str,
            model: dict[str, Any], seed: int, terms: Sequence[str]) -> list[dict]:
    """Các ví dụ chế độ OCR của một (tập, ngôn ngữ)."""
    from fingram_build import apply_edit

    rows = [real_row(pair, split) for pair in pairs]
    counts = mix_counts(len(rows))
    lines = [dict(line, target=fold_ligatures(line["target"])) for line in lines]
    picked = sorted(pairs, key=lambda p: rank(seed, "synthetic", split, lang, p["id"]))
    for pair in picked[:counts["synthetic"]]:
        rng = random.Random(rank(seed, "synthetic-noise", pair["id"]))
        source, kinds = synthesize(pair["source"], model, rng)
        rows.append({**real_row(pair, split), "id": f"{pair['id']}_syn",
                     "component": "synthetic", "source": source, "synthetic_edits": kinds})
    for line, edit in pick_controls(lines, lang, counts["control"], seed, terms):
        wrong = apply_edit(line["target"], edit)
        control_id = f"{line['base_id']}_ctl"
        noisy = int(rank(seed, "control-noise", control_id), 16) & 1
        source, kinds = wrong, []
        if noisy:
            source, kinds = synthesize(wrong, model,
                                       random.Random(rank(seed, "control-synth", control_id)))
        rows.append({"id": control_id, "lang": lang, "split": split, "component": "control",
                     "preset": "synthetic" if noisy else None, "base_id": line["base_id"],
                     "company": line["company"], "doc_id": line["doc_id"],
                     "section": line["section"], "source": source, "target": wrong,
                     "control_rule": edit.rule, "control_type": edit.type,
                     "synthetic_edits": kinds})
    return sorted(rows, key=lambda row: row["id"])


def cell_of(row: dict) -> str:
    if row["component"] == "real_v1":
        return f"real_v1/{row['preset']}"
    if row["component"] == "control":
        return "control/noisy" if row["preset"] else "control/clean"
    return row["component"]


def corpus_cer(rows: Sequence[dict]) -> float:
    edits = sum(Levenshtein.distance(r["source"], r["target"]) for r in rows)
    return round(edits / max(1, sum(len(r["target"]) for r in rows)), 6)


def mix_summary(rows: Sequence[dict]) -> dict[str, Any]:
    total = len(rows)
    components = Counter(row["component"] for row in rows)
    cells: dict[str, Any] = {}
    for cell in sorted({cell_of(row) for row in rows}):
        part = [row for row in rows if cell_of(row) == cell]
        cells[cell] = {"examples": len(part), "share": round(len(part) / total, 4),
                       "identity_share": round(sum(r["source"] == r["target"] for r in part)
                                               / len(part), 4),
                       "cer": corpus_cer(part)}
    synthetic = [row for row in rows if row.get("synthetic_edits")]
    return {
        "examples": total,
        "components": {name: {"examples": components[name],
                              "share": round(components[name] / total, 4)}
                       for name in ("real_v1", "real_rand", "synthetic", "control")},
        "real_share": round((components["real_v1"] + components["real_rand"]) / total, 4),
        "diacritic_strip_share": 0.0,
        "cells": cells,
        "identity_share": round(sum(r["source"] == r["target"] for r in rows) / total, 4),
        "synthetic_edit_kinds": dict(sorted(Counter(kind for row in synthetic
                                                    for kind in row["synthetic_edits"]).items())),
        "synthetic_edits_per_line": round(sum(len(r["synthetic_edits"]) for r in synthetic)
                                          / max(1, len(synthetic)), 3),
        "control_types": dict(sorted(Counter(r["control_type"] for r in rows
                                             if r["component"] == "control").items())),
        "control_rules": len({r["control_rule"] for r in rows if r["component"] == "control"}),
        "base_lines": len({r["base_id"] for r in rows}),
        "companies": len({r["company"] for r in rows}),
    }


PAIR_FIELDS = ("id", "base_id", "lang", "variant", "degradation", "company", "doc_id", "section",
               "source", "target")


def load_pairs(pairs_dir: Path, documents: Iterable[str]) -> dict[str, list[dict]]:
    """Cặp của từng tài liệu, chỉ giữ các trường cần cho thành phần (bỏ hộp từ, phiên bản)."""
    result = {}
    for doc_id in sorted(documents):
        rows = []
        for row in read_jsonl(pairs_dir / f"{doc_id}.jsonl"):
            slim = {key: row[key] for key in PAIR_FIELDS}
            slim["degradation"] = {"preset": row["degradation"]["preset"]}
            rows.append(slim)
        result[doc_id] = rows
    return result


def documents_by_split(base_dir: Path) -> dict[str, list[str]]:
    result: dict[str, list[str]] = defaultdict(list)
    for path in sorted(base_dir.glob("*.lines.jsonl")):
        with path.open(encoding="utf-8") as stream:
            first = json.loads(stream.readline())
        result[first["split"]].append(path.name[:-len(".lines.jsonl")])
    return dict(result)


def command_confusion(args: argparse.Namespace) -> int:
    documents = documents_by_split(args.base_dir)["train"]
    rows = (row for doc_id in documents for row in read_jsonl(args.pairs_dir / f"{doc_id}.jsonl"))
    model = learn_confusion(rows)
    write_json(args.out, {"plan": "ke_hoach_v2 4.3 synthetic text noise",
                          "source": "all real train pairs (v1 and rand variants)",
                          "rule": CONFUSION_RULE, "documents": len(documents),
                          "models": model})
    print(json.dumps({lang: model[lang]["counts"] for lang in LANGS}), flush=True)
    return 0


def protected_ids(v2_dir: Path) -> dict[str, set[str]]:
    ids: dict[str, set[str]] = {"fingram": set(), "testB": set()}
    texts: dict[str, set[str]] = {"fingram": set(), "testB": set()}
    for path in sorted(v2_dir.glob("fingram_*.jsonl")):
        for row in read_jsonl(path):
            ids["fingram"].add(row["id"])
            texts["fingram"].add(row.get("text") or row.get("source") or "")
    for lang in LANGS:
        for row in read_jsonl(v2_dir / f"testB_{lang}.jsonl"):
            ids["testB"] |= {row["id"], row["id"].rsplit("_", 1)[0]}
            texts["testB"].add(row["target"])
    return {"ids": ids, "texts": texts}


def command_compose(args: argparse.Namespace) -> int:
    from fingram_build import load_terms

    confusion = json.loads(args.confusion.read_text(encoding="utf-8"))["models"]
    split_docs = documents_by_split(args.base_dir)
    protected = protected_ids(args.v2_dir)
    summary: dict[str, Any] = {"plan": "ke_hoach_v2 4.3", "shares": SHARES, "seed": args.seed,
                               "confusion_sha256": file_sha256(args.confusion),
                               "ligatures": {"map": LIGATURES,
                                             "fields": "every target; control source"},
                               "cells": {}}
    files: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    for split, prefix in SPLITS.items():
        documents = split_docs.get(split, [])
        pairs = load_pairs(args.pairs_dir, documents)
        lines = {doc_id: [line for line in read_jsonl(args.base_dir / f"{doc_id}.lines.jsonl")
                          if line["gate"] is None] for doc_id in documents}
        for doc_id in documents:
            pair_path = args.pairs_dir / f"{doc_id}.jsonl"
            expected = 2 * len(lines[doc_id])
            if len(pairs[doc_id]) != expected:
                raise ValueError(f"{doc_id}: {len(pairs[doc_id])} cặp, cần {expected}")
            analysis = args.pairs_dir / f"{doc_id}.analysis.jsonl"
            manifest[doc_id] = {"split": split, "pairs": len(pairs[doc_id]),
                                "sha256": file_sha256(pair_path),
                                "analysis_sha256": file_sha256(analysis)
                                if analysis.exists() else None}
        for lang in LANGS:
            lang_pairs = [p for doc_id in documents for p in pairs[doc_id] if p["lang"] == lang]
            lang_lines = [line for doc_id in documents for line in lines[doc_id]
                          if line["lang"] == lang]
            if not lang_pairs:
                continue
            rows = compose(lang_pairs, lang_lines, split, lang, confusion[lang], args.seed,
                           load_terms(lang))
            control_ids = {r["id"] for r in rows if r["component"] == "control"}
            control_bases = {r["base_id"] for r in rows if r["component"] == "control"}
            control_texts = {r["target"] for r in rows if r["component"] == "control"}
            checks = {name: {"id_overlap": len((control_ids | control_bases)
                                               & protected["ids"][name]),
                             "text_overlap": len(control_texts & protected["texts"][name])}
                      for name in ("fingram", "testB")}
            if any(value for check in checks.values() for value in check.values()):
                raise ValueError(f"{split}/{lang}: dòng đối chứng giao FinGram/test-B: {checks}")
            path = args.out_dir / f"{prefix}_ocr_mix_{lang}.jsonl"
            count, digest = write_jsonl(path, rows)
            files[path.name] = {"rows": count, "sha256": digest, "bytes": path.stat().st_size}
            folded = {"pairs": sum(fold_ligatures(p["target"]) != p["target"] for p in lang_pairs),
                      "base_lines": sum(fold_ligatures(line["target"]) != line["target"]
                                        for line in lang_lines)}
            summary["cells"][f"{split}/{lang}"] = mix_summary(rows) | {
                "control_checks": checks, "ligature_folded": folded}
            print(f"[ocr_mix] {split}/{lang}: {count} ví dụ", flush=True)
    summary["files"] = files
    write_json(args.out_dir / "ocr_mix_summary.json", summary)
    write_json(args.out_dir / "pairs_manifest.json", {
        "plan": "ke_hoach_v2 4.7: generated pairs with word boxes stay outside git",
        "pairs_dir": "FIN_OCRFIX_DATA/v2/pairs", "base_dir": "FIN_OCRFIX_DATA/v2/base_decontam",
        "documents": manifest,
        "totals": {split: sum(m["pairs"] for m in manifest.values() if m["split"] == split)
                   for split in SPLITS}})
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    confusion = sub.add_parser("confusion", help="Học ma trận nhầm lẫn từ cặp thật train.")
    confusion.add_argument("--pairs_dir", type=Path, default=PAIRS)
    confusion.add_argument("--base_dir", type=Path, default=BASE)
    confusion.add_argument("--out", type=Path, default=DATA_V2 / "ocr_confusion.json")
    mix = sub.add_parser("compose", help="Ghi dữ liệu chế độ OCR.")
    mix.add_argument("--pairs_dir", type=Path, default=PAIRS)
    mix.add_argument("--base_dir", type=Path, default=BASE)
    mix.add_argument("--confusion", type=Path, default=DATA_V2 / "ocr_confusion.json")
    mix.add_argument("--v2_dir", type=Path, default=DATA_V2)
    mix.add_argument("--out_dir", type=Path, default=DATA_V2)
    mix.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"confusion": command_confusion, "compose": command_compose}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
