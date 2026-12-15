#!/usr/bin/env python3
"""v2 · Dữ liệu huấn luyện chế độ ngữ pháp (kế hoạch v2 mục 5.6, lọc rò rỉ theo mục 4.4).

Thành phần:
- Tổng hợp: câu văn xuôi của doanh nghiệp train (data/v2/sources_train.csv) dựng lại từ dòng của
  bộ trích v2 (FIN_OCRFIX_DATA/v2/extract, chỉ dòng có gate null; trang bị cổng lệch lớp văn bản
  của train_base bị bỏ). Dòng liền nhau cùng cột được nối thành đoạn như fingram_pool, đoạn được
  tách câu bằng biểu thức chính quy đơn giản, giữ câu 5–60 từ đạt bộ lọc câu của fingram_pool, bắt
  đầu bằng chữ hoa và kết thúc bằng dấu chấm, chấm hỏi hoặc chấm than. Mỗi câu có lỗi nhận đúng
  một chỉnh sửa từ fingram_build.rule_edits (cùng bộ luật với tầng rule của FinGram; luật không
  chạm số, đơn vị, tên riêng, viết tắt, thuật ngữ); khoảng 35% cặp giữ nguyên. Câu gần trùng trong
  train (fuzz.ratio ≥ 90) giữ tối đa 3 bản mỗi cụm.
- VI: bmd1905/vi-error-correction-2.0 (MIT) từ Hugging Face, bỏ cặp chỉ khác dấu câu hoặc chữ
  hoa và cặp đổi số, mỗi câu đích giữ một biến thể, tối đa 30.000 cặp với seed 20261214.
- EN: W&I+LOCNESS v2.1 train (ABC.train, chỉ phần W&I) và FCE v2.1 train của BEA-2019, đổi M2
  thành cặp câu đã bỏ tách token; tập dev của W&I không bao giờ được đọc. Giấy phép không cho phân
  phối lại, nên file train nằm ngoài repo.
- Lọc rò rỉ (mục 4.4): nguồn và đích của mọi cặp, cả câu tổng hợp lẫn nguồn công khai, qua đúng
  các luật của decontam.py (theo dòng: exact, digits, ratio ≥ 85, token_set ≥ 95 với tỷ lệ độ dài
  ≥ 0,8, partial ≥ 95 với đích từ 30 ký tự; nội dung chứa: window8, contained_short; đích đại diện
  của scan: proxy_ratio, proxy_partial, proxy_window5). Câu tổng hợp được xét thêm luật nội dung
  chứa trên văn bản nối liền của cả đoạn, câu bị gắn cờ như dòng của trang. Tập đích: test và dev
  v1, val, test-B, FinGram pool và nhãn FinGram nếu đã có, đích và chuỗi OCR của scan, văn bản
  dòng lân cận của các tập theo dòng. Hai luật chặt hơn giữ từ bản đầu: chung một 8-gram token
  (dòng đích nối với dòng trên và dưới) và fuzz.ratio ≥ 90 trên chuỗi chưa bỏ dấu câu.
- Chữ ghép U+FB00–FB06 của lớp văn bản PDF được đổi thành chữ thường ngay khi đọc dòng.
- Val: chỉ câu tổng hợp từ doanh nghiệp val (data/v2/sources_val.csv).

Định dạng bản ghi như train_common.load_examples đọc với --mode gec: id, lang, mode "gec", split,
source, target (chưa có tiền tố; tiền tố `gec vi: `/`gec en: ` và placeholder số do train_common
thêm), cùng origin, doc_id và error (loại, luật, vị trí ký tự trên nguồn và đích). Cặp vượt 320
byte ByT5 sau khi định dạng bị bỏ.

Đầu ra: grammar_train.jsonl (GR-S2S, khoảng 70 nghìn) và grammar_train_llm.jsonl (GR-LLM, khoảng
60 nghìn, tập con phân tầng theo ngôn ngữ và nguồn) dưới FIN_OCRFIX_DATA/v2/grammar;
data/v2/grammar_val.jsonl; data/v2/grammar_meta.json (nguồn, giấy phép, số lượng, seed, sha256).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tarfile
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import decontam as dc
import fingram_build as fb
import fingram_pool as fp
import train_common as tc
from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
EXTRACT_DIR = DATA_ROOT / "v2" / "extract"
BASE_DIR = DATA_ROOT / "v2" / "base"
DOWNLOAD_DIR = DATA_ROOT / "v2" / "labels" / "grammar_dl"
LARGE_DIR = DATA_ROOT / "v2" / "grammar"
SOURCES = {"train": DATA_V2 / "sources_train.csv", "val": DATA_V2 / "sources_val.csv"}

SEED = 20261214
LANGS = ("vi", "en")
TOTAL = 70_000
LLM_TOTAL = 60_000
VAL_PER_LANG = 1_000
SYNTHETIC_SHARE = 0.6
UNCHANGED_SHARE = 0.35
EDITS_PER_SENTENCE = 2
BMD_MAX = 30_000
CLUSTER_CAP = 3
NEAR_DUP = 90.0
NGRAM = 8
MIN_WORDS = 5
MAX_WORDS = 60
MAX_BYTES = tc.LENGTH_LIMITS["byt5"][0] - 1

BMD = {
    "repo": "bmd1905/vi-error-correction-2.0",
    "revision": "1d88b8bfd575051c75297b7f633cd0feffc43370",
    "file": "vi.train.csv",
    "licence": "MIT (dataset card)",
}
BEA = {
    "wi_locness": {
        "url": "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz",
        "sha256": "d5cbf68cda3da0c3af69dd672614d07287bfe996b87da0c75051d5349d76c666",
        "archive": "wi.tar.gz",
        "m2": "wi+locness/m2/ABC.train.gold.bea19.m2",
        "note": "train part holds W&I levels A, B, C only; LOCNESS (N) is dev-only and unused",
        "licence": "Cambridge English Write & Improve licence: non-commercial research and "
                   "education, non-transferable, excerpts under 100 words may be published",
    },
    "fce": {
        "url": "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/fce_v2.1.bea19.tar.gz",
        "sha256": "c574c1cdba6d3ab5a87280f180133cdcf0609848f5dc87cfa2c3f4b0c07ec67e",
        "archive": "fce.tar.gz",
        "m2": "fce/m2/fce.train.gold.bea19.m2",
        "licence": "CLC FCE licence: non-commercial research and education, non-transferable",
    },
}
SYNTHETIC_LICENCE = "derived from public annual reports of train or val companies"

SENTENCE_END = re.compile(r"[.!?…][\"”’)\]]*\s+")
ABBREVIATIONS = frozenset({
    "tp", "mr", "mrs", "ms", "dr", "no", "nos", "co", "corp", "ltd", "inc", "jsc", "st", "vs",
    "fig", "art", "pp", "ths", "ts", "pgs", "gs", "e.g", "i.e", "approx", "dept", "est",
})
PUNCT = re.compile(r"[^\w\s]")
WORD = re.compile(r"\w+")
DIGIT = re.compile(r"\d")
EVAL_FIELDS = ("text", "target", "proposed_target", "prev_target", "next_target")


# Chuẩn hóa và tiện ích


def rank(*parts: Any) -> str:
    return hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).hexdigest()


def near_key(text: str) -> str:
    """Khóa so gần trùng: NFC, casefold, gộp khoảng trắng."""
    return fp.norm_key(text)


def ngram_tokens(text: str) -> list[str]:
    """Token của phép so 8-gram: NFC, casefold, bỏ dấu câu, chữ số thành 0."""
    return [DIGIT.sub("0", token) for token in WORD.findall(near_key(text).replace("_", " "))]


def ngrams(tokens: Sequence[str], n: int = NGRAM) -> Iterator[tuple[str, ...]]:
    for start in range(len(tokens) - n + 1):
        yield tuple(tokens[start:start + n])


def punct_case_key(text: str) -> str:
    return " ".join(PUNCT.sub(" ", near_key(text)).split())


def digits_of(text: str) -> list[str]:
    return fb.number_words(text)


def model_bytes(source: str, target: str, lang: str) -> tuple[int, int]:
    example = tc.Example(id="x", lang=lang, mode=tc.GEC, source=fp.nfc(source),
                         target=fp.nfc(target))
    item = tc.format_seq2seq(example)
    return len(item.source.encode("utf-8")), len(item.target.encode("utf-8"))


def fits(source: str, target: str, lang: str) -> bool:
    return max(model_bytes(source, target, lang)) <= MAX_BYTES


def word_count(text: str) -> int:
    return len(text.split())


# Câu văn xuôi từ dòng của bộ trích


def text_layer_pages(doc_id: str, base_dir: Path = BASE_DIR) -> set[int]:
    path = Path(base_dir) / f"{doc_id}.lines.jsonl"
    if not path.exists():
        return set()
    return {int(row["page"]) for row in fp.read_jsonl(path) if row.get("gate") == "text_layer"}


def document_lines(doc_id: str, extract_dir: Path = EXTRACT_DIR,
                   base_dir: Path = BASE_DIR) -> list[dict]:
    """Dòng còn giữ của bộ trích, chữ ghép đã đổi thành chữ thường."""
    blocked = text_layer_pages(doc_id, base_dir)
    rows = fp.read_jsonl(Path(extract_dir) / f"{doc_id}.lines.jsonl")
    return [dict(row, target=dc.fold_ligatures(row["target"])) for row in rows
            if row.get("gate") is None and int(row["page"]) not in blocked]


def paragraphs(lines: Sequence[dict], lang: str) -> list[str]:
    """Dòng liền nhau cùng trang và cột, khoảng cách dọc nhỏ, không có dấu đầu dòng mới; đoạn bắt
    đầu bằng chữ thường được nối vào đoạn trước chưa có dấu kết câu (câu vắt cột hoặc vắt trang)."""
    vocabulary: Counter[str] = Counter()
    for line in lines:
        vocabulary.update(fp.word_key(token) for token in line["target"].split())
    groups: list[list[str]] = []
    previous: dict | None = None
    for line in lines:
        item = {"bbox": line["bbox"], "bullet": bool(fp.LIST_MARKER.match(line["target"]))}
        same_page = previous is not None and (previous["page"], previous["half"]) == (
            line["page"], line.get("half"))
        if same_page and fp.continues(previous["item"], item):
            groups[-1].append(line["target"])
        else:
            groups.append([line["target"]])
        previous = {"page": line["page"], "half": line.get("half"), "item": item}
    merged: list[list[str]] = []
    for group in groups:
        head = group[0].lstrip()
        if (merged and head[:1].isalpha() and head[:1].islower()
                and not merged[-1][-1].rstrip().endswith(fp.TERMINAL)):
            merged[-1].extend(group)
        else:
            merged.append(list(group))
    return [fp.join_lines(group, lang, vocabulary) for group in merged]


def split_sentences(text: str) -> list[str]:
    """Tách sau dấu kết câu theo sau là khoảng trắng và chữ hoa; bỏ qua viết tắt và chữ cái đơn."""
    pieces, start = [], 0
    for match in SENTENCE_END.finditer(text):
        following = text[match.end():match.end() + 2].lstrip("\"“‘([")
        if not following or not following[0].isupper():
            continue
        words = text[start:match.start() + 1].split()
        last = words[-1].rstrip(".").lstrip("(\"“").casefold() if words else ""
        if text[match.start()] == "." and (len(last) <= 1 or last in ABBREVIATIONS):
            continue
        pieces.append(text[start:match.end()].strip())
        start = match.end()
    pieces.append(text[start:].strip())
    return [piece for piece in pieces if piece]


def prose_reason(text: str, lang: str) -> str | None:
    if not MIN_WORDS <= word_count(text) <= MAX_WORDS:
        return "length"
    reason = fp.sentence_filter(text, lang)
    if reason:
        return reason
    if not text.endswith((".", "!", "?")) or fp.heading_like(text):
        return "not_prose"
    if not text[0].isupper():
        return "fragment"
    return None


def read_sources(path: Path) -> list[dict[str, str]]:
    return fp.read_sources(path)


def company_sentences(sources: Sequence[dict[str, str]], split: str,
                      extract_dir: Path = EXTRACT_DIR, base_dir: Path = BASE_DIR,
                      dropped: Counter | None = None) -> list[dict]:
    """Câu văn xuôi khác nhau (sau chuẩn hóa) theo ngôn ngữ, giữ bản đầu theo thứ tự tài liệu."""
    rows, seen = [], set()
    for source in sorted(sources, key=lambda row: row["doc_id"]):
        doc_id, lang = source["doc_id"], source["lang"]
        lines = document_lines(doc_id, extract_dir, base_dir)
        for index, paragraph in enumerate(paragraphs(lines, lang)):
            pieces = [fp.nfc(sentence) for sentence in split_sentences(paragraph)]
            for number, sentence in enumerate(pieces):
                reason = prose_reason(sentence, lang)
                if reason is None and (lang, near_key(sentence)) in seen:
                    reason = "duplicate"
                if reason:
                    if dropped is not None:
                        dropped[f"{lang}:{reason}"] += 1
                    continue
                seen.add((lang, near_key(sentence)))
                rows.append({"id": f"{doc_id}_{index:05d}_{number:02d}", "lang": lang,
                             "split": split, "doc_id": doc_id,
                             "company": source.get("ticker") or doc_id.split("_")[0],
                             "text": sentence, "paragraph_id": f"{doc_id}_{index:05d}",
                             "paragraph": pieces, "position": number})
    return rows


# Gần trùng


def _length_window(lengths: Sequence[int], low: float, high: float) -> tuple[int, int]:
    import bisect

    return bisect.bisect_left(lengths, low), bisect.bisect_right(lengths, high)


def _ratio_bounds(length: int, threshold: float) -> tuple[float, float]:
    """Độ dài đối tác để fuzz.ratio có thể đạt ngưỡng: |a − b| ≤ (1 − t)(a + b)."""
    share = 1 - threshold / 100
    return length * (1 - share) / (1 + share), length * (1 + share) / (1 - share)


def near_duplicate_pairs(queries: Sequence[str], choices: Sequence[str],
                         threshold: float = NEAR_DUP, block: int = 2048
                         ) -> Iterator[tuple[int, int]]:
    """Mọi cặp (chỉ số truy vấn, chỉ số lựa chọn) có fuzz.ratio ≥ ngưỡng trên khóa đã chuẩn hóa."""
    import numpy as np
    from rapidfuzz import fuzz, process

    order_q = sorted(range(len(queries)), key=lambda i: len(queries[i]))
    order_c = sorted(range(len(choices)), key=lambda i: len(choices[i]))
    sorted_c = [choices[i] for i in order_c]
    lengths_c = [len(text) for text in sorted_c]
    for start in range(0, len(order_q), block):
        rows = order_q[start:start + block]
        texts = [queries[i] for i in rows]
        low = _ratio_bounds(len(texts[0]), threshold)[0]
        high = _ratio_bounds(len(texts[-1]), threshold)[1]
        left, right = _length_window(lengths_c, low, high)
        if left >= right:
            continue
        scores = process.cdist(texts, sorted_c[left:right], scorer=fuzz.ratio,
                               score_cutoff=threshold, dtype=np.uint8, workers=-1)
        for row, column in zip(*np.nonzero(scores)):
            yield rows[int(row)], order_c[left + int(column)]


def cap_clusters(texts: Sequence[str], cap: int = CLUSTER_CAP,
                 threshold: float = NEAR_DUP) -> list[bool]:
    """Giữ tối đa `cap` câu trong mỗi cụm gần trùng; duyệt theo thứ tự đầu vào, một câu bị bỏ khi
    đã có `cap` câu được giữ gần trùng với nó."""
    keys = [near_key(text) for text in texts]
    neighbours: dict[int, list[int]] = defaultdict(list)
    for left, right in near_duplicate_pairs(keys, keys, threshold):
        if left != right:
            neighbours[left].append(right)
    keep = [True] * len(texts)
    for index in range(len(texts)):
        if sum(keep[other] for other in neighbours.get(index, ()) if other < index) >= cap:
            keep[index] = False
    return keep


# Tập đích cho lọc rò rỉ


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def eval_files(data_dir: Path = DATA_V2, v1_dir: Path = ROOT / "data") -> list[Path]:
    patterns = ("fingram_pool_*.jsonl", "fingram_test_*.jsonl", "fingram_dev_*.jsonl",
                "testB_*.jsonl", "val_*.jsonl", "test_context_targets.jsonl",
                "dev_context_targets.jsonl", "scan_crops.jsonl", "scan_eval_*.jsonl",
                "scan_app_*.jsonl")
    files = {path for pattern in patterns for path in Path(data_dir).glob(pattern)}
    files |= {Path(v1_dir) / f"{lang}_{split}.jsonl" for lang in LANGS for split in ("test", "dev")}
    skip = ("_line_manifest", "_ocr_features")
    return sorted(path for path in files if path.exists() and not any(s in path.name for s in skip))


def target_fields(path: Path) -> list[str]:
    fields = list(EVAL_FIELDS)
    if path.name.startswith(("fingram_test_", "fingram_dev_")):
        fields += ["source", "references"]
    return fields


def row_lang(path: Path, row: dict) -> str:
    """Ngôn ngữ của một hàng đích: trường lang, tiền tố id (vi_, en_) hoặc hậu tố tên tệp."""
    for value in (row.get("lang"), str(row.get("id") or "").split("_", 1)[0],
                  path.stem.rsplit("_", 1)[-1], path.stem.split("_", 1)[0]):
        if value in LANGS:
            return value
    raise ValueError(f"{path}: không xác định được ngôn ngữ của hàng {row.get('id')}")


def eval_texts(files: Iterable[Path]) -> tuple[list[str], list[str]]:
    """(câu và dòng đích, chuỗi nối dòng trên + đích + dòng dưới cho 8-gram vắt dòng)."""
    texts: dict[str, None] = {}
    targets: dict[str, str] = {}
    neighbours: dict[str, tuple[str, str]] = {}
    for path in files:
        for row in fp.read_jsonl(path):
            for name in target_fields(path):
                for text in _strings(row.get(name)):
                    texts[fp.nfc(text)] = None
            rid = str(row.get("id") or "")
            if isinstance(row.get("target"), str):
                targets[rid] = row["target"]
            if "prev_target" in row or "next_target" in row:
                neighbours[rid] = (row.get("prev_target") or "", row.get("next_target") or "")
    windows = {fp.nfc(f"{neighbours[rid][0]} {target} {neighbours[rid][1]}"): None
               for rid, target in targets.items() if rid in neighbours}
    return list(texts), list(windows)


def target_items(files: Iterable[Path]) -> list[dict]:
    """Mục đích theo dạng decontam.target_items: mọi trường văn bản đích là đích chuẩn, chuỗi OCR
    của ảnh cắt scan (ocr_proxy) là đích đại diện."""
    items = []
    for path in files:
        for row in fp.read_jsonl(path):
            lang = row_lang(path, row)
            base = {"set": path.stem, "id": str(row.get("id") or ""), "lang": lang}
            for name in target_fields(path):
                items += [dict(base, text=text, kind="standard")
                          for text in _strings(row.get(name))]
            items += [dict(base, text=text, kind="proxy")
                      for text in _strings(row.get("ocr_proxy"))]
    return items


@dataclass
class EvalIndex:
    """Tập đích của lọc rò rỉ: luật mục 4.4 qua decontam.py và hai luật chặt hơn của bản đầu."""

    keys: list[str]
    grams: set[tuple[str, ...]]
    groups: dict[str, list[dc.TargetGroup]]
    windows: dict[str, tuple]
    memo: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)

    @classmethod
    def build(cls, files: Iterable[Path]) -> "EvalIndex":
        files = list(files)
        texts, windows = eval_texts(files)
        grams: set[tuple[str, ...]] = set()
        for text in [*texts, *windows]:
            grams.update(ngrams(ngram_tokens(text)))
        groups = dc.group_targets(target_items(files))
        by_lang = {lang: [g for g in groups if g.lang == lang] for lang in LANGS}
        return cls(keys=sorted({near_key(text) for text in texts}), grams=grams, groups=by_lang,
                   windows={lang: dc.window_specs(by_lang[lang]) for lang in LANGS})

    def target_counts(self) -> dict[str, dict[str, int]]:
        return {lang: dict(sorted(Counter(g.kind for g in groups).items()))
                for lang, groups in self.groups.items()}

    def contained(self, lines: Sequence[str], lang: str) -> dict[int, tuple[str, int]]:
        """Luật nội dung chứa của decontam trên văn bản nối liền của các dòng (hoặc các câu của
        một đoạn); dòng bị gắn cờ theo đúng quy tắc của dòng trang: chỉ số -> (luật, gid)."""
        page = dc.page_text("", lang, "", {"page": 0, "lines": [{"text": t} for t in lines]})
        regions = dc.containment_regions(page, *self.windows[lang])
        return dc.flag_page_lines(page, regions) if regions else {}

    def plan_rules(self, texts: Iterable[str], lang: str) -> dict[str, dict[str, int]]:
        """Luật theo dòng và nội dung chứa trên chính chuỗi cho từng chuỗi; có bộ nhớ."""
        memo = self.memo.setdefault(lang, {})
        todo = sorted(set(texts) - set(memo))
        if todo:
            for text, hits in zip(todo, dc.line_rule_hits(todo, self.groups[lang])):
                flag = self.contained([text], lang).get(0)
                if flag:
                    hits.setdefault(*flag)
                memo[text] = hits
        return memo

    def ngram_hit(self, text: str) -> bool:
        return any(gram in self.grams for gram in ngrams(ngram_tokens(text)))

    def filter(self, rows: Sequence[dict], fields: Sequence[str] = ("source", "target"),
               dropped: Counter | None = None, label: str = "") -> list[dict]:
        """Bỏ hàng có trường nào bị luật mục 4.4 loại (hàng có đoạn: thêm nội dung chứa trên cả
        đoạn), chung 8-gram hoặc gần trùng với tập đích; đếm theo luật đầu tiên."""
        bad: dict[int, str] = {}
        for lang in LANGS:
            mine = [i for i, row in enumerate(rows) if row["lang"] == lang]
            memo = self.plan_rules((rows[i][name] for i in mine for name in fields), lang)
            rules: dict[int, dict[str, int]] = {
                i: {rule: gid for name in fields for rule, gid in memo[rows[i][name]].items()}
                for i in mine}
            paragraphs: dict[str, list[int]] = defaultdict(list)
            for i in mine:
                if "paragraph" in rows[i]:
                    paragraphs[rows[i]["paragraph_id"]].append(i)
            for members in paragraphs.values():
                flags = self.contained(rows[members[0]]["paragraph"], lang)
                for i in members:
                    if rows[i]["position"] in flags:
                        rules[i].setdefault(*flags[rows[i]["position"]])
            for i in mine:
                if rules[i]:
                    bad[i] = dc.first_rule(rules[i])[0]
        for index, row in enumerate(rows):
            if index not in bad and any(self.ngram_hit(row[name]) for name in fields):
                bad[index] = "ngram8"
        queries, owners = [], []
        for index, row in enumerate(rows):
            if index in bad:
                continue
            for key in {near_key(row[name]) for name in fields}:
                queries.append(key)
                owners.append(index)
        for query, _ in near_duplicate_pairs(queries, self.keys):
            bad.setdefault(owners[query], "near_duplicate")
        if dropped is not None:
            for reason in bad.values():
                dropped[f"{label}{reason}"] += 1
        return [row for index, row in enumerate(rows) if index not in bad]


# Cặp tổng hợp


def pair_id(split: str, lang: str, origin: str, key: str) -> str:
    return f"gr_{split}_{lang}_{origin}_{rank(origin, key)[:16]}"


def synthetic_pair(sentence: dict, edit: fb.Edit | None, split: str) -> dict:
    target = sentence["text"]
    source = fb.apply_edit(target, edit) if edit else target
    error = None
    key = sentence["id"]
    if edit:
        error = {"type": edit.type, "rule": edit.rule,
                 "source_span": [edit.start, edit.start + len(edit.replacement)],
                 "target_span": [edit.start, edit.end]}
        key = f"{key}:{edit.rule}:{edit.start}"
    return {"id": pair_id(split, sentence["lang"], "syn", key), "lang": sentence["lang"],
            "mode": tc.GEC, "split": split, "source": source, "target": target,
            "origin": "synthetic_rule" if edit else "synthetic_copy",
            "doc_id": sentence["doc_id"], "error": error}


def valid_edits(sentence: dict, terms: Sequence[str]) -> list[fb.Edit]:
    """Luật của fingram_build áp được, cặp vừa giới hạn byte, số và thuật ngữ không đổi."""
    result = []
    for edit in fb.rule_edits(sentence["text"], sentence["lang"], terms):
        source = fb.apply_edit(sentence["text"], edit)
        pair = {"source": source, "target": sentence["text"]}
        if fits(source, sentence["text"], sentence["lang"]) and check_pair(pair, terms):
            result.append(edit)
    return result


def synthetic_pairs(sentences: Sequence[dict], split: str, seed: int, *,
                    count: int | None = None, per_sentence: int = 1,
                    unchanged: float = UNCHANGED_SHARE,
                    terms: dict[str, Sequence[str]] | None = None) -> list[dict]:
    """Sinh cặp lỗi và cặp giữ nguyên theo ngôn ngữ, ưu tiên luật hiếm và giới hạn số cặp mỗi câu."""
    pairs: list[dict] = []
    for lang in LANGS:
        lang_terms = (terms or {}).get(lang)
        if lang_terms is None:
            lang_terms = fb.load_terms(lang)
        ordered = sorted((s for s in sentences if s["lang"] == lang),
                         key=lambda s: rank(seed, split, lang, s["id"]))
        edits = {s["id"]: valid_edits(s, lang_terms) for s in ordered}
        frequency = Counter(rule for items in edits.values()
                            for rule in {edit.rule for edit in items})
        wanted = None if count is None else round(count * (1 - unchanged))
        errors, used = [], set()
        for sentence in ordered:
            choices = sorted(edits[sentence["id"]], key=lambda e: (
                frequency[e.rule], rank(seed, "edit", sentence["id"], e.rule, e.start)))
            for edit in choices[:per_sentence]:
                if wanted is not None and len(errors) >= wanted:
                    break
                errors.append(synthetic_pair(sentence, edit, split))
                used.add(sentence["id"])
        copies = round(len(errors) * unchanged / (1 - unchanged))
        candidates = [s for s in ordered if s["id"] not in used] + [
            s for s in ordered if s["id"] in used]
        kept = [s for s in candidates if fits(s["text"], s["text"], lang)][:copies]
        pairs += errors + [synthetic_pair(sentence, None, split) for sentence in kept]
    return pairs


def term_counts(text: str, terms: Sequence[str]) -> Counter[str]:
    folded = text.casefold()
    return Counter({term: n for term in terms
                    if (n := len(re.findall(rf"(?<!\w){re.escape(term.casefold())}(?!\w)", folded)))})


def check_pair(pair: dict, terms: Sequence[str]) -> bool:
    """Số và thuật ngữ của nguồn và đích giống hệt."""
    source, target = pair["source"], pair["target"]
    return (digits_of(source) == digits_of(target)
            and term_counts(source, terms) == term_counts(target, terms))


# Nguồn ngoài


def bmd_path(revision: str = BMD["revision"]) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(BMD["repo"], BMD["file"], repo_type="dataset", revision=revision))


def external_reason(source: str, target: str, lang: str, punct_case: bool = False) -> str | None:
    """Lý do loại một cặp nguồn ngoài; punct_case=False bỏ cặp chỉ khác dấu câu hoặc chữ hoa."""
    if not MIN_WORDS <= word_count(target) <= MAX_WORDS:
        return "length"
    if not punct_case and source != target and punct_case_key(source) == punct_case_key(target):
        return "punct_case_only"
    if digits_of(source) != digits_of(target):
        return "numbers_changed"
    if not fits(source, target, lang):
        return "too_long"
    return None


def bmd_candidates(path: Path, seed: int, dropped: Counter,
                   unchanged: float = UNCHANGED_SHARE) -> list[dict]:
    """Chọn một cặp cho mỗi đích bằng thứ hạng SHA-256, với tỷ lệ giữ nguyên cố định."""
    csv.field_size_limit(2**31 - 1)
    changed: dict[str, tuple[str, str]] = {}
    copies: set[str] = set()
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        for row in reader:
            if len(row) != 2:
                dropped["bmd1905:malformed"] += 1
                continue
            source, target = fp.nfc(row[0].strip()), fp.nfc(row[1].strip())
            reason = external_reason(source, target, "vi")
            if reason:
                dropped[f"bmd1905:{reason}"] += 1
            elif source == target:
                copies.add(target)
            else:
                key = rank(seed, "bmd1905", "variant", source)
                if target not in changed or key < changed[target][0]:
                    changed[target] = (key, source)
    rows = []
    for target in sorted(copies | set(changed), key=lambda t: rank(seed, "bmd1905", t)):
        want_copy = int(rank(seed, "bmd1905", "copy", target)[:8], 16) < unchanged * 2**32
        source = target if (want_copy and target in copies) or target not in changed else (
            changed[target][1])
        rows.append({"id": pair_id("train", "vi", "bmd", target), "lang": "vi", "mode": tc.GEC,
                     "split": "train", "source": source, "target": target, "origin": "bmd1905",
                     "doc_id": None, "error": None})
    return rows


def fetch(url: str, dest: Path, sha256: str) -> Path:
    dest = Path(dest)
    if not dest.exists() or fp.file_sha256(dest) != sha256:
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        partial.replace(dest)
    digest = fp.file_sha256(dest)
    if digest != sha256:
        raise ValueError(f"{dest}: sha256 {digest} khác {sha256}")
    return dest


def bea_m2(name: str, download_dir: Path = DOWNLOAD_DIR) -> Path:
    spec = BEA[name]
    archive = fetch(spec["url"], Path(download_dir) / name / spec["archive"], spec["sha256"])
    target = archive.parent / spec["m2"]
    if not target.exists():
        with tarfile.open(archive) as tar:
            member = tar.getmember(spec["m2"])
            tar.extractall(archive.parent, members=[member], filter="data")
    if "dev" in target.name:
        raise ValueError("Tập dev của W&I không được dùng để huấn luyện")
    return target


def read_m2(path: Path) -> Iterator[tuple[list[str], list[tuple[int, int, str]]]]:
    """(token nguồn, chỉnh sửa của người chú thích 0) cho mỗi khối M2; bỏ noop."""
    tokens: list[str] | None = None
    edits: list[tuple[int, int, str]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in [*stream, "\n"]:
            line = line.rstrip("\n")
            if line.startswith("S "):
                tokens, edits = line[2:].split(), []
            elif line.startswith("A ") and tokens is not None:
                span, kind, correction, *_rest = line[2:].split("|||")
                annotator = _rest[-1] if _rest else "0"
                start, end = (int(value) for value in span.split())
                if kind == "noop" or start < 0 or annotator.strip() != "0":
                    continue
                edits.append((start, end, "" if correction == "-NONE-" else correction))
            elif not line.strip() and tokens is not None:
                yield tokens, edits
                tokens = None


def apply_m2(tokens: Sequence[str], edits: Sequence[tuple[int, int, str]]) -> list[str]:
    result = list(tokens)
    offset = 0
    for start, end, correction in sorted(edits):
        replacement = correction.split()
        result[start + offset:end + offset] = replacement
        offset += len(replacement) - (end - start)
    return result


DETOK_RULES = (
    (re.compile(r" ([.,!?;:%)\]}])"), r"\1"),
    (re.compile(r"([(\[{$£]) "), r"\1"),
    (re.compile(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", re.I), r"\1"),
    (re.compile(r"(?<=\w) - (?=\w)"), "-"),
    (re.compile(r'" ([^"]*?) "'), r'"\1"'),
)


def detokenize(tokens: Sequence[str]) -> str:
    """Bỏ tách token kiểu spaCy của M2 BEA-2019 về văn bản thường."""
    text = " ".join(tokens)
    for pattern, replacement in DETOK_RULES:
        text = pattern.sub(replacement, text)
    return " ".join(text.split())


def bea_candidates(name: str, path: Path, seed: int, dropped: Counter) -> list[dict]:
    rows = []
    for tokens, edits in read_m2(path):
        source = fp.nfc(detokenize(tokens))
        target = fp.nfc(detokenize(apply_m2(tokens, edits)))
        reason = external_reason(source, target, "en", punct_case=True)
        if reason:
            dropped[f"{name}:{reason}"] += 1
            continue
        rows.append({"id": pair_id("train", "en", name, f"{len(rows)}:{source}"), "lang": "en",
                     "mode": tc.GEC, "split": "train", "source": source, "target": target,
                     "origin": name, "doc_id": None, "error": None})
    return sorted(rows, key=lambda row: rank(seed, name, row["id"]))


# Ghép và ghi


PLAN_RULE_KEYS = ("version", "normalization", "line", "containment", "scan_proxy", "rule_order",
                  "language")


def first_clean(pool: Sequence[dict], want: int, index: EvalIndex, dropped: Counter,
                decontaminated: Counter, label: str) -> tuple[list[dict], int]:
    """(want hàng đầu của pool qua lọc rò rỉ và bỏ trùng, số hàng đã duyệt). Duyệt theo khối từ
    đầu pool đến khi đủ; lọc theo từng hàng nên kết quả không phụ thuộc cỡ khối."""
    kept: list[dict] = []
    start = 0
    while len(kept) < want and start < len(pool):
        block = pool[start:start + max(1000, (want - len(kept)) * 13 // 10)]
        start += len(block)
        kept = dedupe(kept + index.filter(block, ("source", "target"), decontaminated, label),
                      dropped, label)
    return kept[:want], start


def dedupe(rows: Iterable[dict], dropped: Counter, label: str) -> list[dict]:
    seen, kept = set(), []
    for row in rows:
        key = (row["lang"], near_key(row["source"]), near_key(row["target"]))
        if key in seen or row["id"] in seen:
            dropped[f"{label}duplicate"] += 1
            continue
        seen.update((key, row["id"]))
        kept.append(row)
    return kept


def allocate_language(synthetic: Sequence[dict], external: Sequence[dict], total: int,
                      share: float, external_max: int | None = None) -> list[dict]:
    """Tổng hợp chiếm tối đa `share` của phần ngôn ngữ, nguồn ngoài lấp phần còn lại (không quá
    external_max), thiếu đâu bù bằng nguồn kia."""
    limit = len(external) if external_max is None else min(len(external), external_max)
    syn = min(len(synthetic), round(total * share))
    ext = min(limit, total - syn)
    syn = min(len(synthetic), total - ext)
    return list(synthetic[:syn]) + list(external[:ext])


def ordered_synthetic(rows: Sequence[dict], seed: int) -> list[dict]:
    """Giữ đúng tỷ lệ giữ nguyên khi cắt bớt: xen kẽ theo thứ hạng trong mỗi loại."""
    errors = sorted((r for r in rows if r["error"]), key=lambda r: rank(seed, "order", r["id"]))
    copies = sorted((r for r in rows if not r["error"]), key=lambda r: rank(seed, "order", r["id"]))
    total = len(errors) + len(copies)
    merged, e, c = [], 0, 0
    for position in range(1, total + 1):
        if c < len(copies) and (e >= len(errors) or c < round(position * len(copies) / total)):
            merged.append(copies[c])
            c += 1
        else:
            merged.append(errors[e])
            e += 1
    return merged


def llm_subset(rows: Sequence[dict], total: int, seed: int) -> list[dict]:
    """Tập con phân tầng theo (ngôn ngữ, nguồn), cỡ mỗi tầng tỷ lệ với tầng, chọn theo thứ hạng."""
    if total >= len(rows):
        return list(rows)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["lang"], row["origin"])].append(row)
    sizes = proportional(total, {key: len(items) for key, items in groups.items()})
    chosen = set()
    for key, items in groups.items():
        items = sorted(items, key=lambda r: rank(seed, "llm", r["id"]))
        chosen.update(r["id"] for r in items[:sizes[key]])
    return [row for row in rows if row["id"] in chosen]


def proportional(total: int, capacity: dict[Any, int]) -> dict[Any, int]:
    """Chia total tỷ lệ với sức chứa, phần dư lớn nhất (hòa thì theo thứ tự khóa)."""
    whole = sum(capacity.values())
    exact = {key: total * size / whole for key, size in capacity.items()}
    sizes = {key: int(value) for key, value in exact.items()}
    left = total - sum(sizes.values())
    for key in sorted(exact, key=lambda k: (sizes[k] - exact[k], str(k)))[:left]:
        sizes[key] += 1
    return sizes


def composition(rows: Sequence[dict]) -> dict[str, Any]:
    by = Counter(f"{row['lang']}:{row['origin']}" for row in rows)
    changed = Counter(row["lang"] for row in rows if row["source"] != row["target"])
    langs = Counter(row["lang"] for row in rows)
    types = Counter(f"{row['lang']}:{row['error']['type']}" for row in rows if row.get("error"))
    return {"total": len(rows), "by_lang": dict(sorted(langs.items())),
            "by_origin": dict(sorted(by.items())),
            "unchanged_share": {lang: round(1 - changed[lang] / n, 4) for lang, n in langs.items()},
            "synthetic_error_types": dict(sorted(types.items()))}


def output_dir(path: Path) -> Path:
    path = Path(path)
    if path.resolve().is_relative_to(ROOT.resolve()):
        assert_v2_path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def build(args: argparse.Namespace) -> dict[str, Any]:
    dropped: Counter[str] = Counter()
    decontaminated: Counter[str] = Counter()
    terms = {lang: fb.load_terms(lang) for lang in LANGS}
    files = eval_files(args.data_dir, args.v1_dir)
    index = EvalIndex.build(files)
    print(f"tập đích: {len(index.keys)} chuỗi, {len(index.grams)} 8-gram, "
          f"{index.target_counts()} nhóm đích", flush=True)

    sentences: dict[str, list[dict]] = {}
    for split in ("train", "val"):
        rows = company_sentences(read_sources(SOURCES[split]), split, args.extract_dir,
                                 args.base_dir, dropped)
        rows = [dict(row, source=row["text"], target=row["text"]) for row in rows]
        rows = index.filter(rows, ("target",), decontaminated, f"synthetic_{split}:")
        if split == "train":
            keep = cap_clusters([row["text"] for row in rows])
            dropped["train:cluster_cap"] += keep.count(False)
            rows = [row for row, flag in zip(rows, keep) if flag]
        else:
            train_keys = {near_key(row["text"]) for row in sentences["train"]}
            before = len(rows)
            rows = [row for row in rows if near_key(row["text"]) not in train_keys]
            dropped["val:in_train"] += before - len(rows)
        sentences[split] = rows
        print(f"{split}: {Counter(r['lang'] for r in rows)} câu", flush=True)

    half = args.total // 2
    synthetic_train = synthetic_pairs(sentences["train"], "train", args.seed,
                                      per_sentence=args.edits_per_sentence,
                                      unchanged=args.unchanged, terms=terms)
    synthetic_train = index.filter(synthetic_train, ("source", "target"), decontaminated,
                                   "synthetic_train_pairs:")
    val = synthetic_pairs(sentences["val"], "val", args.seed, count=args.val_per_lang,
                          unchanged=args.unchanged, terms=terms)
    val = index.filter(val, ("source", "target"), decontaminated, "synthetic_val_pairs:")

    external: dict[str, list[dict]] = {"vi": [], "en": []}
    sources_meta: dict[str, Any] = {}
    bmd_file = None
    if not args.no_external:
        try:
            bmd_file = bmd_path()
        except (OSError, ValueError) as error:
            sources_meta["bmd1905"] = {**BMD, "status": f"download failed: {error}"}
    if bmd_file:
        pool = bmd_candidates(bmd_file, args.seed, dropped, args.unchanged)
        external["vi"], scanned = first_clean(pool, args.bmd_max, index, dropped,
                                              decontaminated, "bmd1905:")
        sources_meta["bmd1905"] = {**BMD, "path": bmd_file.as_posix(),
                                   "sha256": fp.file_sha256(bmd_file),
                                   "eligible_targets": len(pool), "scanned": scanned,
                                   "sampled": len(external["vi"])}
    for name in BEA:
        if args.no_external:
            break
        try:
            m2 = bea_m2(name, args.download_dir)
        except OSError as error:
            sources_meta[name] = {"status": f"download failed: {error}"}
            continue
        rows = bea_candidates(name, m2, args.seed, dropped)
        rows = index.filter(rows, ("source", "target"), decontaminated, f"{name}:")
        external["en"] += dedupe(rows, dropped, f"{name}:")
        spec = BEA[name]
        sources_meta[name] = {"url": spec["url"], "archive_sha256": spec["sha256"],
                              "m2": spec["m2"], "m2_sha256": fp.file_sha256(m2),
                              "licence": spec["licence"], "note": spec.get("note"),
                              "eligible": len(rows)}
    external["en"] = sorted(external["en"], key=lambda r: rank(args.seed, "en_ext", r["id"]))

    train: list[dict] = []
    for lang in LANGS:
        syn = ordered_synthetic([r for r in synthetic_train if r["lang"] == lang], args.seed)
        cap = args.bmd_max if lang == "vi" else None
        train += allocate_language(syn, external[lang], half, args.synthetic_share, cap)
    train = dedupe(train, dropped, "train:")
    train = sorted(train, key=lambda r: rank(args.seed, "shuffle", r["id"]))
    llm = llm_subset(train, args.llm_total, args.seed)
    val = sorted(dedupe(val, dropped, "val:"), key=lambda r: rank(args.seed, "shuffle", r["id"]))

    large = output_dir(args.large_dir)
    paths = {"train": large / "grammar_train.jsonl", "train_llm": large / "grammar_train_llm.jsonl",
             "val": output_dir(args.out_dir) / "grammar_val.jsonl"}
    fp.write_jsonl(paths["train"], train)
    fp.write_jsonl(paths["train_llm"], llm)
    fp.write_jsonl(paths["val"], val)
    meta = {
        "plan": "ke_hoach_v2 5.6 (dữ liệu ngữ pháp), 4.4 (lọc rò rỉ)",
        "seed": args.seed,
        "format": "train_common.load_examples, mode gec; prefix and number placeholders are added "
                  "by train_common.format_seq2seq / format_llm",
        "rules": "fingram_build.rule_edits (one edit per error sentence)",
        "unchanged_share": args.unchanged, "synthetic_share_cap": args.synthetic_share,
        "edits_per_sentence": {"train": args.edits_per_sentence, "val": 1},
        "max_model_bytes": MAX_BYTES, "words": [MIN_WORDS, MAX_WORDS],
        "sources": {
            "synthetic_train": {"companies": sorted({s["company"] for s in sentences["train"]}),
                                "sentences": dict(Counter(s["lang"] for s in sentences["train"])),
                                "pairs": len(synthetic_train), "licence": SYNTHETIC_LICENCE},
            "synthetic_val": {"companies": sorted({s["company"] for s in sentences["val"]}),
                              "sentences": dict(Counter(s["lang"] for s in sentences["val"])),
                              "licence": SYNTHETIC_LICENCE},
            **sources_meta,
        },
        "wi_dev_used": False,
        "decontamination": {
            "rules": {
                "plan_4_4": {key: value for key, value in dc.rules_payload().items()
                             if key in PLAN_RULE_KEYS},
                "scope": "source and target of every pair (report sentences and public corpora)"
                         "; report sentences also by containment on their joined paragraph, a "
                         "sentence flagged like a page line",
                "stricter": {"ngram": NGRAM, "near_duplicate_ratio": NEAR_DUP,
                             "normalisation": "NFC, casefold, whitespace collapse; n-grams also "
                                              "drop punctuation and map digits to 0"},
                "order": "plan rules (decontam rule order), then ngram8, then near_duplicate; "
                         "a row is counted under its first rule",
                "top_up": "bmd1905: first rows of the seeded pool order that pass; BEA: all "
                          "rows filtered, then taken in seeded order",
            },
            "files": {str(path.relative_to(ROOT)).replace("\\", "/"): fp.file_sha256(path)
                      for path in files},
            "strings": len(index.keys), "ngrams": len(index.grams),
            "target_groups": index.target_counts(),
            "dropped": dict(sorted(decontaminated.items())),
        },
        "ligatures": {"map": dc.LIGATURES,
                      "rule": "folded in report lines before sentence splitting"},
        "filtered": dict(sorted(dropped.items())),
        "counts": {"train": composition(train), "train_llm": composition(llm),
                   "val": composition(val)},
        "files": {key: {"path": str(path).replace("\\", "/"), "sha256": fp.file_sha256(path),
                        "bytes": path.stat().st_size, "records": count}
                  for (key, path), count in zip(paths.items(), (len(train), len(llm), len(val)))},
        "redistribution": "grammar_train*.jsonl contain W&I and FCE text: keep outside the "
                          "repository",
    }
    fp.write_json(Path(args.out_dir) / "grammar_meta.json", meta)
    return meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--total", type=int, default=TOTAL)
    parser.add_argument("--llm_total", type=int, default=LLM_TOTAL)
    parser.add_argument("--val_per_lang", type=int, default=VAL_PER_LANG)
    parser.add_argument("--bmd_max", type=int, default=BMD_MAX)
    parser.add_argument("--unchanged", type=float, default=UNCHANGED_SHARE)
    parser.add_argument("--synthetic_share", type=float, default=SYNTHETIC_SHARE)
    parser.add_argument("--edits_per_sentence", type=int, default=EDITS_PER_SENTENCE)
    parser.add_argument("--extract_dir", type=Path, default=EXTRACT_DIR)
    parser.add_argument("--base_dir", type=Path, default=BASE_DIR)
    parser.add_argument("--download_dir", type=Path, default=DOWNLOAD_DIR)
    parser.add_argument("--large_dir", type=Path, default=LARGE_DIR)
    parser.add_argument("--out_dir", type=Path, default=DATA_V2)
    parser.add_argument("--data_dir", type=Path, default=DATA_V2)
    parser.add_argument("--v1_dir", type=Path, default=ROOT / "data")
    parser.add_argument("--no_external", action="store_true",
                        help="Chỉ dữ liệu tổng hợp (không tải bmd1905, W&I, FCE).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    meta = build(args)
    print(json.dumps(meta["counts"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
