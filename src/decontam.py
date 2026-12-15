#!/usr/bin/env python3
"""v2 · Chống rò rỉ dữ liệu giữa dữ liệu huấn luyện và các tập đích (kế hoạch v2 mục 4.4).

Chuẩn hóa trước mọi so sánh: NFC, casefold, dấu câu (ký tự loại P) thành khoảng trắng, chữ số thành
0, gộp khoảng trắng. Luật trùng chính xác dùng cùng chuẩn hóa nhưng giữ chữ số.

Tập đích: đích test v1 và dev v1, val, test-B, pool FinGram test và dev, nhãn đề xuất của scan và
scan mặc định ứng dụng (đích chuẩn), chuỗi OCR của mọi ảnh cắt scan (đích đại diện).

Luật theo dòng, so mỗi đơn vị huấn luyện với đích cùng ngôn ngữ:
- exact, digits: trùng sau chuẩn hóa giữ chữ số, rồi sau chuẩn hóa đầy đủ.
- ratio: fuzz.ratio >= 85.
- token_set: fuzz.token_set_ratio >= 95 và tỷ lệ độ dài (ký tự, sau chuẩn hóa) >= 0,8.
- partial: fuzz.partial_ratio >= 95 với đích từ 30 ký tự.
- proxy_ratio, proxy_partial: đích đại diện, fuzz.ratio >= 80; partial_ratio >= 90 với đích từ 30
  ký tự.

Luật nội dung chứa, trên văn bản nối liền của từng trang (nửa trang với trang tách đôi) theo thứ tự
dòng của PyMuPDF, tính từ phía đích:
- window8: đích từ 8 từ; cửa sổ chứa ít nhất 50% số 8-gram từ (khác nhau) của đích.
- contained_short: đích 5–7 từ; văn bản trang chứa nguyên đích thành một đoạn liền.
- proxy_window5: đích đại diện từ 5 từ; cửa sổ chứa ít nhất 30% số 5-gram từ.

Quy ước cố định ở đây, ngoài chữ của kế hoạch:
- Cửa sổ dài bằng số từ của đích cộng 2 (khoảng chênh do gạch nối cuối dòng).
- Một dòng nằm trong vùng khớp khi số từ chung với vùng ít nhất bằng nửa min(số từ của dòng, số từ
  của vùng).
- Đích dưới 5 từ không dùng cho luật nội dung chứa (cụm 1–4 từ là cụm tài chính chung); luật
  partial và proxy_partial chỉ áp cho đơn vị từ 5 từ vì cùng lý do.
- Mọi luật chỉ so trong cùng ngôn ngữ (ngôn ngữ của tài liệu train và của đích).

Đơn vị huấn luyện được lọc: dòng gốc đủ điều kiện (đã chọn hoặc dự trữ của giới hạn), văn bản dòng
lân cận dùng làm ngữ cảnh (bị bỏ khỏi bản ghi nếu khớp, dòng vẫn giữ) và dòng VI của văn bản RQ3b.
Sau lọc: gom cụm gần trùng (fuzz.ratio >= 90, gom theo dòng dẫn đầu theo thứ tự ưu tiên) trong từng
(tập, ngôn ngữ), giữ tối đa 3 bản mỗi cụm theo thứ tự ưu tiên; rồi chọn lại tối đa 2.500 dòng mỗi
(tập, doanh nghiệp, ngôn ngữ) bằng đúng khóa lấy mẫu có trọng số của train_base.

Điểm trùng lặp có thang: với mỗi mục đích, tỷ lệ n-gram từ khác nhau (8-gram, 5-gram với mục 5–7
từ, cả chuỗi với mục dưới 5 từ) có mặt ở bất kỳ đâu trong văn bản trang của tài liệu train trước
lọc; nhóm 0, (0; 0,5), >= 0,5.

Lệnh con:
- pages: (trong container) văn bản từng dòng của mọi trang tài liệu train và val-train, cùng hộp
  như bộ trích, vào FIN_OCRFIX_DATA/v2/decontam/pages/<doc_id>.jsonl.
- run: chạy toàn bộ bộ lọc. --mode dryrun chỉ ghi data/v2/decontam_dryrun.json; --mode apply ghi
  thêm dòng gốc đã lọc (FIN_OCRFIX_DATA/v2/base_decontam), văn bản RQ3b
  (FIN_OCRFIX_DATA/v2/rq3b), data/v2/decontam_report.json, decontam_removed.jsonl,
  overlap_scores.jsonl và rq3b_corpus_meta.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rapidfuzz import fuzz, process

from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
WORK = DATA_ROOT / "v2" / "decontam"
SOURCES = (DATA_V2 / "sources_train.csv", DATA_V2 / "sources_valtrain.csv")
LANGS = ("vi", "en")
SEED = 42
VERSION = "decontam-v2.1"

RATIO = 85.0
TOKEN_SET = 95.0
LENGTH_RATIO = 0.8
PARTIAL = 95.0
PARTIAL_MIN_CHARS = 30
WINDOW_N = 8
WINDOW_SHARE = 0.5
SHORT_MIN_WORDS = 5
PROXY_RATIO = 80.0
PROXY_PARTIAL = 90.0
PROXY_N = 5
PROXY_SHARE = 0.3
WINDOW_SLACK = 2
UNIT_MIN_PARTIAL_WORDS = 5
CLUSTER_RATIO = 90.0
CLUSTER_KEEP = 3
FLOOR_LINES = 25000
RQ3B_SIZES = (250_000, 500_000, 1_000_000, 2_000_000)

LINE_RULES = ("exact", "digits", "ratio", "token_set", "partial", "proxy_ratio", "proxy_partial")
CONTAINMENT_RULES = ("window8", "contained_short", "proxy_window5")
RULES = ("exact", "digits", "ratio", "token_set", "window8", "contained_short", "partial",
         "proxy_ratio", "proxy_partial", "proxy_window5")
RULE_RANK = {rule: rank for rank, rule in enumerate(RULES)}
OVERLAP_BUCKETS = ("0", "(0,0.5)", ">=0.5")
# Chữ ghép Latin U+FB00–FB06 của lớp văn bản PDF; không tập đánh giá nào có các ký tự này.
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
             "ﬅ": "st", "ﬆ": "st"}
_LIGATURE_TABLE = str.maketrans(LIGATURES)

_CHAR_MAP: dict[str, str] = {}


def fold_ligatures(text: str) -> str:
    """Đổi chữ ghép U+FB00–FB06 thành chữ thường (ﬁ -> fi, ﬅ -> st); ký tự khác giữ nguyên."""
    return text.translate(_LIGATURE_TABLE)


def _map_char(char: str, digits: bool) -> str:
    key = char + ("1" if digits else "0")
    mapped = _CHAR_MAP.get(key)
    if mapped is None:
        if unicodedata.category(char).startswith("P"):
            mapped = " "
        elif digits and char.isdigit():
            mapped = "0"
        else:
            mapped = char
        _CHAR_MAP[key] = mapped
    return mapped


def normalize(text: str, digits: bool = True) -> str:
    """NFC, casefold, dấu câu thành khoảng trắng, chữ số thành 0 (nếu digits), gộp khoảng trắng."""
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())
    return " ".join("".join(_map_char(char, digits) for char in text).split())


def ratio_bound(cutoff: float) -> float:
    """Tỷ lệ độ dài nhỏ nhất để fuzz.ratio đạt cutoff: 2·min/(min+max) >= cutoff/100."""
    score = cutoff / 100
    return score / (2 - score)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def nfc(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, dict):
        return {nfc(key): nfc(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [nfc(item) for item in value]
    return value


def write_jsonl(path: Path, rows: Iterable[dict]) -> tuple[int, str]:
    """Ghi JSONL NFC, LF qua file tạm; trả về (số dòng, sha256)."""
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


def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


@dataclass
class TargetGroup:
    """Các mục đích có cùng (ngôn ngữ, loại, chuỗi chuẩn hóa giữ chữ số)."""

    gid: int
    lang: str
    kind: str
    exact: str
    norm: str
    tokens: tuple[str, ...]
    members: list[tuple[str, str]]


def target_files(data_dir: Path = ROOT / "data", v2_dir: Path = DATA_V2) -> list[Path]:
    files = [data_dir / f"{lang}_{split}.jsonl" for split in ("test", "dev") for lang in LANGS]
    files += [v2_dir / f"{name}_{lang}.jsonl" for name in ("val", "testB") for lang in LANGS]
    files += [v2_dir / f"fingram_pool_{split}_{lang}.jsonl" for split in ("test", "dev")
              for lang in LANGS]
    return files + [v2_dir / "scan_crops.jsonl"]


def target_items(data_dir: Path = ROOT / "data", v2_dir: Path = DATA_V2) -> list[dict]:
    """Mọi mục đích: {set, id, lang, text, kind}; kind là standard hoặc proxy."""
    items = []
    for split in ("test", "dev"):
        for lang in LANGS:
            for row in read_jsonl(data_dir / f"{lang}_{split}.jsonl"):
                items.append({"set": f"{split}_v1", "id": row["id"], "lang": lang,
                              "text": row["target"], "kind": "standard"})
    for name in ("val", "testB"):
        for lang in LANGS:
            for row in read_jsonl(v2_dir / f"{name}_{lang}.jsonl"):
                items.append({"set": name, "id": row["id"], "lang": lang, "text": row["target"],
                              "kind": "standard"})
    for split in ("test", "dev"):
        for lang in LANGS:
            for row in read_jsonl(v2_dir / f"fingram_pool_{split}_{lang}.jsonl"):
                items.append({"set": f"fingram_{split}", "id": row["id"], "lang": lang,
                              "text": row["text"], "kind": "standard"})
    for row in read_jsonl(v2_dir / "scan_crops.jsonl"):
        items.append({"set": f"{row['set']}_proxy", "id": row["id"], "lang": row["lang"],
                      "text": row["ocr_proxy"], "kind": "proxy"})
        if row.get("status") == "proposed" and row.get("proposed_target"):
            items.append({"set": f"{row['set']}_gold", "id": row["id"], "lang": row["lang"],
                          "text": row["proposed_target"], "kind": "standard"})
    return items


def group_targets(items: Iterable[dict]) -> list[TargetGroup]:
    groups: dict[tuple[str, str, str], TargetGroup] = {}
    for item in items:
        exact = normalize(item["text"], digits=False)
        if not exact:
            continue
        key = (item["lang"], item["kind"], exact)
        if key not in groups:
            norm = normalize(item["text"])
            groups[key] = TargetGroup(len(groups), item["lang"], item["kind"], exact, norm,
                                      tuple(norm.split()), [])
        groups[key].members.append((item["set"], item["id"]))
    return list(groups.values())


def pairwise_hits(queries: Sequence[str], choices: Sequence[str], scorer: Callable,
                  cutoff: float, min_length_ratio: float = 0.0,
                  chunk: int = 1024) -> Iterator[tuple[int, int, float]]:
    """Trả về các cặp đạt ngưỡng điểm và tỷ lệ độ dài, chỉ so những độ dài hợp lệ."""
    if not queries or not choices:
        return
    query_order = np.argsort(np.array([len(q) for q in queries]), kind="stable")
    choice_lengths = np.array([len(c) for c in choices])
    choice_order = np.argsort(choice_lengths, kind="stable")
    sorted_lengths = choice_lengths[choice_order]
    sorted_choices = [choices[j] for j in choice_order]
    for start in range(0, len(query_order), chunk):
        rows = query_order[start:start + chunk]
        shortest, longest = len(queries[rows[0]]), len(queries[rows[-1]])
        lo, hi = 0, len(sorted_choices)
        if min_length_ratio > 0:
            lo = int(np.searchsorted(sorted_lengths, shortest * min_length_ratio - 1e-9, "left"))
            hi = int(np.searchsorted(sorted_lengths, longest / min_length_ratio + 1e-9, "right"))
        if lo >= hi:
            continue
        matrix = process.cdist([queries[i] for i in rows], sorted_choices[lo:hi], scorer=scorer,
                               score_cutoff=cutoff, dtype=np.float32, workers=-1)
        for r, c in zip(*np.nonzero(matrix >= cutoff)):
            i, j = int(rows[r]), int(choice_order[lo + c])
            a, b = len(queries[i]), len(choices[j])
            if min_length_ratio > 0 and min(a, b) < min_length_ratio * max(a, b) - 1e-9:
                continue
            yield i, j, float(matrix[r, c])


def line_rule_hits(texts: Sequence[str], groups: Sequence[TargetGroup]) -> list[dict[str, int]]:
    """Luật theo dòng cho từng chuỗi (cùng ngôn ngữ với groups): {luật: gid của đích khớp nhất}."""
    exact_units = [normalize(text, digits=False) for text in texts]
    norm_units = [normalize(text) for text in texts]
    hits: list[dict[str, int]] = [{} for _ in texts]
    standard = [g for g in groups if g.kind == "standard"]
    proxy = [g for g in groups if g.kind == "proxy"]
    exact_map: dict[str, int] = {}
    digit_map: dict[str, int] = {}
    for group in standard:
        exact_map.setdefault(group.exact, group.gid)
        digit_map.setdefault(group.norm, group.gid)
    valid = [i for i, norm in enumerate(norm_units) if norm]
    for i in valid:
        if exact_units[i] in exact_map:
            hits[i]["exact"] = exact_map[exact_units[i]]
        if norm_units[i] in digit_map:
            hits[i]["digits"] = digit_map[norm_units[i]]
    long_units = [i for i in valid if len(norm_units[i].split()) >= UNIT_MIN_PARTIAL_WORDS]

    def run(rule: str, scorer: Callable, cutoff: float, choices: list[TargetGroup],
            query_index: list[int], length_ratio: float) -> None:
        best: dict[int, tuple[tuple[float, int], int]] = {}
        for qi, cj, score in pairwise_hits([norm_units[i] for i in query_index],
                                           [g.norm for g in choices], scorer, cutoff,
                                           length_ratio):
            i, gid = query_index[qi], choices[cj].gid
            key = (score, -gid)
            if i not in best or key > best[i][0]:
                best[i] = (key, gid)
        for i, (_, gid) in best.items():
            hits[i][rule] = gid

    run("ratio", fuzz.ratio, RATIO, standard, valid, ratio_bound(RATIO))
    run("token_set", fuzz.token_set_ratio, TOKEN_SET, standard, valid, LENGTH_RATIO)
    run("partial", fuzz.partial_ratio, PARTIAL,
        [g for g in standard if len(g.norm) >= PARTIAL_MIN_CHARS], long_units, 0.0)
    run("proxy_ratio", fuzz.ratio, PROXY_RATIO, proxy, valid, ratio_bound(PROXY_RATIO))
    run("proxy_partial", fuzz.partial_ratio, PROXY_PARTIAL,
        [g for g in proxy if len(g.norm) >= PARTIAL_MIN_CHARS], long_units, 0.0)
    return hits


@dataclass
class PageText:
    """Văn bản nối liền của một trang hoặc nửa trang: từ đã chuẩn hóa, khoảng từ của từng dòng."""

    doc_id: str
    page: int
    half: str | None
    lang: str
    split: str
    lines: list[dict]
    tokens: list[str]
    spans: list[tuple[int, int]]

    @property
    def key(self) -> tuple[str, int, str | None]:
        return (self.doc_id, self.page, self.half)


def page_text(doc_id: str, lang: str, split: str, row: dict) -> PageText:
    tokens: list[str] = []
    spans = []
    for line in row["lines"]:
        words = normalize(line["text"]).split()
        spans.append((len(tokens), len(tokens) + len(words)))
        tokens.extend(words)
    return PageText(doc_id, int(row["page"]), row.get("half"), lang, split, row["lines"], tokens,
                    spans)


@dataclass
class WindowSpec:
    rule: str
    gid: int
    n: int
    length: int
    need: int


def window_specs(groups: Sequence[TargetGroup]) -> tuple[list[WindowSpec],
                                                         dict[int, dict[tuple, list[int]]],
                                                         dict[int, dict[tuple, list[int]]]]:
    """Đặc tả cửa sổ, chỉ mục n-gram -> đặc tả và chỉ mục chuỗi đầy đủ (đích 5–7 từ) -> gid."""
    specs: list[WindowSpec] = []
    index: dict[int, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    full: dict[int, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    for group in groups:
        size = len(group.tokens)
        if group.kind == "standard" and size >= WINDOW_N:
            rule, n, share = "window8", WINDOW_N, WINDOW_SHARE
        elif group.kind == "proxy" and size >= PROXY_N:
            rule, n, share = "proxy_window5", PROXY_N, PROXY_SHARE
        else:
            if group.kind == "standard" and size >= SHORT_MIN_WORDS:
                full[size][group.tokens].append(group.gid)
            continue
        grams = {group.tokens[i:i + n] for i in range(size - n + 1)}
        spec_id = len(specs)
        specs.append(WindowSpec(rule, group.gid, n, size, math.ceil(share * len(grams))))
        for gram in grams:
            index[n][gram].append(spec_id)
    return specs, index, full


def containment_regions(page: PageText, specs: Sequence[WindowSpec],
                        index: dict[int, dict[tuple, list[int]]],
                        full: dict[int, dict[tuple, list[int]]]) -> list[tuple[int, int, str, int]]:
    """Vùng khớp (đầu, cuối, luật, gid) trên dãy từ của trang."""
    tokens = page.tokens
    hits: dict[int, list[tuple[int, tuple]]] = defaultdict(list)
    for n, grams in index.items():
        for pos in range(len(tokens) - n + 1):
            gram = tuple(tokens[pos:pos + n])
            for spec_id in grams.get(gram, ()):
                hits[spec_id].append((pos, gram))
    regions = []
    for spec_id, positions in hits.items():
        spec = specs[spec_id]
        if len({gram for _, gram in positions}) < spec.need:
            continue
        limit = spec.length - spec.n + WINDOW_SLACK
        counts: Counter[tuple] = Counter()
        left = 0
        for pos, gram in positions:
            counts[gram] += 1
            while pos - positions[left][0] > limit:
                old = positions[left][1]
                counts[old] -= 1
                if not counts[old]:
                    del counts[old]
                left += 1
            if len(counts) >= spec.need:
                regions.append((positions[left][0], pos + spec.n, spec.rule, spec.gid))
    for size, grams in full.items():
        for pos in range(len(tokens) - size + 1):
            for gid in grams.get(tuple(tokens[pos:pos + size]), ()):
                regions.append((pos, pos + size, "contained_short", gid))
    return merge_regions(regions)


def merge_regions(regions: Iterable[tuple[int, int, str, int]]) -> list[tuple[int, int, str, int]]:
    """Gộp các vùng chồng nhau của cùng (luật, gid)."""
    by_key: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    for start, end, rule, gid in regions:
        by_key[(rule, gid)].append((start, end))
    merged = []
    for (rule, gid), spans in by_key.items():
        spans.sort()
        current_start, current_end = spans[0]
        for start, end in spans[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                merged.append((current_start, current_end, rule, gid))
                current_start, current_end = start, end
        merged.append((current_start, current_end, rule, gid))
    return sorted(merged)


def line_in_region(span: tuple[int, int], region: tuple[int, int, str, int]) -> bool:
    start, end = span
    overlap = min(end, region[1]) - max(start, region[0])
    if overlap <= 0 or end <= start:
        return False
    return overlap >= math.ceil(0.5 * min(end - start, region[1] - region[0]))


def flag_page_lines(page: PageText,
                    regions: Sequence[tuple[int, int, str, int]]) -> dict[int, tuple[str, int]]:
    """Chỉ số dòng -> (luật, gid) của vùng khớp ưu tiên cao nhất chứa dòng."""
    flags: dict[int, tuple[str, int]] = {}
    for index, span in enumerate(page.spans):
        found = [(RULE_RANK[rule], rule, gid) for region in regions
                 for rule, gid in [region[2:]] if line_in_region(span, region)]
        if found:
            _, rule, gid = min(found)
            flags[index] = (rule, gid)
    return flags


def first_rule(rules: dict[str, int]) -> tuple[str, int] | None:
    if not rules:
        return None
    rule = min(rules, key=RULE_RANK.__getitem__)
    return rule, rules[rule]


def leader_clusters(texts: Sequence[str], priority: Sequence[tuple]) -> list[int]:
    """Gom chuỗi gần trùng theo thứ tự ưu tiên và trả về chỉ số dòng dẫn đầu mỗi cụm."""
    norms = [normalize(text) for text in texts]
    present = [i for i, norm in enumerate(norms) if norm]
    neighbours: dict[int, list[int]] = defaultdict(list)
    subset = [norms[i] for i in present]
    for qi, cj, _ in pairwise_hits(subset, subset, fuzz.ratio, CLUSTER_RATIO,
                                   ratio_bound(CLUSTER_RATIO)):
        if qi != cj:
            neighbours[present[qi]].append(present[cj])
    order = sorted(range(len(texts)), key=lambda i: (priority[i], i))
    rank = {i: r for r, i in enumerate(order)}
    leader: dict[int, int] = {}
    for i in order:
        leaders = [j for j in neighbours.get(i, ()) if leader.get(j) == j]
        leader[i] = min(leaders, key=rank.__getitem__) if leaders else i
    return [leader[i] for i in range(len(texts))]


def cluster_cap(texts: Sequence[str], priority: Sequence[tuple],
                keep: int = CLUSTER_KEEP) -> tuple[list[int], list[bool]]:
    """(dòng dẫn đầu, có được giữ) cho từng chuỗi: tối đa keep chuỗi mỗi cụm theo ưu tiên."""
    leaders = leader_clusters(texts, priority)
    kept_count: Counter[int] = Counter()
    kept = [False] * len(texts)
    for i in sorted(range(len(texts)), key=lambda i: (priority[i], i)):
        if kept_count[leaders[i]] < keep:
            kept_count[leaders[i]] += 1
            kept[i] = True
    return leaders, kept


def syllables(text: str) -> int:
    """Số âm tiết: số token tách theo khoảng trắng có ít nhất một chữ cái."""
    return sum(any(char.isalpha() for char in token) for token in text.split())


def sample_rank(seed: int, name: str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{name}:{item_id}".encode("utf-8")).hexdigest()


def nested_prefixes(sizes: Sequence[int], counts: Sequence[int]) -> dict[str, int | None]:
    """Số dòng đầu của danh sách đã xếp cần để đạt từng cỡ âm tiết; None nếu không đủ."""
    result: dict[str, int | None] = {}
    cumulative = np.cumsum(np.array(counts, dtype=np.int64)) if counts else np.array([0])
    for size in sizes:
        position = int(np.searchsorted(cumulative, size, "left"))
        result[str(size)] = position + 1 if position < len(counts) else None
    return result


def overlap_score(tokens: Sequence[str], present: Callable[[tuple], bool]) -> tuple[int, int]:
    """(số n-gram khác nhau có mặt, tổng số) với n = 8, 5 cho mục 5–7 từ, cả chuỗi khi dưới 5."""
    size = len(tokens)
    n = WINDOW_N if size >= WINDOW_N else PROXY_N if size >= PROXY_N else size
    if n == 0:
        return 0, 0
    grams = {tuple(tokens[i:i + n]) for i in range(size - n + 1)}
    return sum(present(gram) for gram in grams), len(grams)


def overlap_bucket(score: float) -> str:
    return "0" if score == 0 else "(0,0.5)" if score < 0.5 else ">=0.5"


# Lệnh pages: chạy trong container (PyMuPDF 1.28.0) để hộp dòng trùng với bộ trích.

def page_lines_task(task: tuple[dict[str, str], str, bool]) -> tuple[str, list[dict]]:
    import pymupdf

    from datagen_v2 import line_text, spread_regions

    source, pdf_dir, split_spreads = task
    rows = []
    with pymupdf.open(Path(pdf_dir) / source["filename"]) as doc:
        start = int(source.get("page_start") or 1)
        end = int(source.get("page_end") or len(doc))
        for page_no in range(start, end + 1):
            page = doc[page_no - 1]
            blocks = page.get_text("dict")["blocks"]
            lines = [line for block in blocks if block["type"] == 0
                     for line in block["lines"] if line_text(line)]
            regions: list[tuple[str | None, list[dict]]] = [(None, lines)]
            if split_spreads and lines:
                split = spread_regions(page, lines)
                if split:
                    regions = [(half, region) for half, _, region in split[0]]
            for half, region in regions:
                rows.append({"page": page_no, "half": half,
                             "lines": [{"bbox": [float(v) for v in line["bbox"]],
                                        "text": line_text(line)} for line in region]})
    return source["doc_id"], rows


def command_pages(args: argparse.Namespace) -> int:
    from concurrent.futures import ProcessPoolExecutor

    sources = [row for path in args.sources for row in read_csv(path)]
    if args.doc_ids:
        sources = [row for row in sources if row["doc_id"] in set(args.doc_ids)]
    todo = [row for row in sources
            if args.overwrite or not (args.out / f"{row['doc_id']}.jsonl").exists()]
    tasks = [(row, str(args.pdf_dir), True) for row in todo]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for doc_id, rows in executor.map(page_lines_task, tasks):
            count, _ = write_jsonl(args.out / f"{doc_id}.jsonl", rows)
            print(f"[decontam] {doc_id}: {count} trang", flush=True)
    print(f"[decontam] pages: {len(tasks)} tài liệu, {time.perf_counter() - started:.1f} s",
          flush=True)
    return 0


# Lệnh run.

@dataclass
class Corpus:
    sources: dict[str, dict[str, str]]
    base: dict[str, list[dict]]
    pages: dict[tuple[str, int, str | None], PageText]
    positions: dict[tuple[str, int, tuple[float, ...]], tuple[tuple[str, int, str | None], int]]


def load_corpus(sources_paths: Sequence[Path], base_dir: Path, pages_dir: Path,
                companies: set[str] | None = None) -> Corpus:
    sources = {}
    for path in sources_paths:
        for row in read_csv(path):
            if companies and row["ticker"] not in companies:
                continue
            sources[row["doc_id"]] = row
    base = {doc_id: read_jsonl(base_dir / f"{doc_id}.lines.jsonl") for doc_id in sorted(sources)}
    pages: dict[tuple[str, int, str | None], PageText] = {}
    positions: dict[tuple[str, int, tuple[float, ...]], tuple[tuple, int]] = {}
    for doc_id, source in sorted(sources.items()):
        for row in read_jsonl(pages_dir / f"{doc_id}.jsonl"):
            page = page_text(doc_id, source["lang"], source["split"], row)
            pages[page.key] = page
            for index, line in enumerate(page.lines):
                positions.setdefault((doc_id, page.page, tuple(line["bbox"])), (page.key, index))
    return Corpus(sources, base, pages, positions)


def rq3b_candidates(corpus: Corpus, extract_dir: Path, threshold: float) -> list[dict]:
    """Lấy dòng tiếng Việt đủ điều kiện từ tài liệu train cho RQ3b và loại trùng chính xác."""
    import build_dataset as bd
    from datagen_v2 import base_id_for, foreign_line, has_format_chars, line_language

    rows = []
    seen: set[str] = set()
    for doc_id, source in sorted(corpus.sources.items()):
        if source["split"] != "train" or source["lang"] != "vi":
            continue
        info = {row["page"]: row for row in read_jsonl(extract_dir / f"{doc_id}.pages.jsonl")}
        for key in sorted((k for k in corpus.pages if k[0] == doc_id),
                          key=lambda k: (k[1], k[2] or "")):
            page = corpus.pages[key]
            meta = info.get(page.page, {})
            if meta.get("skipped") or meta.get("gate") or "section" not in meta:
                continue
            cer = (meta.get("clean_cer") or {}).get(page.half or "page")
            if cer is not None and cer > threshold:
                continue
            for index, line in enumerate(page.lines):
                # Id theo chuỗi gốc của lớp văn bản như dòng gốc; văn bản đã đổi chữ ghép.
                text = fold_ligatures(line["text"])
                if text in seen or not bd.valid_target(text):
                    continue
                if has_format_chars(text) or foreign_line(text) or line_language(text) != "vi":
                    continue
                seen.add(text)
                rows.append({"id": base_id_for("vi", doc_id, page.page, line["bbox"], line["text"]),
                             "doc_id": doc_id, "company": source["ticker"], "page": page.page,
                             "half": page.half, "line": index, "text": text,
                             "folded": text != line["text"], "syllables": syllables(text),
                             "key": key})
    return rows


def target_summary(items: Sequence[dict], groups: Sequence[TargetGroup]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for item in items:
        cell = summary.setdefault(item["set"], {}).setdefault(item["lang"], {"items": 0})
        cell["items"] += 1
    for group in groups:
        for name in {name for name, _ in group.members}:
            cell = summary[name][group.lang]
            cell["unique_texts"] = cell.get("unique_texts", 0) + 1
            cell["kind"] = group.kind
    return summary


def tally(rows: Iterable[dict], key: Callable[[dict], str]) -> dict[str, int]:
    return dict(sorted(Counter(key(row) for row in rows).items()))


def removal_table(removed: Sequence[dict]) -> dict[str, Any]:
    """Số dòng bị loại theo luật đầu tiên, theo mọi luật, theo doanh nghiệp và loại trang."""
    return {
        "lines": len(removed),
        "by_first_rule": tally(removed, lambda r: r["rule"]),
        "by_any_rule": dict(sorted(Counter(rule for r in removed for rule in r["rules"]).items())),
        "by_company": tally(removed, lambda r: r["company"]),
        "by_section": tally(removed, lambda r: r["section"]),
        "by_section_rule": {section: tally([r for r in removed if r["section"] == section],
                                           lambda r: r["rule"])
                            for section in sorted({r["section"] for r in removed})},
    }


def cache_key(texts: Sequence[str], groups: Sequence[TargetGroup]) -> str:
    """Khóa bộ nhớ đệm của luật theo dòng: phiên bản luật, đích (gid, loại, chuỗi) và đơn vị."""
    digest = hashlib.sha256(json.dumps(rules_payload(), sort_keys=True).encode("utf-8"))
    for group in groups:
        digest.update(f"{group.gid}\t{group.kind}\t{group.exact}\n".encode("utf-8"))
    for text in texts:
        digest.update(text.encode("utf-8") + b"\n")
    return digest.hexdigest()[:16]


LineHits = dict[str, dict[str, dict[str, int]]]
PageFlags = dict[tuple, dict[int, tuple[str, int]]]


def evaluate_units(corpus: Corpus, groups: Sequence[TargetGroup], extra_texts: dict[str, set[str]],
                   log: Callable[[str], None],
                   cache_dir: Path | None = None) -> tuple[LineHits, PageFlags, dict[str, float]]:
    """Luật theo dòng cho mọi chuỗi đơn vị theo ngôn ngữ, cờ nội dung chứa cho mọi dòng trang."""
    timings: dict[str, float] = {}
    texts: dict[str, set[str]] = {lang: set(extra_texts.get(lang, ())) for lang in LANGS}
    for doc_id, rows in corpus.base.items():
        lang = corpus.sources[doc_id]["lang"]
        for row in rows:
            if row["gate"] not in (None, "cap"):
                continue
            texts[lang].add(row["target"])
            for side in ("prev", "next"):
                if row.get(side):
                    texts[lang].add(row[side]["text"])
    line_hits: dict[str, dict[str, dict[str, int]]] = {}
    for lang in LANGS:
        started = time.perf_counter()
        ordered = sorted(texts[lang])
        lang_groups = [g for g in groups if g.lang == lang]
        path = cache_dir / f"line_hits_{lang}_{cache_key(ordered, lang_groups)}.json" \
            if cache_dir else None
        if path and path.is_file():
            line_hits[lang] = json.loads(path.read_text(encoding="utf-8"))
            log(f"luật theo dòng {lang}: đọc bộ nhớ đệm {path.name}")
        else:
            hits = line_rule_hits(ordered, lang_groups)
            line_hits[lang] = {text: hit for text, hit in zip(ordered, hits) if hit}
            if path:
                write_json(path, line_hits[lang])
        timings[f"line_rules_{lang}_s"] = round(time.perf_counter() - started, 1)
        log(f"luật theo dòng {lang}: {len(ordered)} chuỗi, {len(line_hits[lang])} khớp, "
            f"{timings[f'line_rules_{lang}_s']} s")
    started = time.perf_counter()
    flags: dict[tuple, dict[int, tuple[str, int]]] = {}
    for lang in LANGS:
        specs, index, full = window_specs([g for g in groups if g.lang == lang])
        for key, page in corpus.pages.items():
            if page.lang != lang:
                continue
            regions = containment_regions(page, specs, index, full)
            if regions:
                page_flags = flag_page_lines(page, regions)
                if page_flags:
                    flags[key] = page_flags
    timings["containment_s"] = round(time.perf_counter() - started, 1)
    log(f"nội dung chứa: {sum(len(v) for v in flags.values())} dòng trang khớp, "
        f"{timings['containment_s']} s")
    return line_hits, flags, timings


def unit_rules(text: str, lang: str, position: tuple | None,
               line_hits: dict[str, dict[str, dict[str, int]]],
               flags: dict[tuple, dict[int, tuple[str, int]]]) -> dict[str, int]:
    rules = dict(line_hits[lang].get(text, {}))
    if position is not None:
        flag = flags.get(position[0], {}).get(position[1])
        if flag:
            rules.setdefault(flag[0], flag[1])
    return rules


def run_filter(corpus: Corpus, groups: Sequence[TargetGroup], items: Sequence[dict],
               extract_dir: Path, threshold: float, cap: int, seed: int,
               log: Callable[[str], None], cache_dir: Path | None = None) -> dict[str, Any]:
    """Toàn bộ bộ lọc; trả về dòng đã cập nhật, danh sách loại, văn bản RQ3b và các bảng."""
    from train_base import NOTES_WEIGHT, cap_key, select_capped

    started = time.perf_counter()
    rq3b = rq3b_candidates(corpus, extract_dir, threshold)
    log(f"RQ3b: {len(rq3b)} dòng ứng viên")
    line_hits, flags, timings = evaluate_units(corpus, groups, {"vi": {r["text"] for r in rq3b}},
                                               log, cache_dir)
    by_gid = {group.gid: group for group in groups}
    removed: list[dict] = []
    unmapped = Counter()
    context_dropped: Counter[str] = Counter()
    eligible_rows: list[dict] = []
    for doc_id, rows in corpus.base.items():
        lang = corpus.sources[doc_id]["lang"]
        for row in rows:
            row["before_gate"] = row["gate"]
            if row["gate"] not in (None, "cap"):
                continue
            position = corpus.positions.get((doc_id, row["page"], tuple(row["bbox"])))
            if position is None:
                unmapped["lines"] += 1
            rules = unit_rules(row["target"], lang, position, line_hits, flags)
            dropped = []
            for side in ("prev", "next"):
                neighbour = row.get(side)
                if not neighbour:
                    continue
                side_position = corpus.positions.get((doc_id, row["page"],
                                                      tuple(neighbour["bbox"])))
                if side_position is None:
                    unmapped["context"] += 1
                if unit_rules(neighbour["text"], lang, side_position, line_hits, flags):
                    dropped.append(side)
            row["context_dropped"] = dropped
            if rules:
                rule, gid = first_rule(rules)
                member = by_gid[gid].members[0]
                removed.append({"base_id": row["base_id"], "split": row["split"], "lang": lang,
                                "company": row["company"], "doc_id": doc_id,
                                "section": row["section"], "selected_before": row["gate"] is None,
                                "rule": rule, "rules": sorted(rules, key=RULE_RANK.__getitem__),
                                "target_set": member[0], "target_id": member[1]})
                row["gate"] = f"decontam_{rule}"
                continue
            for side in dropped:
                context_dropped[f"{row['split']}/{lang}/{side}"] += 1
            eligible_rows.append(row)
    log(f"loại {len(removed)} dòng gốc đủ điều kiện; còn {len(eligible_rows)}")

    started_cluster = time.perf_counter()
    cluster_removed: list[dict] = []
    for split, lang in sorted({(r["split"], r["lang"]) for r in eligible_rows}):
        rows = [r for r in eligible_rows if r["split"] == split and r["lang"] == lang]
        priority = [(-cap_key(seed, r["base_id"], NOTES_WEIGHT if r["section"] == "notes"
                              else 1.0), r["base_id"]) for r in rows]
        leaders, kept = cluster_cap([r["target"] for r in rows], priority)
        for row, leader, keep in zip(rows, leaders, kept):
            row["cluster_id"] = rows[leader]["base_id"]
            if not keep:
                row["gate"] = "cluster_cap"
                cluster_removed.append({"base_id": row["base_id"], "split": split, "lang": lang,
                                        "company": row["company"], "doc_id": row["doc_id"],
                                        "section": row["section"],
                                        "selected_before": row["before_gate"] is None,
                                        "rule": "cluster_cap", "rules": ["cluster_cap"],
                                        "target_set": None, "target_id": None,
                                        "cluster_id": row["cluster_id"]})
    timings["cluster_s"] = round(time.perf_counter() - started_cluster, 1)
    log(f"gom cụm: loại {len(cluster_removed)} dòng, {timings['cluster_s']} s")

    groups_by_company: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in eligible_rows:
        if row["gate"] in (None, "cap"):
            groups_by_company[(row["split"], row["company"], row["lang"])].append(row)
    for rows in groups_by_company.values():
        chosen = select_capped(rows, cap, seed, NOTES_WEIGHT)
        for row in rows:
            row["gate"] = None if row["base_id"] in chosen else "cap"

    rq3b_rows, rq3b_removed = filter_rq3b(rq3b, line_hits, flags, by_gid, seed)
    timings["total_s"] = round(time.perf_counter() - started, 1)
    return {"removed": removed, "cluster_removed": cluster_removed, "unmapped": dict(unmapped),
            "flags": flags,
            "context_dropped": dict(sorted(context_dropped.items())), "rq3b": rq3b_rows,
            "rq3b_removed": rq3b_removed, "rq3b_candidates": len(rq3b), "timings": timings}


def filter_rq3b(candidates: Sequence[dict], line_hits: dict[str, dict[str, dict[str, int]]],
                flags: dict[tuple, dict[int, tuple[str, int]]], by_gid: dict[int, TargetGroup],
                seed: int) -> tuple[list[dict], dict[str, Any]]:
    """Lọc văn bản RQ3b, gom cụm gần trùng, xếp theo thứ hạng có seed cho các cỡ lồng nhau."""
    kept, removed = [], Counter()
    for row in candidates:
        rules = unit_rules(row["text"], "vi", (row["key"], row["line"]), line_hits, flags)
        if rules:
            removed[first_rule(rules)[0]] += 1
            continue
        kept.append(row)
    priority = [(sample_rank(seed, "rq3b", row["id"]), row["id"]) for row in kept]
    _, keep = cluster_cap([row["text"] for row in kept], priority)
    removed["cluster_cap"] = sum(not k for k in keep)
    final = sorted((row for row, k in zip(kept, keep) if k),
                   key=lambda row: (sample_rank(seed, "rq3b", row["id"]), row["id"]))
    return final, dict(sorted(removed.items()))


def max_similarity(texts: Sequence[str], groups: Sequence[TargetGroup], kind: str) -> list[float]:
    """Điểm fuzz.ratio lớn nhất của từng chuỗi tới các đích loại kind (0 nếu dưới 50)."""
    choices = [g.norm for g in groups if g.kind == kind]
    best = [0.0] * len(texts)
    norms = [normalize(text) for text in texts]
    for i, _, score in pairwise_hits(norms, choices, fuzz.ratio, 50.0, ratio_bound(50.0)):
        best[i] = max(best[i], score)
    return best


def histogram(values: Iterable[float], edges: Sequence[float]) -> dict[str, int]:
    labels = [f"[{a:g},{b:g})" for a, b in zip(edges, edges[1:])] + [f">={edges[-1]:g}"]
    counts = Counter()
    for value in values:
        position = int(np.searchsorted(np.array(edges), value, "right")) - 1
        counts[labels[max(0, position)]] += 1
    return {label: counts.get(label, 0) for label in labels}


def overlap_rows(groups: Sequence[TargetGroup], corpus: Corpus) -> list[dict]:
    """Điểm trùng lặp có thang của mọi mục đích với văn bản trang của tài liệu train trước lọc."""
    needed: set[tuple] = set()
    plans = {}
    for group in groups:
        size = len(group.tokens)
        n = WINDOW_N if size >= WINDOW_N else PROXY_N if size >= PROXY_N else size
        grams = {group.tokens[i:i + n] for i in range(size - n + 1)} if n else set()
        plans[group.gid] = (n, grams)
        needed |= grams
    lengths = sorted({len(gram) for gram in needed})
    found: set[tuple] = set()
    for page in corpus.pages.values():
        if page.split != "train":
            continue
        for n in lengths:
            for pos in range(len(page.tokens) - n + 1):
                gram = tuple(page.tokens[pos:pos + n])
                if gram in needed:
                    found.add(gram)
    rows = []
    for group in groups:
        n, grams = plans[group.gid]
        present = sum(gram in found for gram in grams)
        score = round(present / len(grams), 6) if grams else 0.0
        for name, item_id in group.members:
            rows.append({"id": item_id, "set": name, "lang": group.lang, "n": n,
                         "grams": len(grams), "present": present, "score": score,
                         "bucket": overlap_bucket(score)})
    return sorted(rows, key=lambda r: (r["set"], r["lang"], r["id"]))


def overlap_summary(rows: Sequence[dict]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in sorted({(r["set"], r["lang"]) for r in rows}):
        part = [r for r in rows if (r["set"], r["lang"]) == key]
        summary[f"{key[0]}/{key[1]}"] = {
            "items": len(part),
            "buckets": {b: sum(r["bucket"] == b for r in part) for b in OVERLAP_BUCKETS},
            "mean_score": round(sum(r["score"] for r in part) / len(part), 4),
        }
    return summary


def selection_table(corpus: Corpus, cap: int) -> dict[str, Any]:
    """Số dòng trước và sau lọc theo (tập, ngôn ngữ) và (tập, doanh nghiệp, ngôn ngữ)."""
    rows = [row for lines in corpus.base.values() for row in lines]
    totals: dict[str, Any] = {}
    for split, lang in sorted({(r["split"], r["lang"]) for r in rows}):
        part = [r for r in rows if r["split"] == split and r["lang"] == lang]
        before = [r for r in part if r["before_gate"] is None]
        after = [r for r in part if r["gate"] is None]
        companies = sorted({r["company"] for r in part})
        totals[f"{split}/{lang}"] = {
            "selected_before": len(before),
            "eligible_before": sum(r["before_gate"] in (None, "cap") for r in part),
            "eligible_after": sum(r["gate"] in (None, "cap") for r in part),
            "selected_after": len(after),
            "unique_after": len({r["target"] for r in after}),
            "selected_before_kept": sum(r["gate"] is None for r in before),
            "by_section_after": tally(after, lambda r: r["section"]),
            "numeric_share_after": round(sum(r["has_number"] for r in after)
                                         / max(1, len(after)), 4),
            "companies_below_cap_after": sum(
                1 for company in companies
                if sum(r["company"] == company for r in after) < cap),
            "per_company": {company: {
                "selected_before": sum(r["company"] == company for r in before),
                "selected_after": sum(r["company"] == company for r in after),
                "eligible_after": sum(r["company"] == company and r["gate"] in (None, "cap")
                                      for r in part)} for company in companies},
        }
    return totals


def floor_check(totals: dict[str, Any]) -> dict[str, Any]:
    unique = {lang: totals.get(f"train/{lang}", {}).get("unique_after", 0) for lang in LANGS}
    passed = all(value >= FLOOR_LINES for value in unique.values())
    return {"floor": FLOOR_LINES, "unique_after": unique, "passed": passed,
            "fallback": "not needed" if passed else
            "plan 4.1 order: 2023 reports of train companies, then extra tickers that pass "
            "data/v2/ownership.csv"}


def rules_payload() -> dict[str, Any]:
    return {
        "version": VERSION,
        "normalization": "NFC, casefold, Unicode punctuation (P*) -> space, digits -> 0, "
                         "whitespace collapsed; exact rule keeps digits",
        "line": {"exact": "normalized (digits kept) equal", "digits": "normalized equal",
                 "ratio": f"fuzz.ratio >= {RATIO:g}",
                 "token_set": f"fuzz.token_set_ratio >= {TOKEN_SET:g} and char length ratio "
                              f">= {LENGTH_RATIO:g}",
                 "partial": f"fuzz.partial_ratio >= {PARTIAL:g}, targets >= "
                            f"{PARTIAL_MIN_CHARS} chars, units >= {UNIT_MIN_PARTIAL_WORDS} words"},
        "containment": {"window8": f"window of target length + {WINDOW_SLACK} words holding "
                                   f">= {WINDOW_SHARE:g} of the target's distinct word "
                                   f"{WINDOW_N}-grams (targets >= {WINDOW_N} words)",
                        "contained_short": f"whole normalized target contiguous (targets "
                                           f"{SHORT_MIN_WORDS}-{WINDOW_N - 1} words)",
                        "line_in_region": "shared words >= half of min(line words, region words)",
                        "text": "PyMuPDF line order per page or spread half, lines joined"},
        "scan_proxy": {"proxy_ratio": f"fuzz.ratio >= {PROXY_RATIO:g}",
                       "proxy_partial": f"fuzz.partial_ratio >= {PROXY_PARTIAL:g}, targets >= "
                                        f"{PARTIAL_MIN_CHARS} chars",
                       "proxy_window5": f">= {PROXY_SHARE:g} of distinct word {PROXY_N}-grams "
                                        f"(proxies >= {PROXY_N} words)"},
        "rule_order": list(RULES),
        "language": "units compared only with targets of the same language",
        "cluster": {"ratio": CLUSTER_RATIO, "keep": CLUSTER_KEEP,
                    "method": "leader clustering in priority order (cap key, then base_id) per "
                              "(split, lang); RQ3b uses its sampling rank"},
        "context": "prev/next neighbour text matched by any rule is dropped from the line; the "
                   "line stays",
        "recap": "train_base.select_capped on survivors (same weighted keys, notes weight 2)",
    }


def command_run(args: argparse.Namespace) -> int:
    started = time.perf_counter()

    def log(message: str) -> None:
        print(f"[decontam] {time.perf_counter() - started:7.1f}s {message}", flush=True)

    companies = set(args.companies) if args.companies else None
    items = target_items(args.data_dir, args.v2_dir)
    groups = group_targets(items)
    log(f"{len(items)} mục đích, {len(groups)} chuỗi khác nhau")
    corpus = load_corpus(args.sources, args.base_dir, args.pages_dir, companies)
    log(f"{len(corpus.sources)} tài liệu, {len(corpus.pages)} trang")
    summary = json.loads(args.base_summary.read_text(encoding="utf-8"))
    threshold = float(summary["text_layer_gate"]["threshold"])
    result = run_filter(corpus, groups, items, args.extract_dir, threshold, args.cap, args.seed,
                        log, args.cache_dir)
    totals = selection_table(corpus, args.cap)
    floor = floor_check(totals)
    overlaps = overlap_rows(groups, corpus)
    log("điểm trùng lặp xong")
    kept_rows = [row for rows in corpus.base.values() for row in rows if row["gate"] is None]
    post: dict[str, Any] = {}
    for lang in LANGS:
        texts = [row["target"] for row in kept_rows if row["lang"] == lang]
        lang_groups = [g for g in groups if g.lang == lang]
        standard = max_similarity(texts, lang_groups, "standard")
        proxy = max_similarity(texts, lang_groups, "proxy")
        position_hits = 0
        for row in kept_rows:
            position = corpus.positions.get((row["doc_id"], row["page"], tuple(row["bbox"])))
            if row["lang"] == lang and position:
                position_hits += position[1] in result["flags"].get(position[0], {})
        post[lang] = {
            "lines": len(texts),
            "max_ratio_standard": histogram(standard, (0, 50, 60, 70, 80, 85)),
            "max_ratio_standard_value": max(standard, default=0.0),
            "max_ratio_proxy": histogram(proxy, (0, 50, 60, 70, 80)),
            "max_ratio_proxy_value": max(proxy, default=0.0),
            "containment_hits": position_hits,
        }
    log("kiểm tra sau lọc xong")
    removed_all = result["removed"] + result["cluster_removed"]
    removals: dict[str, Any] = {}
    for split, lang in sorted({(r["split"], r["lang"]) for r in removed_all}):
        part = [r for r in result["removed"] if r["split"] == split and r["lang"] == lang]
        removals[f"{split}/{lang}"] = {
            "eligible": removal_table(part),
            "selected_before": removal_table([r for r in part if r["selected_before"]]),
            "cluster_cap": sum(1 for r in result["cluster_removed"]
                               if r["split"] == split and r["lang"] == lang),
        }
    rq3b_counts = [row["syllables"] for row in result["rq3b"]]
    rq3b = {
        "candidates": result["rq3b_candidates"], "removed": result["rq3b_removed"],
        "kept_lines": len(result["rq3b"]), "kept_syllables": int(sum(rq3b_counts)),
        "prefix_lines": nested_prefixes(RQ3B_SIZES, rq3b_counts),
        "companies": len({row["company"] for row in result["rq3b"]}),
    }
    report = {
        "plan": "ke_hoach_v2 4.4 (decontamination), 4.1 (floor), 5.7 (RQ3b text)",
        "mode": args.mode,
        "rules": rules_payload(),
        "targets": target_summary(items, groups),
        "target_files_sha256": {rel(path): file_sha256(path)
                                for path in target_files(args.data_dir, args.v2_dir)},
        "inputs": {"base_summary_sha256": file_sha256(args.base_summary),
                   "text_layer_threshold": threshold, "cap": args.cap, "seed": args.seed,
                   "documents": len(corpus.sources), "pages": len(corpus.pages),
                   "companies_filter": sorted(companies) if companies else None},
        "unmapped_positions": result["unmapped"],
        "removals": removals,
        "context_dropped": result["context_dropped"],
        "selection": totals,
        "floor": floor,
        "post_filter": post,
        "overlap": overlap_summary(overlaps),
        "rq3b": rq3b,
        "timings": result["timings"] | {"total_s": round(time.perf_counter() - started, 1)},
    }
    if args.mode == "dryrun":
        write_json(args.dryrun_out, report)
        log(f"ghi {rel(args.dryrun_out)}")
        return 0
    files = write_outputs(args, corpus, result, overlaps)
    report["files"] = files
    write_json(args.report_out, report)
    log(f"ghi {rel(args.report_out)}")
    return 0


def write_outputs(args: argparse.Namespace, corpus: Corpus, result: dict[str, Any],
                  overlaps: Sequence[dict]) -> dict[str, Any]:
    files: dict[str, Any] = {"base_decontam": {}}
    for doc_id, rows in sorted(corpus.base.items()):
        output = []
        for row in rows:
            row = dict(row)
            dropped = row.pop("context_dropped", [])
            for side in dropped:
                row[side] = None
            row.pop("before_gate", None)
            row["decontam"] = {"version": VERSION, "context_dropped": dropped}
            row.setdefault("cluster_id", None)
            output.append(row)
        count, digest = write_jsonl(args.out_dir / f"{doc_id}.lines.jsonl", output)
        files["base_decontam"][f"{doc_id}.lines.jsonl"] = {
            "rows": count, "selected": sum(r["gate"] is None for r in output), "sha256": digest}
    removed = sorted(result["removed"] + result["cluster_removed"],
                     key=lambda r: (r["split"], r["lang"], r["base_id"]))
    count, digest = write_jsonl(args.removed_out, removed)
    files[rel(args.removed_out)] = {"rows": count, "sha256": digest}
    count, digest = write_jsonl(args.overlap_out, overlaps)
    files[rel(args.overlap_out)] = {"rows": count, "sha256": digest}
    corpus_rows = [{"id": row["id"], "doc_id": row["doc_id"], "company": row["company"],
                    "page": row["page"], "half": row["half"], "text": row["text"],
                    "syllables": row["syllables"]} for row in result["rq3b"]]
    path = args.rq3b_dir / "rq3b_corpus_vi.jsonl"
    count, digest = write_jsonl(path, corpus_rows)
    counts = [row["syllables"] for row in corpus_rows]
    prefixes = nested_prefixes(RQ3B_SIZES, counts)
    meta = {
        "plan": "ke_hoach_v2 5.7: all VI text of train companies after decontamination",
        "file": "FIN_OCRFIX_DATA/v2/rq3b/rq3b_corpus_vi.jsonl", "rows": count, "sha256": digest,
        "syllables": int(sum(counts)),
        "order": f"sha256('{args.seed}:rq3b:<id>') ascending; size s = shortest prefix with >= s "
                 "syllables (nested)",
        "syllable_rule": "whitespace tokens containing at least one letter",
        "line_rule": "v1 valid_target (5-40 words), line_language == vi, no format or foreign "
                     "letters, pages not skipped or gated (page gates, text-layer threshold); "
                     "exact duplicates dropped; decontaminated; near-duplicate clusters capped at "
                     f"{CLUSTER_KEEP}",
        "ligatures": "U+FB00-FB06 folded to plain letters (ff, fi, fl, ffi, ffl, st, st) before "
                     "the line rules; ids use the text-layer string",
        "ligature_lines": sum(row["folded"] for row in result["rq3b"]),
        "sizes": {str(size): {"lines": prefixes[str(size)],
                              "syllables": int(sum(counts[:prefixes[str(size)]]))
                              if prefixes[str(size)] else None,
                              "available": prefixes[str(size)] is not None}
                  for size in RQ3B_SIZES},
        "decontam_version": VERSION,
    }
    write_json(args.rq3b_meta, meta)
    files["rq3b_corpus_vi.jsonl"] = {"rows": count, "sha256": digest}
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    pages = sub.add_parser("pages", help="Văn bản từng dòng của mọi trang (trong container).")
    pages.add_argument("--sources", type=Path, nargs="+", default=list(SOURCES))
    pages.add_argument("--pdf_dir", type=Path, required=True)
    pages.add_argument("--out", type=Path, default=WORK / "pages")
    pages.add_argument("--doc_ids", nargs="*")
    pages.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    pages.add_argument("--overwrite", action="store_true")
    run = sub.add_parser("run", help="Chạy bộ lọc (dryrun hoặc apply).")
    run.add_argument("--mode", choices=("dryrun", "apply"), required=True)
    run.add_argument("--sources", type=Path, nargs="+", default=list(SOURCES))
    run.add_argument("--base_dir", type=Path, default=DATA_ROOT / "v2" / "base")
    run.add_argument("--pages_dir", type=Path, default=WORK / "pages")
    run.add_argument("--extract_dir", type=Path, default=DATA_ROOT / "v2" / "extract")
    run.add_argument("--base_summary", type=Path, default=DATA_V2 / "train_base_summary.json")
    run.add_argument("--data_dir", type=Path, default=ROOT / "data")
    run.add_argument("--v2_dir", type=Path, default=DATA_V2)
    run.add_argument("--out_dir", type=Path, default=DATA_ROOT / "v2" / "base_decontam")
    run.add_argument("--rq3b_dir", type=Path, default=DATA_ROOT / "v2" / "rq3b")
    run.add_argument("--dryrun_out", type=Path, default=DATA_V2 / "decontam_dryrun.json")
    run.add_argument("--report_out", type=Path, default=DATA_V2 / "decontam_report.json")
    run.add_argument("--removed_out", type=Path, default=DATA_V2 / "decontam_removed.jsonl")
    run.add_argument("--overlap_out", type=Path, default=DATA_V2 / "overlap_scores.jsonl")
    run.add_argument("--rq3b_meta", type=Path, default=DATA_V2 / "rq3b_corpus_meta.json")
    run.add_argument("--companies", nargs="*", help="Chỉ chạy trên các mã này (chạy thử).")
    run.add_argument("--cache_dir", type=Path, default=WORK / "cache",
                     help="Bộ nhớ đệm kết quả luật theo dòng, khóa theo luật, đích và đơn vị.")
    run.add_argument("--cap", type=int, default=2500)
    run.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"pages": command_pages, "run": command_run}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
