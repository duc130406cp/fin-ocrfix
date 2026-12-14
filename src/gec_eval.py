#!/usr/bin/env python3
"""v2 · Chấm chế độ ngữ pháp trên FinGram (kế hoạch v2 mục 5.6 "Chỉ số", eval_protocol_v2 mục 5).

- EN: ERRANT F0.5 (errant 3.0.2, spaCy en_core_web_sm), sửa theo vùng (start, end, chuỗi sửa) như
  errant_compare mặc định: bỏ noop và UNK; nhiều đáp án thì chọn đáp án cho F0.5 cộng dồn cao nhất
  ở từng câu (hòa: nhiều TP hơn, rồi ít FP hơn, rồi ít FN hơn).
- VI: bộ chấm M2 (MaxMatch, NUS M2 scorer 3.2) trên âm tiết và dấu câu theo fingram_build.tokenize;
  chỉnh sửa vàng tách từ đáp án như fingram_build.m2_block; tối đa 2 từ không đổi trong một chỉnh
  sửa gộp; nhiều đáp án thì chọn theo luật của M2 scorer.
- Phát hiện: P/R/F0.5 theo vùng (start, end) như errant_compare -ds (EN trên chỉnh sửa ERRANT, VI
  trên chỉnh sửa tách bằng difflib) và theo câu (câu có lỗi được đổi hay không).
- GLEU (Napoles và cộng sự 2016, như jfleg/eval/gleu.py): 4-gram, nhiều đáp án thì lấy trung bình
  của 500 lượt chọn ngẫu nhiên có seed một đáp án mỗi câu.
- Tỷ lệ báo động sai: tỷ lệ câu đúng (mọi đáp án trùng nguồn) mà đầu ra khác nguồn sau NFC và gộp
  khoảng trắng.
- Bộ đo lẫn chế độ: L3 đếm thêm chữ hoa đầu câu, thêm dấu câu cuối, mất mẩu ở đầu hoặc cuối (chỉ khi
  không đáp án nào có thay đổi đó); L4 đếm câu có số mà đầu ra làm mất hoặc nhân đôi số (sau khi
  trả placeholder `<Nk>` về giá trị) và câu còn placeholder lạ.

Dòng lệnh: chấm file dự đoán JSONL (id cộng một trong prediction, output, hypothesis) với
data/v2/fingram_{split}_{lang}.jsonl; in JSON, ghi thêm --out nếu có. Gold test (--split test, hoặc
bất kỳ --gold nào mà evaluate_v2.test_gold_identity nhận là file test) chỉ chấm với --official_test,
qua cùng kiểm tra giao thức và nhật ký truy cập test với evaluate_v2 (giao thức mục 12).
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import random
import sys
import unicodedata
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import evaluate_v2 as ev
import fingram_build as fb
import provenance
import train_common as tc
from edits import apply_word_edits, word_edits
from review import scores_for_edits
from v2paths import DATA_V2, V1PathError, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
BETA = 0.5
MAX_UNCHANGED = 2
GLEU_ORDER = 4
GLEU_ITERATIONS = 500
GLEU_SEED = 20261214
PREDICTION_FIELDS = ("prediction", "output", "hypothesis")
FINAL_PUNCT = tuple(".!?;:…")
ERRANT_VERSION = "3.0.2"


@dataclass
class Item:
    id: str
    lang: str
    source: str
    references: list[str]
    prediction: str
    origin: str = ""
    types: list[str] = field(default_factory=list)

    @property
    def correct(self) -> bool:
        return all(squash(ref) == squash(self.source) for ref in self.references)

    @property
    def changed(self) -> bool:
        return squash(self.prediction) != squash(self.source)


def squash(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def tokens(text: str) -> list[str]:
    return fb.tokenize(text)


def prf(tp: float, fp: float, fn: float, beta: float = BETA) -> tuple[float, float, float]:
    """P, R, F theo errant_compare: không có FP thì P = 1, không có FN thì R = 1."""
    p = tp / (tp + fp) if fp else 1.0
    r = tp / (tp + fn) if fn else 1.0
    f = (1 + beta**2) * p * r / (beta**2 * p + r) if p + r else 0.0
    return p, r, f


def score_dict(tp: float, fp: float, fn: float, beta: float = BETA) -> dict[str, float]:
    p, r, f = prf(tp, fp, fn, beta)
    return {"tp": tp, "fp": fp, "fn": fn, "p": round(p, 6), "r": round(r, 6),
            f"f{beta}": round(f, 6)}


def best_reference(local: Sequence[tuple[int, int, int]], total: tuple[int, int, int],
                   beta: float = BETA) -> int:
    """Chỉ số đáp án như errant_compare: F cộng dồn cao nhất, hòa thì TP, FP, FN của câu."""
    best, best_key = 0, None
    for index, (tp, fp, fn) in enumerate(local):
        f = prf(tp + total[0], fp + total[1], fn + total[2], beta)[2]
        key = (f, tp, -fp, -fn)
        if best_key is None or key > best_key:
            best, best_key = index, key
    return best


def cumulative(per_item: Sequence[Sequence[tuple[set, set]]], beta: float = BETA
               ) -> tuple[int, int, int]:
    """per_item: mỗi câu là danh sách (tập chỉnh sửa giả thuyết, tập chỉnh sửa vàng) theo đáp án."""
    total = (0, 0, 0)
    for options in per_item:
        local = [(len(h & g), len(h - g), len(g - h)) for h, g in options]
        chosen = local[best_reference(local, total, beta)]
        total = tuple(a + b for a, b in zip(total, chosen))
    return total


# M2 (MaxMatch)

M2Edit = tuple[str, int, int, str, str, int]
Node = tuple[int, int]
Edge = tuple[Node, Node]


def gold_edits(source_tokens: Sequence[str], reference_tokens: Sequence[str]
               ) -> list[tuple[int, int, str, list[str]]]:
    """Chỉnh sửa vàng của một đáp án, cùng cách tách với fingram_build.m2_block."""
    matcher = difflib.SequenceMatcher(None, list(source_tokens), list(reference_tokens),
                                      autojunk=False)
    return [(i1, i2, " ".join(source_tokens[i1:i2]), [" ".join(reference_tokens[j1:j2])])
            for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal"]


def _backpointers(src: Sequence[str], hyp: Sequence[str], sub_cost: int
                  ) -> dict[Node, list[tuple[Node, M2Edit]]]:
    rows, cols = len(src) + 1, len(hyp) + 1
    dist = [[0] * cols for _ in range(rows)]
    back: dict[Node, list[tuple[Node, M2Edit]]] = {}
    for i in range(1, rows):
        dist[i][0] = i
        back[(i, 0)] = [((i - 1, 0), ("del", i - 1, i, src[i - 1], "", 0))]
    for j in range(1, cols):
        dist[0][j] = j
        # Mọi phép chèn ở hàng đầu nằm trước token nguồn đầu tiên: vùng nguồn (0, 0).
        back[(0, j)] = [((0, j - 1), ("ins", 0, 0, "", hyp[j - 1], 0))]
    for i in range(1, rows):
        for j in range(1, cols):
            same = src[i - 1] == hyp[j - 1]
            substitution = dist[i - 1][j - 1] + (0 if same else sub_cost)
            deletion = dist[i - 1][j] + 1
            insertion = dist[i][j - 1] + 1
            best = min(substitution, deletion, insertion)
            dist[i][j] = best
            options = []
            if substitution == best:
                kind = "noop" if same else "sub"
                options.append(((i - 1, j - 1), (kind, i - 1, i, src[i - 1], hyp[j - 1],
                                                 1 if same else 0)))
            if deletion == best:
                options.append(((i - 1, j), ("del", i - 1, i, src[i - 1], "", 0)))
            if insertion == best:
                options.append(((i, j - 1), ("ins", i, i, "", hyp[j - 1], 0)))
            back[(i, j)] = options
    return back


def _graph(back: dict[Node, list[tuple[Node, M2Edit]]], end: Node
           ) -> tuple[list[Node], list[Edge], dict[Edge, M2Edit]]:
    """Lưới chỉnh sửa: duyệt theo chiều rộng ngược từ góc cuối qua mọi con trỏ tối ưu."""
    nodes: list[Node] = []
    seen: set[Node] = set()
    edges: list[Edge] = []
    edits: dict[Edge, M2Edit] = {}
    queue, queued = deque([end]), {end}
    while queue:
        node = queue.popleft()
        queued.discard(node)
        if node in seen:
            continue
        seen.add(node)
        nodes.append(node)
        for previous, edit in back.get(node, ()):
            edges.append((previous, node))
            edits[(previous, node)] = edit
            if previous not in queued:
                queue.append(previous)
                queued.add(previous)
    return nodes, edges, edits


def merge_m2_edits(first: M2Edit, second: M2Edit) -> M2Edit:
    """Gộp hai chỉnh sửa liền nhau thành một (cạnh bắc cầu của MaxMatch)."""
    kind1, start, _, orig1, cor1, same1 = first
    kind2, _, end, orig2, cor2, same2 = second
    unchanged = same1 + same2

    def join(a: str, b: str) -> str:
        return f"{a} {b}"

    if kind1 == "ins":
        if kind2 == "ins":
            return ("ins", start, end, "", join(cor1, cor2), unchanged)
        if kind2 == "del":
            return ("sub", start, end, orig2, cor1, unchanged)
        return ("sub", start, end, orig2, join(cor1, cor2), unchanged)
    if kind1 == "del":
        if kind2 == "ins":
            return ("sub", start, end, orig1, cor2, unchanged)
        if kind2 == "del":
            return ("del", start, end, join(orig1, orig2), "", unchanged)
        return ("sub", start, end, join(orig1, orig2), cor2, unchanged)
    if kind2 == "ins":
        return ("sub", start, end, orig1, join(cor1, cor2), unchanged)
    if kind2 == "del":
        return ("sub", start, end, join(orig1, orig2), cor1, unchanged)
    kind = "noop" if kind1 == "noop" and kind2 == "noop" else "sub"
    return (kind, start, end, join(orig1, orig2), join(cor1, cor2), unchanged)


def hypothesis_lattice(src: Sequence[str], hyp: Sequence[str], max_unchanged: int = MAX_UNCHANGED
                       ) -> tuple[list[Node], list[Edge], dict[Edge, float], dict[Edge, M2Edit]]:
    """Hợp hai lưới Levenshtein (chi phí thay 1 và 2), thêm cạnh bắc cầu chứa tối đa
    max_unchanged từ không đổi, rồi bỏ cạnh bắc cầu chỉ gồm từ không đổi."""
    end = (len(src), len(hyp))
    nodes1, edges1, edits1 = _graph(_backpointers(src, hyp, 1), end)
    nodes2, edges2, edits2 = _graph(_backpointers(src, hyp, 2), end)
    nodes = sorted(set(nodes1) | set(nodes2))
    edges = sorted(edges1 + edges2)
    edits = {**edits2, **edits1}
    dist: dict[Edge, float] = {edge: 1 for edge in edits}
    preds: dict[Node, set[Node]] = defaultdict(set)
    succs: dict[Node, set[Node]] = defaultdict(set)
    for a, b in edits:
        succs[a].add(b)
        preds[b].add(a)
    for middle in nodes:
        for left in sorted(preds[middle]):
            first = edits[(left, middle)]
            d1 = dist[(left, middle)]
            for right in sorted(succs[middle]):
                d2 = dist[(middle, right)]
                if d1 + d2 < dist.get((left, right), math.inf):
                    merged = merge_m2_edits(first, edits[(middle, right)])
                    if merged[-1] <= max_unchanged:
                        edges.append((left, right))
                        dist[(left, right)] = d1 + d2
                        edits[(left, right)] = merged
                        succs[left].add(right)
                        preds[right].add(left)
    index = 0
    while index < len(edges):
        edge = edges[index]
        edit = edits.get(edge)
        if edit is not None and edit[0] == "noop" and dist[edge] > 1:
            edges.remove(edge)
            dist[edge] = math.inf
            del edits[edge]
        index += 1
    return nodes, edges, dist, edits


def _matches(edit: M2Edit, gold: tuple[int, int, str, list[str]]) -> bool:
    return (edit[1] == gold[0] and edit[2] == gold[1] and edit[3] == gold[2]
            and edit[4] in gold[3])


def _weights(edges: Sequence[Edge], dist: dict[Edge, float], edits: dict[Edge, M2Edit],
             golds: Sequence[tuple[int, int, str, list[str]]]) -> dict[Edge, float]:
    """Cạnh khớp chỉnh sửa vàng nhận trọng số −|E|, cạnh sửa khác cộng epsilon; với chèn cùng vị
    trí, ghép lần lượt từ hai đầu như M2 scorer 3.2 để không ghép một chỉnh sửa vàng hai lần."""
    epsilon = 0.001
    weights = dict(dist)
    by_span: dict[tuple[int, int], list[Edge]] = {}
    gold_by_span: dict[tuple[int, int], list] = defaultdict(list)
    for edge in edges:
        if edge in edits:
            edit = edits[edge]
            by_span.setdefault((edit[1], edit[2]), []).append(edge)
    for gold in golds:
        gold_by_span[(gold[0], gold[1])].append(gold)
    negative = -len(edges)
    for span in sorted(by_span):
        group = sorted(by_span[span])
        candidates = gold_by_span[span]
        if span[0] != span[1]:
            for edge in group:
                if any(_matches(edits[edge], gold) for gold in candidates):
                    weights[edge] = negative
                elif edits[edge][0] != "noop":
                    weights[edge] += epsilon
            continue
        left, right, current = 0, len(group) - 1, 0
        g_left, g_right = 0, len(candidates) - 1
        while left <= right:
            edge = group[current]
            from_left = current == left
            order = range(g_left, g_right + 1)
            matched = False
            for i in (order if from_left else reversed(order)):
                if _matches(edits[edge], candidates[i]):
                    matched = True
                    weights[edge] = negative
                    if from_left:
                        g_left = i + 1
                    else:
                        g_right = i - 1
                    break
            if not matched and edits[edge][0] != "noop":
                weights[edge] += epsilon
            if matched and from_left:
                left += 1
                while left < len(group) and group[left][0] != group[current][1]:
                    weights[group[left]] += epsilon
                    left += 1
                current = left
            elif matched:
                right -= 1
                while right >= 0 and group[right][1] != group[current][0]:
                    weights[group[right]] += epsilon
                    right -= 1
                current = right
            elif from_left:
                left += 1
                current = right
            else:
                right -= 1
                current = left
    return weights


def _best_sequence(nodes: Sequence[Node], edges: Sequence[Edge], weights: dict[Edge, float],
                   edits: dict[Edge, M2Edit]) -> list[tuple[int, int, str, str]]:
    """Đường ngắn nhất từ (0, 0) bằng Bellman-Ford theo thứ tự cạnh; chỉnh sửa theo thứ tự ngược."""
    distance = {node: math.inf for node in nodes}
    distance[(0, 0)] = 0
    path: dict[Node, Node] = {}
    for _ in range(len(nodes) - 1):
        changed = False
        for edge in edges:
            start, end = edge
            weight = weights.get(edge, math.inf)
            if distance[start] + weight < distance[end]:
                distance[end] = distance[start] + weight
                path[end] = start
                changed = True
        if not changed:
            break
    node = max(nodes)
    sequence = []
    while node in path:
        previous = path[node]
        edit = edits[(previous, node)]
        if edit[0] != "noop":
            sequence.append((edit[1], edit[2], edit[3], edit[4]))
        node = previous
    return sequence


def _correct(sequence: Sequence[tuple[int, int, str, str]],
             golds: Sequence[tuple[int, int, str, list[str]]]) -> int:
    count, last = 0, 0
    for edit in reversed(sequence):
        for i in range(last, len(golds)):
            gold = golds[i]
            if edit[0] == gold[0] and edit[1] == gold[1] and edit[2] == gold[2] and edit[3] in gold[3]:
                count += 1
                last = i + 1
    return count


def _m2_f(correct: float, proposed: float, gold: float, beta: float) -> float:
    denominator = beta * beta * gold + proposed
    if not denominator:
        return 1.0 if correct == 0 else 0.0
    return (1 + beta * beta) * correct / denominator


def m2_sentence(src: Sequence[str], hyp: Sequence[str], gold_sets: Sequence[Sequence],
                max_unchanged: int = MAX_UNCHANGED) -> list[tuple[int, int, int]]:
    """(đúng, đề xuất, vàng) của câu cho từng đáp án."""
    nodes, edges, dist, edits = hypothesis_lattice(src, hyp, max_unchanged)
    result = []
    for golds in gold_sets:
        sequence = _best_sequence(nodes, edges, _weights(edges, dist, edits, golds), edits)
        result.append((_correct(sequence, golds), len(sequence), len(golds)))
    return result


def m2_score(items: Sequence[Item], beta: float = BETA, max_unchanged: int = MAX_UNCHANGED
             ) -> dict[str, float]:
    """M2 F0.5 trên token fingram_build.tokenize; mỗi đáp án là một người chú thích."""
    correct = proposed = gold = 0
    for item in items:
        src = tokens(item.source)
        gold_sets = [gold_edits(src, tokens(ref)) for ref in item.references]
        options = m2_sentence(src, tokens(item.prediction), gold_sets, max_unchanged)
        best_key, chosen = None, options[0]
        for c, e, g in options:
            f = _m2_f(correct + c, proposed + e, gold + g, beta)
            key = (f, correct + c, -((proposed + e) + beta * beta * (gold + g)))
            if best_key is None or key > best_key:
                best_key, chosen = key, (c, e, g)
        correct, proposed, gold = correct + chosen[0], proposed + chosen[1], gold + chosen[2]
    p = correct / proposed if proposed else 1.0
    r = correct / gold if gold else 1.0
    return {"correct": correct, "proposed": proposed, "gold": gold, "p": round(p, 6),
            "r": round(r, 6), f"f{beta}": round(_m2_f(correct, proposed, gold, beta), 6)}


# ERRANT


def load_errant() -> Any:
    import errant

    if getattr(errant, "__version__", ERRANT_VERSION) != ERRANT_VERSION:
        raise RuntimeError(f"Cần errant {ERRANT_VERSION}, đang có {errant.__version__}")
    return errant.load("en")


def errant_edits(annotator: Any, source: Any, text: str) -> list[tuple[int, int, str, str]]:
    corrected = annotator.parse(text, tokenise=True)
    return [(e.o_start, e.o_end, e.c_str, e.type) for e in annotator.annotate(source, corrected)]


def errant_score(items: Sequence[Item], annotator: Any, beta: float = BETA) -> dict[str, Any]:
    correction, detection = [], []
    for item in items:
        source = annotator.parse(item.source, tokenise=True)
        hyp = errant_edits(annotator, source, item.prediction)
        refs = [errant_edits(annotator, source, ref) for ref in item.references]
        hyp_c = {(s, e, c) for s, e, c, t in hyp if t != "UNK"}
        hyp_d = {(s, e) for s, e, _, _ in hyp}
        correction.append([(hyp_c, {(s, e, c) for s, e, c, t in ref if t != "UNK"})
                           for ref in refs])
        detection.append([(hyp_d, {(s, e) for s, e, _, _ in ref}) for ref in refs])
    return {"correction": score_dict(*cumulative(correction, beta), beta),
            "detection": score_dict(*cumulative(detection, beta), beta)}


def span_detection(items: Sequence[Item], beta: float = BETA) -> dict[str, Any]:
    """Phát hiện theo vùng trên token, chỉnh sửa tách bằng difflib."""
    per_item = []
    for item in items:
        src = tokens(item.source)
        hyp = {(s, e) for s, e, _, _ in gold_edits(src, tokens(item.prediction))}
        per_item.append([(hyp, {(s, e) for s, e, _, _ in gold_edits(src, tokens(ref))})
                         for ref in item.references])
    return score_dict(*cumulative(per_item, beta), beta)


def sentence_detection(items: Sequence[Item], beta: float = BETA) -> dict[str, Any]:
    tp = sum(1 for i in items if not i.correct and i.changed)
    fp = sum(1 for i in items if i.correct and i.changed)
    fn = sum(1 for i in items if not i.correct and not i.changed)
    return score_dict(tp, fp, fn, beta)


def false_alarm(items: Sequence[Item]) -> dict[str, Any]:
    correct = [i for i in items if i.correct]
    alarms = sum(i.changed for i in correct)
    return {"correct_sentences": len(correct), "alarms": alarms,
            "rate": round(alarms / len(correct), 6) if correct else None}


# GLEU


def _ngrams(words: Sequence[str], n: int) -> Counter:
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def gleu_stats(source: Sequence[str], hyp: Sequence[str], ref: Sequence[str],
               order: int = GLEU_ORDER) -> list[int]:
    stats = [len(hyp), len(ref)]
    for n in range(1, order + 1):
        h, s, r = _ngrams(hyp, n), _ngrams(source, n), _ngrams(ref, n)
        s_only = Counter({gram: count for gram, count in s.items() if gram not in r})
        stats.append(max(sum((h & r).values()) - sum((h & s_only).values()), 0))
        stats.append(max(len(hyp) + 1 - n, 0))
    return stats


def gleu_from_stats(stats: Sequence[float]) -> float:
    if any(value == 0 for value in stats):
        return 0.0
    c, r = stats[:2]
    log_precision = sum(math.log(x / y) for x, y in zip(stats[2::2], stats[3::2])) / GLEU_ORDER
    return math.exp(min(0.0, 1 - r / c) + log_precision)


def gleu(items: Sequence[Item], iterations: int = GLEU_ITERATIONS, seed: int = GLEU_SEED
         ) -> dict[str, Any]:
    prepared = [(tokens(i.source), tokens(i.prediction), [tokens(r) for r in i.references])
                for i in items]
    stats = [[gleu_stats(src, hyp, ref) for ref in refs] for src, hyp, refs in prepared]
    if all(len(options) == 1 for options in stats):
        iterations = 1
    rng = random.Random(seed)
    scores = []
    for _ in range(iterations):
        total = [0] * (2 + 2 * GLEU_ORDER)
        for options in stats:
            chosen = options[rng.randrange(len(options))] if len(options) > 1 else options[0]
            total = [a + b for a, b in zip(total, chosen)]
        scores.append(gleu_from_stats(total))
    mean = sum(scores) / len(scores)
    std = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
    return {"gleu": round(mean, 6), "std": round(std, 6), "iterations": iterations}


# Bộ đo lẫn chế độ


def _first_letter(text: str) -> str:
    return next((char for char in text if char.isalpha()), "")


def added_capital(source: str, output: str) -> bool:
    a, b = _first_letter(source), _first_letter(output)
    return bool(a) and a.islower() and b == a.upper()


def added_final_punct(source: str, output: str) -> bool:
    return not source.rstrip().endswith(FINAL_PUNCT) and output.rstrip().endswith(FINAL_PUNCT)


def truncation(source: str, output: str) -> tuple[bool, bool]:
    """(mất mẩu đầu, mất mẩu cuối): token đầu hoặc cuối của nguồn bị xóa khỏi đầu ra."""
    src = [t.casefold() for t in tokens(source)]
    out = [t.casefold() for t in tokens(output)]
    ops = [op for op in difflib.SequenceMatcher(None, src, out, autojunk=False).get_opcodes()
           if op[0] != "equal"]
    if not src or not ops:
        return False, False
    head = ops[0][0] == "delete" and ops[0][1] == 0
    tail = ops[-1][0] == "delete" and ops[-1][2] == len(src)
    return head, tail


def leakage_l3(items: Sequence[Item]) -> dict[str, Any]:
    """Thay đổi kiểu câu áp lên dòng rời; không tính khi một đáp án có cùng thay đổi."""
    counts: Counter[str] = Counter()
    checks: dict[str, Callable[[str, str], bool]] = {
        "added_capitalisation": added_capital,
        "added_final_punctuation": added_final_punct,
        "truncated_head": lambda s, o: truncation(s, o)[0],
        "truncated_tail": lambda s, o: truncation(s, o)[1],
    }
    for item in items:
        flagged = [name for name, check in checks.items()
                   if check(item.source, item.prediction)
                   and not any(check(item.source, ref) for ref in item.references)]
        counts.update(flagged)
        counts["items_with_any"] += bool(flagged)
    n = len(items)
    return {"items": n, **{name: {"count": counts[name], "rate": round(counts[name] / n, 6)
                                  if n else None}
                           for name in (*checks, "items_with_any")}}


def placeholder_check(source: str, output: str) -> dict[str, bool]:
    mapping = tc.number_placeholders(source)
    restored = tc.restore_placeholders(output, mapping)
    before = Counter(tc.PLACEHOLDER_RE.findall(source))
    after = Counter(tc.PLACEHOLDER_RE.findall(tc.PLACEHOLDER_TOKEN_RE.sub(" ", restored)))
    return {"lost": any(after[value] < count for value, count in before.items()),
            "duplicated": any(after[value] > count for value, count in before.items()),
            "unknown_placeholder": bool(tc.PLACEHOLDER_TOKEN_RE.search(restored)),
            "spurious_number": any(value not in before for value in after)}


def leakage_l4(items: Sequence[Item]) -> dict[str, Any]:
    with_numbers = [i for i in items if tc.PLACEHOLDER_RE.search(i.source)]
    counts: Counter[str] = Counter()
    for item in with_numbers:
        for name, flag in placeholder_check(item.source, item.prediction).items():
            counts[name] += flag
    n = len(with_numbers)
    names = ("lost", "duplicated", "unknown_placeholder", "spurious_number")
    return {"items_with_numbers": n,
            **{name: {"count": counts[name], "rate": round(counts[name] / n, 6) if n else None}
               for name in names}}


# Chấm


def evaluate(items: Sequence[Item], lang: str, annotator: Any = None,
             gleu_iterations: int = GLEU_ITERATIONS) -> dict[str, Any]:
    result: dict[str, Any] = {"items": len(items), "lang": lang}
    if lang == "en":
        annotator = annotator or load_errant()
        errant_result = errant_score(items, annotator)
        result["errant"] = errant_result["correction"]
        result["detection_span"] = errant_result["detection"]
        result["primary"] = {"metric": "errant_f0.5", "value": errant_result["correction"]["f0.5"]}
    else:
        result["m2"] = m2_score(items)
        result["detection_span"] = span_detection(items)
        result["primary"] = {"metric": "m2_f0.5", "value": result["m2"]["f0.5"]}
    result["detection_sentence"] = sentence_detection(items)
    result["gleu"] = gleu(items, gleu_iterations)
    result["false_alarm"] = false_alarm(items)
    result["L3"] = leakage_l3(items)
    result["L4"] = leakage_l4(items)
    return result


def evaluate_by_origin(items: Sequence[Item], lang: str, annotator: Any = None,
                       gleu_iterations: int = GLEU_ITERATIONS) -> dict[str, Any]:
    if lang == "en" and annotator is None:
        annotator = load_errant()
    report = {"overall": evaluate(items, lang, annotator, gleu_iterations), "by_origin": {}}
    groups: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        groups[item.origin or "unknown"].append(item)
    for origin, group in sorted(groups.items()):
        report["by_origin"][origin] = evaluate(group, lang, annotator, gleu_iterations)
    return report


def _reference_text(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("text") or value.get("target")
    if not isinstance(value, str):
        raise ValueError(f"Đáp án không hợp lệ: {value!r}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prediction_text(row: dict) -> str:
    for name in PREDICTION_FIELDS:
        if isinstance(row.get(name), str):
            return row[name]
    raise ValueError(f"{row.get('id')}: thiếu một trong các trường {PREDICTION_FIELDS}")


def load_items(gold_path: Path, prediction_path: Path, lang: str | None = None,
               threshold: float | None = None, scores_path: Path | None = None) -> list[Item]:
    if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Ngưỡng ngữ pháp phải trong [0, 1]")
    predictions = {str(row["id"]): row for row in read_jsonl(prediction_path)}
    scores = {str(row["id"]): row for row in read_jsonl(scores_path)} if scores_path else {}
    items, missing = [], []
    for row in read_jsonl(gold_path):
        if lang and row.get("lang") and row["lang"] != lang:
            continue
        rid = str(row["id"])
        if rid not in predictions:
            missing.append(rid)
            continue
        references = [_reference_text(ref) for ref in row.get("references") or [row["target"]]]
        predicted = predictions[rid]
        text = prediction_text(predicted)
        if threshold is not None and text != row["source"]:
            mapping = tc.number_placeholders(row["source"])
            source = tc.apply_placeholders(row["source"], mapping)
            masked = tc.apply_placeholders(text, mapping)
            edits = word_edits(source, masked)
            confidence = predicted.get("confidence")
            if confidence is not None:
                if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                        or not math.isfinite(confidence) or not 0 <= confidence <= 1):
                    raise ValueError(f"{rid}: độ tin cậy ngữ pháp không hợp lệ")
                probabilities = [confidence] * len(edits)
            elif rid in scores:
                probabilities = scores_for_edits(source, masked, scores[rid])
            else:
                raise ValueError(f"{rid}: thiếu độ tin cậy hoặc --scores để áp ngưỡng ngữ pháp")
            text = tc.restore_placeholders(apply_word_edits(source, [
                edit for edit, probability in zip(edits, probabilities)
                if probability is not None and probability >= threshold]), mapping)
        items.append(Item(id=rid, lang=row.get("lang") or lang or "", source=row["source"],
                          references=references, prediction=text,
                          origin=str(row.get("origin") or ""), types=list(row.get("types") or [])))
    if missing:
        raise ValueError(f"{len(missing)} câu thiếu dự đoán, ví dụ {missing[:3]}")
    return items


def gold_file(split: str, lang: str, data_dir: Path = DATA_V2) -> Path:
    return Path(data_dir) / f"fingram_{split}_{lang}.jsonl"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pred", type=Path, required=True, help="JSONL dự đoán: id, prediction.")
    parser.add_argument("--split", choices=("test", "dev"), default="dev")
    parser.add_argument("--lang", choices=("vi", "en"), required=True)
    parser.add_argument("--gold", type=Path, default=None,
                        help="Mặc định data/v2/fingram_{split}_{lang}.jsonl.")
    parser.add_argument("--gleu_iterations", type=int, default=GLEU_ITERATIONS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--official_test", action="store_true")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Ngưỡng đã chọn trên dev; chỉnh sửa thiếu điểm không được nhận.")
    parser.add_argument("--scores", type=Path, default=None, help="JSONL điểm token theo id.")
    parser.add_argument("--protocol_repo", type=Path, default=provenance.PROTOCOL_REPO)
    parser.add_argument("--access_log", type=Path, default=provenance.TEST_ACCESS_LOG)
    return parser.parse_args(argv)


def gate_test_access(args: argparse.Namespace, gold: Path) -> dict[str, str] | None:
    """Cùng luật với evaluate_v2: gold test nhận theo danh tính file, cần --official_test, giao
    thức đã đăng ký và một dòng nhật ký truy cập test; trả về thông tin giao thức hoặc None."""
    identity = ev.test_gold_identity(gold)
    touches_test = args.split == "test" or identity is not None
    if touches_test and not args.official_test:
        raise ev.EvaluationError(
            f"{gold} là gold của tập test ({identity or 'fingram_test'}): chỉ chấm với "
            "--official_test (giao thức mục 12)."
        )
    if args.official_test and not touches_test:
        raise ev.EvaluationError(
            f"--official_test chỉ dùng cho tập test; {gold} không phải gold test."
        )
    if not args.official_test:
        return None
    assert_v2_path(args.access_log)
    protocol = ev.check_protocol(args.protocol_repo)
    provenance.log_test_access({
        "tool": "gec_eval",
        "split": f"fingram_{args.split}",
        **protocol,
        "gold_files": {ev.display_path(gold): provenance.file_hash(gold)},
        "pred_files": {ev.display_path(args.pred): provenance.file_hash(args.pred)},
        "grammar_threshold": args.threshold,
        "scores_sha256": provenance.file_hash(args.scores) if args.scores else None,
    }, args.access_log)
    return protocol


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gold = Path(args.gold or gold_file(args.split, args.lang))
    try:
        protocol = gate_test_access(args, gold)
    except (ev.EvaluationError, V1PathError) as exc:
        sys.stderr.write(f"Lỗi: {exc}\n")
        return 1
    items = load_items(gold, args.pred, args.lang, args.threshold, args.scores)
    report = {"gold": str(gold).replace("\\", "/"), "prediction": str(args.pred).replace("\\", "/"),
              "official_test": protocol is not None,
              "grammar_threshold": args.threshold,
              "scores_sha256": provenance.file_hash(args.scores) if args.scores else None,
              "protocol_sha256": protocol["protocol_sha256"] if protocol else None,
              "protocol_commit": protocol["protocol_commit"] if protocol else None,
              **evaluate_by_origin(items, args.lang, gleu_iterations=args.gleu_iterations)}
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        if Path(args.out).resolve().is_relative_to(ROOT.resolve()):
            assert_v2_path(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
