#!/usr/bin/env python3
"""v2 · Tập scan thật: lấy mẫu trang và dòng, cắt dòng, OCR đại diện, đề xuất đích từ bản số.

Theo kế hoạch v2 mục 4.4–4.5 và giao thức mục 2 (nhãn scan). Đầu vào là các cặp bản scan ký và
bản số trong data/v2/sources_scan.csv và bảng ánh xạ trang theo từng trang scan của G1a trong
FIN_OCRFIX_DATA/g1a/scan/maps. Chạy trong container datagen (Tesseract 5.3.4, tessdata_fast,
PyMuPDF 1.28.0) với PYTHONPATH=/repo/src và OMP_THREAD_LIMIT=1.

Lệnh con:
- survey: với mỗi trang scan có trang số tương ứng nằm trong khoảng BCTC của bản số, dựng ảnh trang
  và tách dòng đúng như ứng dụng (document_ocr.recognize_lines, --psm 6), cắt từng dòng, OCR ảnh
  cắt bằng --psm 7 không tiền xử lý (chuỗi này là OCR đại diện), rồi ghép mờ với văn bản của trang
  số tương ứng. Ảnh cắt thấp dưới 10 px, cao hơn rộng hoặc cao quá 2,5 lần trung vị chiều cao dòng
  của trang (con dấu, chữ ký) không được OCR và không vào khung mẫu. Kết quả theo dòng ghi vào
  FIN_OCRFIX_DATA/v2/scan/survey/<cặp>.jsonl.
- freeze: chọn dòng theo thủ tục có seed dưới đây, dựng lại ảnh cắt của các dòng được xét, kiểm hash
  pixel và chuỗi OCR với survey, lưu PNG vào FIN_OCRFIX_DATA/v2/scan/crops/, ghi
  data/v2/scan_crops.jsonl, data/v2/scan_pages.jsonl, data/v2/scan_meta.json (kèm sha256 của mọi
  đầu ra) và data/v2/scan_ocr_features.jsonl (từ, độ tin cậy, hộp; không commit, mục 4.7).
- labels: khóa nhãn từ hai lượt đọc độc lập và lượt phân xử (FIN_OCRFIX_DATA/v2/labels), bỏ mục
  khớp dữ liệu huấn luyện trong báo cáo lọc ngược (--reverse_report, src/reverse_decontam.py), ghi
  data/v2/scan_eval_{vi,en}.jsonl, data/v2/scan_app_vi.jsonl, data/v2/scan_labels_meta.json và
  bảng kiểm tra ngẫu nhiên có seed 10% data/v2/spotcheck/scan_{eval,app}.csv.

Khóa nhãn: mục cả hai lượt đồng ý giữ đích đề xuất; cả hai không đồng ý với cùng chuỗi sửa thì lấy
chuỗi sửa đó; cả hai không đọc được thì loại (readers_unreadable); còn lại theo quyết định phân xử
(giữ đích đề xuất, lấy chuỗi sửa hoặc loại, arbitration_exclude). Phân loại này được tính lại từ
file của hai lượt đọc và phải khớp đúng với file phân xử. Đồng thuận và Cohen κ trước phân xử tính
trên quyết định nhị phân đồng ý / không đồng ý (gồm disagree, unsure, unreadable).

Ánh xạ trang (cố định từ bảng của G1a, không xem nội dung dòng): trang neo là các trang tin cậy
(điểm >= 0,5, cách ứng viên thứ hai >= 0,1) thuộc chuỗi đơn điệu dài nhất, như cột page_map. Trang
khác nhận trang số tốt nhất của G1a nếu trang đó nằm giữa hai trang neo kề (trước trang neo đầu và
sau trang neo cuối thì cận là đầu và cuối khoảng BCTC của bản số); nếu không thì trang không có
trang tương ứng và nằm ngoài khung mẫu.

Tầng trang: report (báo cáo của Ban Giám đốc, báo cáo kiểm toán, thông tin chung), statements (các
báo cáo chính), notes (thuyết minh). Ranh giới là trang đầu tiên có dòng tiêu đề bảng cân đối hoặc
báo cáo tình hình tài chính và trang đầu tiên sau đó có dòng tiêu đề thuyết minh, tìm trong 15 dòng
đầu của OCR trang (bỏ dấu, chữ thường; dòng không quá 12 từ, cụm tiêu đề bắt đầu trong 4 từ đầu
để chịu được ký tự nhiễu và tiền tố như "consolidated", "bản"); trang mục lục bị bỏ qua khi tìm ranh
giới. Dấu hiệu tiêu đề được tính lại ở freeze từ 15 dòng đầu đã lưu trong survey.

Lấy mẫu dòng (cố định trước khi xem kết quả ghép): mỗi cặp có chỉ tiêu số dòng có đích đề xuất (VI
scan 45 mỗi cặp, tổng 180; EN scan 60 mỗi cặp, tổng 120; scan mặc định ứng dụng 40 mỗi cặp, tổng
80), chia cho các ô (tầng, loại dòng) theo tỷ lệ trang tự nhiên của tầng nhân với 70% dòng văn xuôi
và 30% dòng số, làm tròn theo phần dư lớn nhất. Loại dòng tính trên OCR đại diện: prose là dòng qua
valid_target của v1 (5–40 từ) và không có khoảng trống lớn giữa hai từ có chữ hoặc số liền nhau (quá
1,8 lần chiều cao dòng, như bộ lọc large_gap của v1; từ chỉ gồm ký hiệu như '|' của đường kẻ bảng
không tính); numeric là dòng còn lại có chữ số, có chữ cái và từ hai từ trở lên; dòng khác không
được lấy. Trong mỗi ô, thứ tự xét là vòng lần lượt qua các trang theo khóa
sha256("<seed>:<cặp>:<trang>") rồi các dòng của trang theo khóa
sha256("<seed>:<cặp>:<trang>:<dòng>"); mọi dòng được xét đều được cố định (kể cả dòng không ghép
được), và việc xét dừng khi ô đủ số dòng có đích đề xuất. Ô thiếu dòng được bù bằng dòng cùng loại
của các tầng khác, rồi bằng loại còn lại.

Ghép đích (giao thức mục 2, cố định trước mọi đầu ra hệ thống trên scan): chuẩn hóa NFC, casefold,
gộp khoảng trắng; giữ dấu, chữ số và dấu câu. Ứng viên là mọi cửa sổ từ liên tiếp trên văn bản hiển
thị của trang số tương ứng (nửa trái hoặc phải nếu là trang đôi) theo hai thứ tự đọc: thứ tự khối
của PyMuPDF và thứ tự hàng (gom dòng theo tung độ, đọc trái sang phải), độ dài từ n_cs − d tới n + d
từ, với n là số từ của OCR, n_cs là số từ có chữ hoặc số và d = max(2, ⌈0,15n⌉). Điểm là fuzz.ratio
(0–100). Hai ứng viên khác vị trí khi không chung từ nào của trang. Nhận khi điểm tốt nhất >= 90 và
hơn ứng viên khác vị trí tốt nhất ít nhất 5 điểm (không có ứng viên khác vị trí thì chỉ xét ngưỡng
90); đích là nguyên văn các từ của cửa sổ đó.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
G1A_MAPS = DATA_ROOT / "g1a" / "scan" / "maps"
OUT_ROOT = DATA_ROOT / "v2" / "scan"
LABELS_DIR = DATA_ROOT / "v2" / "labels"
SOURCES = DATA_V2 / "sources_scan.csv"
SEED = 20261214

MATCH_MIN = 90.0
MATCH_MARGIN = 5.0
WINDOW_SLACK_MIN = 2
WINDOW_SLACK_FRACTION = 0.15
ANCHOR_SCORE = 0.5
ANCHOR_MARGIN = 0.1
PAD_FRACTION = 0.15
PAD_MIN = 3
MIN_CROP_HEIGHT = 10
TALL_FACTOR = 2.5
LARGE_GAP_FACTOR = 1.8
ROW_TOLERANCE = 0.5
HEAD_LINES = 15
PROSE_SHARE = 0.7
QUOTAS = {("scan", "vi"): 180, ("scan", "en"): 120, ("scan_app", "vi"): 80}
STRATA = ("report", "statements", "notes")
CATEGORIES = ("prose", "numeric")
STATUSES = ("proposed", "ambiguous", "low_score", "bad_target", "no_text")
MAP_FILES = {"RAL_vi": "RAL_vi_part.json", "KHG_vi": "KHG_vi_part.json"}
OCR_LANG = {"vi": "vie", "en": "eng"}

REMOVAL_REASONS = ("low_score", "ambiguous", "no_text", "readers_unreadable",
                   "arbitration_exclude")
LABEL_FIELDS = ("id", "lang", "doc_id", "page", "line", "stratum", "has_number", "crop_path",
                "crop_pixel_sha256", "ocr", "target")
LABEL_FILES = {("scan", "vi"): "scan_eval_vi.jsonl", ("scan", "en"): "scan_eval_en.jsonl",
               ("scan_app", "vi"): "scan_app_vi.jsonl"}
SPOTCHECK_FILES = {"scan": "scan_eval.csv", "scan_app": "scan_app.csv"}
SPOTCHECK_FIELDS = ("id", "crop_path", "ocr", "target", "checker_ok", "checker_note")
SPOTCHECK_FRACTION = 0.1
ARBITER_DECISIONS = ("accept_proposed", "accept_corrected", "exclude")
READER_MODELS = {"reader_a": "claude-opus-5-5", "reader_b": "gpt-6.1-sol",
                 "arbiter": "claude-opus-5-5"}

TITLE_LEAD = r"^(\S+ ){0,3}"
STATEMENT_TITLE = re.compile(
    TITLE_LEAD + r"(bang can doi ke toan|bao cao tinh hinh tai chinh|balance sheet|"
    r"statement of financial position)\b")
NOTES_TITLE = re.compile(
    TITLE_LEAD + r"(thuyet minh (cac )?bao cao tai chinh|"
    r"notes to the (separate |consolidated |interim )*financial statements)\b")
TOC_TITLE = re.compile(r"^(\S+ )?(muc luc|noi dung|contents|table of contents|index)\b")
TITLE_MAX_WORDS = 12


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def match_norm(text: str) -> str:
    """Chuẩn hóa để ghép: NFC, casefold, gộp khoảng trắng; giữ dấu, chữ số và dấu câu."""
    return " ".join(nfc(text).casefold().split())


def strip_accents(text: str) -> str:
    """Bỏ dấu, chữ thường, chỉ giữ chữ và số (dùng để tìm dòng tiêu đề trên OCR)."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.casefold()).split())


def sha_key(*parts: Any) -> str:
    return hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).hexdigest()


def unit_key(unit: str) -> int:
    """Thứ tự của một đơn vị trang số: '63L' < '63R' < '64'."""
    side = unit[-1] if unit[-1] in "LR" else ""
    return int(unit.rstrip("LR")) * 2 + (1 if side == "R" else 0)


def unit_page(unit: str) -> tuple[int, str | None]:
    side = unit[-1] if unit[-1] in "LR" else None
    return int(unit.rstrip("LR")), side


def anchor_chain(rows: Sequence[dict]) -> list[dict]:
    """Tìm chuỗi không giảm dài nhất trên các trang tin cậy."""
    good = [row for row in rows if row["digital"] and row["score"] >= ANCHOR_SCORE
            and row["margin"] >= ANCHOR_MARGIN]
    keys = [unit_key(row["digital"]) for row in good]
    best = [1] * len(good)
    prev = [-1] * len(good)
    for i in range(len(good)):
        for j in range(i):
            if keys[j] <= keys[i] and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    chain: list[dict] = []
    if good:
        i = max(range(len(good)), key=lambda k: best[k])
        while i >= 0:
            chain.append(good[i])
            i = prev[i]
        chain.reverse()
    return chain


def page_map(rows: Sequence[dict], fs_start: int, fs_end: int) -> dict[int, dict[str, Any]]:
    """Trang số tương ứng của từng trang scan: anchor, bracket hoặc none (xem docstring module)."""
    chain = anchor_chain(rows)
    anchors = {row["scan_page"]: row["digital"] for row in chain}
    anchor_pages = sorted(anchors)
    low_bound, high_bound = unit_key(f"{fs_start}"), unit_key(f"{fs_end}R")
    result: dict[int, dict[str, Any]] = {}
    for row in rows:
        page = row["scan_page"]
        if page in anchors:
            result[page] = {"unit": anchors[page], "kind": "anchor", "score": row["score"]}
            continue
        before = [p for p in anchor_pages if p < page]
        after = [p for p in anchor_pages if p > page]
        low = unit_key(anchors[before[-1]]) if before else low_bound
        high = unit_key(anchors[after[0]]) if after else high_bound
        unit = row["digital"]
        if unit and low <= unit_key(unit) <= high:
            result[page] = {"unit": unit, "kind": "bracket", "score": row["score"]}
        else:
            result[page] = {"unit": None, "kind": "none", "score": row["score"]}
    for page, info in result.items():
        if info["unit"] is not None:
            number = unit_page(info["unit"])[0]
            if not fs_start <= number <= fs_end:
                result[page] = {"unit": None, "kind": "outside_fs", "score": info["score"]}
    return result


def title_markers(lines: Sequence[str]) -> dict[str, bool]:
    """Dòng tiêu đề trong HEAD_LINES dòng đầu của OCR trang (bỏ dấu, chữ thường)."""
    found = {"statements": False, "notes": False, "toc": False}
    for line in lines[:HEAD_LINES]:
        text = strip_accents(line)
        if not text or len(text.split()) > TITLE_MAX_WORDS:
            continue
        found["statements"] |= bool(STATEMENT_TITLE.search(text))
        found["notes"] |= bool(NOTES_TITLE.search(text))
        found["toc"] |= bool(TOC_TITLE.search(text))
    return found


def page_strata(markers: dict[int, dict[str, bool]]) -> dict[int, str]:
    """Tầng của từng trang theo thứ tự trang: report, rồi statements, rồi notes."""
    pages = sorted(markers)
    usable = [p for p in pages if not markers[p].get("toc")]
    statements = next((p for p in usable if markers[p]["statements"]), None)
    notes = None
    if statements is not None:
        notes = next((p for p in usable if p > statements and markers[p]["notes"]), None)
    strata = {}
    for page in pages:
        if statements is None or page < statements:
            strata[page] = "report"
        elif notes is None or page < notes:
            strata[page] = "statements"
        else:
            strata[page] = "notes"
    return strata


def line_category(text: str, words: Sequence[dict], height: float) -> str:
    """prose, numeric hoặc other; tính trên OCR đại diện và hộp từ của ảnh cắt."""
    import build_dataset as bd

    tokens = text.split()
    boxes = [word["box"] for word in words if any(char.isalnum() for char in word["w"])]
    large_gap = any(right[0] - left[2] > LARGE_GAP_FACTOR * height
                    for left, right in zip(boxes, boxes[1:]))
    if bd.valid_target(text) and not large_gap:
        return "prose"
    if (len(tokens) >= 2 and any(char.isdigit() for char in text)
            and any(char.isalpha() for char in text)):
        return "numeric"
    return "other"


def target_ok(text: str) -> bool:
    return bool(text) and "\ufffd" not in text and not any(
        unicodedata.category(char) in {"Cc", "Cf", "Co", "Cs", "Cn"} for char in text)


def reading_streams(lines: Sequence[dict]) -> tuple[list[str], list[list[int]]]:
    """Lấy các từ của trang số và chỉ số thứ tự đọc theo khối hoặc hàng."""
    words: list[str] = []
    spans: list[list[int]] = []
    for line in lines:
        tokens = nfc(line["text"]).split()
        spans.append(list(range(len(words), len(words) + len(tokens))))
        words.extend(tokens)
    block = [i for span in spans for i in span]

    def middle(i: int) -> float:
        return (lines[i]["bbox"][1] + lines[i]["bbox"][3]) / 2

    order = sorted(range(len(lines)), key=lambda i: (middle(i), lines[i]["bbox"][0]))
    rows: list[list[int]] = []
    for i in order:
        y0, y1 = lines[i]["bbox"][1], lines[i]["bbox"][3]
        if rows:
            head = lines[rows[-1][0]]["bbox"]
            tolerance = ROW_TOLERANCE * min(y1 - y0, head[3] - head[1])
            if abs(middle(i) - middle(rows[-1][0])) <= tolerance:
                rows[-1].append(i)
                continue
        rows.append([i])
    row_order = [w for row in rows for i in sorted(row, key=lambda k: lines[k]["bbox"][0])
                 for w in spans[i]]
    return words, [block, row_order]


def window_lengths(query: str) -> range:
    """Tính khoảng độ dài cửa sổ từ số từ OCR và mức chênh cho phép."""
    tokens = query.split()
    n = len(tokens)
    if not n:
        return range(0)
    alnum = sum(any(char.isalnum() for char in token) for token in tokens)
    slack = max(WINDOW_SLACK_MIN, math.ceil(WINDOW_SLACK_FRACTION * n))
    return range(max(1, alnum - slack), n + slack + 1)


def align(ocr_text: str, words: Sequence[str], streams: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Ghép OCR đại diện với các cửa sổ từ của trang số; trả về điểm, biên và đích đề xuất."""
    import numpy as np
    from rapidfuzz import fuzz, process

    query = match_norm(ocr_text)
    lengths = window_lengths(query)
    empty = {"score": 0.0, "second": None, "margin": None, "target": None, "span": None}
    if not lengths or not words:
        return empty
    normed = [match_norm(word) for word in words]
    windows: list[tuple[int, int, int]] = []
    choices: list[str] = []
    for stream_no, stream in enumerate(streams):
        for length in lengths:
            for start in range(0, len(stream) - length + 1):
                windows.append((stream_no, start, length))
                choices.append(" ".join(normed[i] for i in stream[start:start + length]))
    if not choices:
        return empty
    scores = process.cdist([query], choices, scorer=fuzz.ratio, dtype=np.float32, workers=1)[0]
    order = np.argsort(-scores, kind="stable")
    best = int(order[0])
    stream_no, start, length = windows[best]
    best_ids = set(streams[stream_no][start:start + length])
    second = None
    for index in order[1:]:
        s_no, s_start, s_len = windows[int(index)]
        if best_ids.isdisjoint(streams[s_no][s_start:s_start + s_len]):
            second = float(scores[int(index)])
            break
    score = round(float(scores[best]), 2)
    ids = list(streams[stream_no][start:start + length])
    return {
        "score": score,
        "second": None if second is None else round(second, 2),
        "margin": None if second is None else max(0.0, round(score - second, 2)),
        "target": nfc(" ".join(words[i] for i in ids)),
        "span": {"stream": ("block", "row")[stream_no], "start": start, "length": length,
                 "word_ids": [min(ids), max(ids)]},
    }


def match_status(result: dict[str, Any]) -> str:
    if result["target"] is None:
        return "no_text"
    if result["score"] < MATCH_MIN:
        return "low_score"
    if result["margin"] is not None and result["margin"] < MATCH_MARGIN:
        return "ambiguous"
    if not target_ok(result["target"]):
        return "bad_target"
    return "proposed"


def largest_remainder(total: int, weights: dict[Any, float]) -> dict[Any, int]:
    """Chia total theo trọng số, làm tròn theo phần dư lớn nhất (hòa thì theo thứ tự khóa)."""
    mass = sum(weights.values())
    if total <= 0 or mass <= 0:
        return {key: 0 for key in weights}
    exact = {key: total * weight / mass for key, weight in weights.items()}
    counts = {key: math.floor(value) for key, value in exact.items()}
    rest = total - sum(counts.values())
    for key in sorted(weights, key=lambda k: (-(exact[k] - counts[k]), str(k)))[:rest]:
        counts[key] += 1
    return counts


def cell_quotas(total: int, page_counts: dict[str, int]) -> dict[tuple[str, str], int]:
    weights = {(stratum, category): page_counts.get(stratum, 0) * share
               for stratum in STRATA
               for category, share in zip(CATEGORIES, (PROSE_SHARE, 1 - PROSE_SHARE))}
    return largest_remainder(total, weights)


def visit_order(candidates: Sequence[dict], seed: int, pair: str) -> list[dict]:
    """Vòng lần lượt qua các trang (khóa trang), trong trang theo khóa dòng."""
    by_page: dict[int, list[dict]] = defaultdict(list)
    for row in candidates:
        by_page[row["page"]].append(row)
    keyed = []
    for page, rows in by_page.items():
        page_key = sha_key(seed, pair, page)
        rows = sorted(rows, key=lambda r: sha_key(seed, pair, page, r["line"]))
        keyed.extend(((rank, page_key), row) for rank, row in enumerate(rows))
    return [row for _, row in sorted(keyed, key=lambda item: item[0])]


def select_pair(candidates: Sequence[dict], strata_pages: dict[str, int], total: int,
                seed: int, pair: str) -> tuple[list[dict], dict[str, Any]]:
    """Thủ tục chọn của một cặp; trả về các dòng được xét (theo thứ tự xét) và nhật ký chỉ tiêu."""
    quotas = cell_quotas(total, strata_pages)
    pool: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in candidates:
        if row["category"] in CATEGORIES and row["stratum"] in STRATA:
            pool[(row["stratum"], row["category"])].append(row)
    ordered = {cell: visit_order(rows, seed, pair) for cell, rows in pool.items()}
    examined: list[dict] = []
    seen: set[tuple[int, int]] = set()
    accepted: Counter[tuple[str, str]] = Counter()

    def take(rows: Iterable[dict], need: int, cell: tuple[str, str]) -> int:
        for row in rows:
            if need <= 0:
                break
            key = (row["page"], row["line"])
            if key in seen:
                continue
            seen.add(key)
            examined.append({**row, "cell": list(cell)})
            if row["status"] == "proposed":
                accepted[cell] += 1
                need -= 1
        return need

    shortfall = {}
    for cell in sorted(quotas):
        missing = take(ordered.get(cell, []), quotas[cell], cell)
        if missing:
            shortfall[cell] = missing
    log: dict[str, Any] = {"quotas": {"/".join(c): q for c, q in sorted(quotas.items())},
                           "shortfall_first_pass": {"/".join(c): m for c, m in shortfall.items()}}
    fallback = []
    for category in CATEGORIES:
        need = sum(m for (s, c), m in shortfall.items() if c == category)
        if not need:
            continue
        others = sorted((s for s in STRATA if strata_pages.get(s)),
                        key=lambda s: (-strata_pages[s], STRATA.index(s)))
        for stratum in others:
            need = take(ordered.get((stratum, category), []), need, (stratum, category))
        other = CATEGORIES[1 - CATEGORIES.index(category)]
        for stratum in others:
            need = take(ordered.get((stratum, other), []), need, (stratum, other))
        fallback.append({"category": category, "unfilled": need})
    log["fallback"] = fallback
    log["accepted"] = {"/".join(c): n for c, n in sorted(accepted.items())}
    return examined, log


def pair_quotas(pairs: Sequence[dict]) -> dict[str, int]:
    """Chỉ tiêu dòng có đích đề xuất của từng cặp: QUOTAS chia đều theo (tập, ngôn ngữ)."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for pair in pairs:
        groups[(pair["set"], pair["lang"])].append(pair["pair"])
    result = {}
    for key, names in groups.items():
        result.update(largest_remainder(QUOTAS[key], {name: 1.0 for name in sorted(names)}))
    return result


def read_sources(path: Path = SOURCES) -> list[dict[str, Any]]:
    """Các cặp scan/bản số của data/v2/sources_scan.csv."""
    import csv

    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_pair: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_pair[row["pair"]][row["role"]] = row
    pairs = []
    for name in sorted(by_pair):
        scan, digital = by_pair[name]["scan"], by_pair[name]["digital"]
        pairs.append({
            "pair": name, "ticker": scan["ticker"], "lang": scan["lang"], "set": scan["split"],
            "scan_doc_id": scan["doc_id"], "scan_file": scan["filename"],
            "scan_sha256": scan["sha256"], "digital_doc_id": digital["doc_id"],
            "digital_file": digital["filename"], "digital_sha256": digital["sha256"],
            "fs_start": int(digital["fs_page_start"]), "fs_end": int(digital["fs_page_end"]),
            "map_file": MAP_FILES.get(name, f"{name}.json"),
        })
    return pairs


def render_page(pdf_path: Path, page_no: int):
    """Ảnh trang theo đúng quy tắc tỷ lệ của document_ocr.render_document (200 dpi, có trần)."""
    import pymupdf
    from PIL import Image

    from document_ocr import MAX_PIXELS

    with pymupdf.open(pdf_path) as document:
        source = document[page_no - 1]
        width, height = source.rect.width, source.rect.height
        scale = min(200 / 72, 4000 / max(width, height), math.sqrt(MAX_PIXELS / (width * height)))
        pixmap = source.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                                   colorspace=pymupdf.csRGB, alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        return image, scale, document.page_count


def crop_box(bbox: dict[str, int], size: tuple[int, int]) -> list[int]:
    """Hộp cắt: hộp dòng của bước tách dòng nới PAD_FRACTION chiều cao (ít nhất PAD_MIN px)."""
    pad = max(PAD_MIN, round(PAD_FRACTION * bbox["height"]))
    return [max(0, bbox["x"] - pad), max(0, bbox["y"] - pad),
            min(size[0], bbox["x"] + bbox["width"] + pad),
            min(size[1], bbox["y"] + bbox["height"] + pad)]


def median_height(boxes: Sequence[dict]) -> float | None:
    """Trung vị chiều cao hộp dòng của bước tách dòng trên một trang."""
    heights = sorted(box["bbox"]["height"] for box in boxes)
    if not heights:
        return None
    middle = len(heights) // 2
    return float(heights[middle] if len(heights) % 2 else
                 (heights[middle - 1] + heights[middle]) / 2)


def crop_skip(bbox: dict[str, int], crop_height: int, median: float | None) -> str | None:
    """Lý do không OCR một ảnh cắt: quá thấp, cao hơn rộng hoặc cao quá TALL_FACTOR lần trung vị
    chiều cao dòng của trang (con dấu, chữ ký, khối hình bị gom thành một dòng)."""
    if crop_height < MIN_CROP_HEIGHT:
        return "too_small"
    if bbox["height"] > bbox["width"]:
        return "not_a_line"
    if median and bbox["height"] > TALL_FACTOR * median:
        return "too_tall"
    return None


def digital_lines(pdf_path: Path, unit: str) -> list[dict[str, Any]]:
    """Các dòng văn bản hiển thị, nằm ngang của một trang số hoặc một nửa trang đôi."""
    import pymupdf

    import datagen_v2 as dg

    number, side = unit_page(unit)
    with pymupdf.open(pdf_path) as document:
        page = document[number - 1]
        rect = page.rect
        middle = rect.x0 + rect.width / 2
        lines = []
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                if tuple(line["dir"]) != (1.0, 0.0):
                    continue
                spans = [span for span in line["spans"]
                         if span.get("alpha", 255) != 0
                         and not any(name in span["font"].casefold() for name in dg.HIDDEN_FONTS)]
                text = " ".join("".join(span["text"] for span in spans).split())
                if not text:
                    continue
                x0, y0, x1, y1 = line["bbox"]
                center = (x0 + x1) / 2
                if side == "L" and center >= middle or side == "R" and center < middle:
                    continue
                lines.append({"text": nfc(text), "bbox": [x0, y0, x1, y1]})
    return lines


def survey_page(task: tuple[dict[str, Any], int, dict[str, Any], str]) -> dict[str, Any]:
    """Dựng trang scan, tách dòng như ứng dụng, OCR từng ảnh cắt và ghép với trang số."""
    import datagen_v2 as dg
    from document_ocr import DocumentPage, recognize_lines

    pair, page_no, mapping, data_root = task
    root = Path(data_root)
    started = time.perf_counter()
    image, scale, page_count = render_page(root / pair["scan_file"], page_no)
    page = DocumentPage(image, "pdf", page_no, page_count, pair["scan_sha256"])
    error = None
    try:
        boxes = recognize_lines(page, pair["lang"])["line_boxes"]
    except RuntimeError as exc:
        if "timeout" not in str(exc).casefold():
            raise
        boxes, error = [], "segmentation_timeout"
    texts = [line["text"] for line in boxes]
    unit_lines = digital_lines(root / pair["digital_file"], mapping["unit"])
    words, streams = reading_streams(unit_lines)
    median = median_height(boxes)
    rows = []
    for index, line in enumerate(boxes):
        box = crop_box(line["bbox"], image.size)
        crop = image.crop(tuple(box))
        row: dict[str, Any] = {
            "pair": pair["pair"], "page": page_no, "line": index, "seg_text": nfc(line["text"]),
            "line_bbox": [line["bbox"][k] for k in ("x", "y", "width", "height")],
            "bbox": box, "crop_pixel_sha256": dg.pixel_sha256(crop),
        }
        skip = crop_skip(line["bbox"], crop.height, median)
        ocr = None
        if skip is None:
            try:
                ocr = dg.ocr_image(crop, pair["lang"])
            except RuntimeError as exc:
                if "timeout" not in str(exc).casefold():
                    raise
                skip = "ocr_timeout"
        if ocr is None:
            row.update({"ocr": "", "words": [], "category": "other", "status": "no_text",
                        "skip": skip})
            rows.append(row)
            continue
        row.update({"ocr": ocr["text"], "words": ocr["words"],
                    "category": line_category(ocr["text"], ocr["words"], line["bbox"]["height"])})
        result = align(ocr["text"], words, streams)
        row.update({"match": result, "status": match_status(result)})
        rows.append(row)
    return {
        "pair": pair["pair"], "page": page_no, "unit": mapping["unit"], "map_kind": mapping["kind"],
        "map_score": mapping["score"], "render_scale": round(scale, 6),
        "size": list(image.size), "page_pixel_sha256": dg.pixel_sha256(image),
        "markers": title_markers(texts), "head": texts[:HEAD_LINES], "n_lines": len(rows),
        "median_height": median, "digital_words": len(words), "error": error,
        "seconds": round(time.perf_counter() - started, 2), "lines": rows,
    }


def pair_frame(pair: dict[str, Any]) -> dict[int, dict[str, Any]]:
    path = G1A_MAPS / pair["map_file"]
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return page_map(rows, pair["fs_start"], pair["fs_end"])


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    import datagen_v2 as dg

    return dg.write_jsonl(path, rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def survey_path(out_root: Path, pair: str) -> Path:
    return Path(out_root) / "survey" / f"{pair}.jsonl"


def command_survey(args: argparse.Namespace) -> int:
    import datagen_v2 as dg

    pairs = [p for p in read_sources(args.sources) if not args.pairs or p["pair"] in args.pairs]
    for pair in pairs:
        for key in ("scan", "digital"):
            actual = file_sha256(args.data_root / pair[f"{key}_file"])
            if actual != pair[f"{key}_sha256"]:
                raise RuntimeError(f"{pair['pair']}: sha256 của {pair[f'{key}_file']} không khớp")
    tasks = []
    for pair in pairs:
        frame = pair_frame(pair)
        pages = sorted(p for p, info in frame.items() if info["unit"])
        if args.max_pages:
            pages = pages[:args.max_pages]
        tasks.extend((pair, page, frame[page], str(args.data_root)) for page in pages)
    print(f"[scan] {len(tasks)} trang của {len(pairs)} cặp", flush=True)
    results: dict[str, list[dict]] = defaultdict(list)
    started = time.perf_counter()
    for i, result in enumerate(dg.run_pool(survey_page, tasks, args.workers, chunksize=1), 1):
        results[result["pair"]].append(result)
        if i % 20 == 0 or i == len(tasks):
            print(f"[scan] {i}/{len(tasks)} trang, {time.perf_counter() - started:.0f} s",
                  flush=True)
    for pair in pairs:
        rows = sorted(results[pair["pair"]], key=lambda r: r["page"])
        write_jsonl(survey_path(args.out_root, pair["pair"]), rows)
    meta_path = Path(args.out_root) / "survey" / "survey_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if meta.get("versions") not in (None, dg.row_versions()):
        meta = {}
    runs = meta.get("runs", {})
    for pair in pairs:
        pages = results[pair["pair"]]
        lines = [line for page in pages for line in page["lines"]]
        runs[pair["pair"]] = {
            "pages": len(pages), "lines": len(lines),
            "page_errors": sum(1 for page in pages if page.get("error")),
            "skips": dict(sorted(Counter(line["skip"] for line in lines
                                         if line.get("skip")).items())),
            "environment": dg.environment(),
        }
    dg.write_json(meta_path, {"versions": dg.row_versions(), "runs": dict(sorted(runs.items())),
                              "seconds_last_run": round(time.perf_counter() - started, 1)})
    return 0


def crop_png(task: tuple[dict[str, Any], dict[str, Any], str, str]) -> dict[str, Any]:
    """Dựng lại ảnh cắt, kiểm hash pixel với survey, OCR lại và ghi PNG."""
    import datagen_v2 as dg

    pair, row, data_root, crops_dir = task
    image, _, _ = render_page(Path(data_root) / pair["scan_file"], row["page"])
    crop = image.crop(tuple(row["bbox"]))
    pixel = dg.pixel_sha256(crop)
    ocr = dg.ocr_image(crop, pair["lang"]) if crop.height >= MIN_CROP_HEIGHT else {"text": ""}
    path = Path(crops_dir) / f"{row['id']}.png"
    buffer = io.BytesIO()
    crop.save(buffer, format="PNG")
    path.write_bytes(buffer.getvalue())
    return {"id": row["id"], "pixel_sha256": pixel, "ocr": ocr["text"],
            "png_sha256": hashlib.sha256(buffer.getvalue()).hexdigest()}


def crop_id(pair: dict[str, Any], page: int, line: int) -> str:
    return f"{pair['set']}_{pair['ticker']}_{pair['lang']}_p{page:03d}_l{line:03d}"


def has_digit(text: str) -> bool:
    return any(char.isdigit() for char in text)


def upper_share(text: str) -> float | None:
    letters = [char for char in text if char.isalpha()]
    return sum(char.isupper() for char in letters) / len(letters) if len(letters) >= 5 else None


def case_differs(ocr: str, target: str | None) -> bool:
    """Cờ cho lượt kiểm tra trực quan: ghép bỏ qua chữ hoa nên đích có thể khác kiểu chữ in (dòng
    in hoa toàn bộ mà bản số viết thường); cờ bật khi tỷ lệ chữ hoa lệch quá 0,5."""
    if target is None:
        return False
    left, right = upper_share(ocr), upper_share(target)
    return left is not None and right is not None and abs(left - right) > 0.5


def composition(rows: Sequence[dict]) -> dict[str, Any]:
    import build_dataset as bd

    proposed = [row for row in rows if row["status"] == "proposed"]
    count = len(proposed)
    prose = sum(row["category"] == "prose" for row in proposed)
    numeric = sum(has_digit(row["ocr_proxy"]) for row in proposed)
    return {"proposed": count, "prose": prose, "with_digit": numeric,
            "prose_share": round(prose / count, 4) if count else None,
            "digit_share": round(numeric / count, 4) if count else None,
            "target_prose": sum(bd.valid_target(row["proposed_target"]) for row in proposed)}


def command_freeze(args: argparse.Namespace) -> int:
    import datagen_v2 as dg

    pairs = read_sources(args.sources)
    quotas = pair_quotas(pairs)
    crops_dir = Path(args.out_root) / "crops"
    assert_v2_path(crops_dir)
    crops_dir.mkdir(parents=True, exist_ok=True)
    survey_meta = json.loads((Path(args.out_root) / "survey" / "survey_meta.json")
                             .read_text(encoding="utf-8"))
    if survey_meta["versions"] != dg.row_versions():
        raise RuntimeError("survey chạy với phiên bản OCR khác phiên bản hiện tại")
    crops: list[dict] = []
    features: list[dict] = []
    page_rows: list[dict] = []
    report: dict[str, Any] = {}
    tasks = []
    for pair in pairs:
        frame = pair_frame(pair)
        survey = dg.read_jsonl(survey_path(args.out_root, pair["pair"]))
        timeouts = sum(1 for page in survey if page.get("error")) + sum(
            1 for page in survey for line in page["lines"] if line.get("skip") == "ocr_timeout")
        if timeouts:
            raise RuntimeError(f"{pair['pair']}: survey có {timeouts} lần Tesseract quá thời gian; "
                               "chạy lại survey cho cặp này")
        surveyed = {page["page"]: page for page in survey}
        markers = {page["page"]: title_markers(page["head"]) for page in survey}
        strata = page_strata(markers)
        in_frame = {p for p, page in surveyed.items() if page["n_lines"]}
        strata_pages = Counter(strata[p] for p in in_frame)
        for scan_page in sorted(frame):
            info = frame[scan_page]
            page = surveyed.get(scan_page)
            page_rows.append({
                "pair": pair["pair"], "scan_page": scan_page, "unit": info["unit"],
                "map_kind": info["kind"], "map_score": info["score"],
                "stratum": strata.get(scan_page), "in_frame": scan_page in in_frame,
                "n_lines": page["n_lines"] if page else None,
                "size": page["size"] if page else None,
                "page_pixel_sha256": page["page_pixel_sha256"] if page else None,
                "markers": markers.get(scan_page),
            })
        candidates = [{**line, "stratum": strata[page["page"]]}
                      for page in survey for line in page["lines"]]
        examined, log = select_pair(candidates, dict(strata_pages), quotas[pair["pair"]],
                                    args.seed, pair["pair"])
        frame_lines = Counter((row["category"], row["status"]) for row in candidates)
        for order, row in enumerate(examined):
            page = surveyed[row["page"]]
            match = row.get("match") or {}
            record = {
                "id": crop_id(pair, row["page"], row["line"]), "set": pair["set"],
                "company": pair["ticker"], "lang": pair["lang"], "pair": pair["pair"],
                "doc_id": pair["scan_doc_id"], "page": row["page"], "line": row["line"],
                "stratum": row["stratum"], "category": row["category"],
                "has_number": has_digit(row["ocr"]), "visit": order,
                "bbox": row["bbox"], "line_bbox": row["line_bbox"],
                "render_scale": page["render_scale"],
                "crop_path": f"v2/scan/crops/{crop_id(pair, row['page'], row['line'])}.png",
                "crop_pixel_sha256": row["crop_pixel_sha256"], "crop_png_sha256": None,
                "ocr_proxy": row["ocr"], "digital_doc_id": pair["digital_doc_id"],
                "digital_unit": page["unit"], "map_kind": page["map_kind"],
                "proposed_target": match.get("target") if row["status"] == "proposed" else None,
                "best_target": match.get("target"), "match_score": match.get("score"),
                "second_score": match.get("second"), "match_margin": match.get("margin"),
                "match_span": match.get("span"), "status": row["status"],
                "case_differs": case_differs(row["ocr"], match.get("target")),
            }
            crops.append(record)
            features.append({"id": record["id"], "pixel_sha256": row["crop_pixel_sha256"],
                             "words": row["words"]})
            tasks.append((pair, record, str(args.data_root), str(crops_dir)))
        report[pair["pair"]] = {
            "set": pair["set"], "lang": pair["lang"], "quota": quotas[pair["pair"]],
            "pages_mapped": sum(1 for info in frame.values() if info["unit"]),
            "map_kinds": dict(Counter(info["kind"] for info in frame.values())),
            "frame_pages": dict(sorted(strata_pages.items())),
            "frame_lines": {f"{c}/{s}": n for (c, s), n in sorted(frame_lines.items())},
            "selection": log, "examined": len(examined),
            "examined_status": dict(Counter(row["status"] for row in examined)),
        }
    checked = {}
    for result in dg.run_pool(crop_png, tasks, args.workers, chunksize=1):
        checked[result["id"]] = result
    by_id = {row["id"]: row for row in crops}
    for crop_identifier, result in checked.items():
        row = by_id[crop_identifier]
        if result["pixel_sha256"] != row["crop_pixel_sha256"] or result["ocr"] != row["ocr_proxy"]:
            raise RuntimeError(f"{crop_identifier}: ảnh cắt hoặc OCR không tái tạo được")
        row["crop_png_sha256"] = result["png_sha256"]
    crops.sort(key=lambda r: r["id"])
    features.sort(key=lambda r: r["id"])
    out = Path(args.data_dir)
    write_jsonl(out / "scan_crops.jsonl", crops)
    write_jsonl(out / "scan_ocr_features.jsonl", features)
    write_jsonl(out / "scan_pages.jsonl", page_rows)
    manifest = "".join(f"{row['id']} {row['crop_png_sha256']}\n" for row in crops)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in crops:
        groups[f"{row['set']}_{row['lang']}"].append(row)
    dg.write_json(out / "scan_meta.json", {
        "plan": "ke_hoach_v2 4.4-4.5; eval_protocol_v2 muc 2 (nhan scan)",
        "seed": args.seed,
        "thresholds": {
            "match": "fuzz.ratio tren NFC+casefold+gop khoang trang, giu dau, chu so, dau cau",
            "match_min": MATCH_MIN, "match_margin": MATCH_MARGIN,
            "window_words": f"[n_alnum - d, n + d], d = max({WINDOW_SLACK_MIN}, "
                            f"ceil({WINDOW_SLACK_FRACTION} n))",
            "streams": ["block", "row"], "row_tolerance": ROW_TOLERANCE,
            "different_location": "khong chung tu nao cua trang so",
            "anchor_score": ANCHOR_SCORE, "anchor_margin": ANCHOR_MARGIN,
        },
        "sampling": {
            "quotas_proposed": {f"{s}_{lang}": q for (s, lang), q in QUOTAS.items()},
            "pair_quotas": quotas, "prose_share": PROSE_SHARE, "strata": list(STRATA),
            "head_lines": HEAD_LINES, "large_gap_factor": LARGE_GAP_FACTOR,
        },
        "rendering": {"rule": "document_ocr.render_document (200 dpi, tran 4000 px, 12 MP)",
                      "segmentation": "document_ocr.recognize_lines (--psm 6)",
                      "pad_fraction": PAD_FRACTION, "pad_min_px": PAD_MIN,
                      "min_crop_height": MIN_CROP_HEIGHT, "tall_factor": TALL_FACTOR,
                      "ocr_proxy": "Tesseract --psm 7 tren anh cat, khong tien xu ly"},
        "versions": dg.row_versions(), "environment": dg.environment(),
        "inputs": {
            "sources_scan_sha256": file_sha256(args.sources),
            "g1a_maps_sha256": {p["map_file"]: file_sha256(G1A_MAPS / p["map_file"])
                                for p in pairs},
        },
        "outputs": {
            "scan_crops_sha256": file_sha256(out / "scan_crops.jsonl"),
            "scan_pages_sha256": file_sha256(out / "scan_pages.jsonl"),
            "scan_ocr_features_sha256": file_sha256(out / "scan_ocr_features.jsonl"),
            "crops_manifest_sha256": hashlib.sha256(manifest.encode("utf-8")).hexdigest(),
            "crops_dir": "FIN_OCRFIX_DATA/v2/scan/crops",
            "survey_sha256": {p["pair"]: file_sha256(survey_path(args.out_root, p["pair"]))
                              for p in pairs},
        },
        "pairs": report,
        "totals": {name: {"examined": len(rows), **composition(rows),
                          "status": dict(Counter(r["status"] for r in rows))}
                   for name, rows in sorted(groups.items())},
    })
    for name, rows in sorted(groups.items()):
        print(f"[scan] {name}: {len(rows)} ảnh cắt, {composition(rows)}", flush=True)
    return 0


def same_text(left: str | None, right: str | None) -> bool:
    return " ".join(nfc(left or "").split()) == " ".join(nfc(right or "").split())


def read_verdicts(rows: Iterable[dict]) -> dict[str, dict]:
    verdicts: dict[str, dict] = {}
    for row in rows:
        if row["id"] in verdicts:
            raise ValueError(f"{row['id']}: một lượt đọc có hai kết luận")
        verdicts[row["id"]] = row
    return verdicts


def label_class(a: dict, b: dict) -> str:
    """agree, concordant, unreadable hoặc dispute theo kết luận của hai lượt đọc."""
    if a["verdict"] == b["verdict"] == "agree":
        return "agree"
    if (a["verdict"] == b["verdict"] == "disagree" and (a.get("corrected") or "").strip()
            and same_text(a.get("corrected"), b.get("corrected"))):
        return "concordant"
    if a["verdict"] == b["verdict"] == "unreadable":
        return "unreadable"
    return "dispute"


def agreement(a: dict[str, dict], b: dict[str, dict], ids: Sequence[str]) -> dict[str, Any]:
    """Đồng thuận và Cohen κ của hai lượt đọc trên quyết định nhị phân đồng ý / không đồng ý."""
    names = {(True, True): "both_agree", (True, False): "a_agree_b_not",
             (False, True): "a_not_b_agree", (False, False): "both_not"}
    table = Counter({name: 0 for name in names.values()})
    pairs: Counter[str] = Counter()
    for item in ids:
        left, right = a[item]["verdict"], b[item]["verdict"]
        table[names[(left == "agree", right == "agree")]] += 1
        pairs[f"{left}/{right}"] += 1
    n = len(ids)
    if not n:
        return {"n": 0, "table": dict(table), "agreement_rate": None, "expected_agreement": None,
                "cohen_kappa": None, "verdict_pairs": {}}
    observed = (table["both_agree"] + table["both_not"]) / n
    rate_a = (table["both_agree"] + table["a_agree_b_not"]) / n
    rate_b = (table["both_agree"] + table["a_not_b_agree"]) / n
    expected = rate_a * rate_b + (1 - rate_a) * (1 - rate_b)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return {"n": n, "table": dict(table), "agreement_rate": round(observed, 4),
            "expected_agreement": round(expected, 4),
            "cohen_kappa": None if kappa is None else round(kappa, 4),
            "reader_a_agree_rate": round(rate_a, 4), "reader_b_agree_rate": round(rate_b, 4),
            "verdict_pairs": dict(sorted(pairs.items()))}


def label_row(crop: dict, target: str) -> dict[str, Any]:
    row = {key: crop[key] for key in LABEL_FIELDS if key in crop}
    row.update({"has_number": has_digit(target), "ocr": crop["ocr_proxy"], "target": target})
    return {key: row[key] for key in LABEL_FIELDS}


def lock_labels(crops: Sequence[dict], reader_a: dict[str, dict], reader_b: dict[str, dict],
                arbitration: dict[str, Any]) -> tuple[list[dict], dict[str, Any]]:
    """Nhãn cuối của các ảnh cắt có đích đề xuất; trả về bản ghi giữ lại và nhật ký loại."""
    ids = sorted(row["id"] for row in crops if row["status"] == "proposed")
    missing = [item for item in ids if item not in reader_a or item not in reader_b]
    extra = (set(reader_a) | set(reader_b)) - set(ids)
    if missing or extra:
        raise ValueError(f"lượt đọc không khớp các đích đề xuất: thiếu {missing[:5]}, "
                         f"thừa {sorted(extra)[:5]}")
    classes = {item: label_class(reader_a[item], reader_b[item]) for item in ids}
    concordant = {row["id"]: row for row in arbitration["concordant_corrections"]}
    arbitrated = {row["id"]: row for row in arbitration["arbitrated"]}
    unreadable = {row if isinstance(row, str) else row["id"]
                  for row in arbitration.get("excluded_unreadable", [])}
    for kind, listed in (("concordant", set(concordant)), ("dispute", set(arbitrated)),
                         ("unreadable", unreadable)):
        derived = {item for item, value in classes.items() if value == kind}
        if derived != listed:
            raise ValueError(f"file phân xử không khớp hai lượt đọc ở nhóm {kind}: "
                             f"{sorted(derived ^ listed)[:5]}")
    removed: Counter[str] = Counter({reason: 0 for reason in REMOVAL_REASONS})
    removed_by_group: dict[str, Counter[str]] = defaultdict(Counter)
    removed_ids: dict[str, list[str]] = {"readers_unreadable": [], "arbitration_exclude": []}
    sources: Counter[str] = Counter()
    kept: list[dict] = []
    for crop in sorted(crops, key=lambda r: r["id"]):
        group = f"{crop['set']}_{crop['lang']}"
        reason = None if crop["status"] == "proposed" else crop["status"]
        target = crop["proposed_target"]
        if reason is None:
            kind = classes[crop["id"]]
            if kind == "agree":
                source = "both_agree"
            elif kind == "concordant":
                entry = concordant[crop["id"]]
                if (entry["decision"] != "accept_corrected"
                        or not same_text(entry["final_target"], reader_a[crop["id"]]["corrected"])):
                    raise ValueError(f"{crop['id']}: sửa trùng của hai lượt đọc ghi sai")
                target, source = entry["final_target"], "concordant_correction"
            elif kind == "unreadable":
                reason = "readers_unreadable"
            else:
                entry = arbitrated[crop["id"]]
                decision = entry["decision"]
                if decision not in ARBITER_DECISIONS:
                    raise ValueError(f"{crop['id']}: quyết định phân xử lạ {decision!r}")
                if decision == "exclude":
                    reason = "arbitration_exclude"
                elif decision == "accept_proposed" and not same_text(entry["final_target"],
                                                                     target):
                    raise ValueError(f"{crop['id']}: giữ đích đề xuất nhưng đích cuối khác")
                else:
                    target = entry["final_target"]
                source = f"arbitration_{decision}"
        if reason is not None:
            removed[reason] += 1
            removed_by_group[group][reason] += 1
            if reason in removed_ids:
                removed_ids[reason].append(crop["id"])
            continue
        target = nfc(target)
        if not target_ok(target) or target != target.strip():
            raise ValueError(f"{crop['id']}: đích cuối không hợp lệ")
        sources[source] += 1
        kept.append(label_row(crop, target))
    return kept, {
        "removed": dict(removed),
        "removed_by_group": {group: dict(sorted(counts.items()))
                             for group, counts in sorted(removed_by_group.items())},
        "removed_ids": removed_ids, "target_source": dict(sorted(sources.items())),
    }


def drop_reverse_matches(crops: Sequence[dict], kept: Sequence[dict], log: dict[str, Any],
                         excluded: Mapping[str, Any]) -> tuple[list[dict], dict[str, Any]]:
    """Bỏ nhãn khớp dữ liệu huấn luyện (lọc ngược, giao thức mục 2) và đếm vào nhật ký loại."""
    group_of = {row["id"]: f"{row['set']}_{row['lang']}" for row in crops}
    dropped = sorted(row["id"] for row in kept if row["id"] in excluded)
    log = {**log, "removed": {**log["removed"], "reverse_decontam": len(dropped)},
           "removed_ids": {**log["removed_ids"], "reverse_decontam": dropped}}
    by_group = {group: dict(counts) for group, counts in log["removed_by_group"].items()}
    for item in dropped:
        counts = by_group.setdefault(group_of[item], {})
        counts["reverse_decontam"] = counts.get("reverse_decontam", 0) + 1
    log["removed_by_group"] = {group: dict(sorted(counts.items()))
                               for group, counts in sorted(by_group.items())}
    return [row for row in kept if row["id"] not in excluded], log


def spotcheck_sample(rows: Sequence[dict], seed: int, name: str,
                     fraction: float = SPOTCHECK_FRACTION) -> list[dict]:
    """Mẫu kiểm tra có seed: ⌈fraction·n⌉ dòng nhỏ nhất theo khóa sha256(seed:spotcheck:tập:id)."""
    size = math.ceil(fraction * len(rows))
    chosen = sorted(rows, key=lambda r: sha_key(seed, "spotcheck", name, r["id"]))[:size]
    return sorted(chosen, key=lambda r: r["id"])


def write_spotcheck(path: Path, rows: Iterable[dict]) -> int:
    import csv

    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=SPOTCHECK_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({"id": row["id"], "crop_path": row["crop_path"], "ocr": nfc(row["ocr"]),
                             "target": nfc(row["target"]), "checker_ok": "", "checker_note": ""})
            count += 1
    temporary.replace(path)
    return count


def reader_a_files(labels_dir: Path) -> list[Path]:
    paths = Path(labels_dir).glob("scan_reader_a_*.json")
    return sorted(paths, key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def command_labels(args: argparse.Namespace) -> int:
    import datagen_v2 as dg

    out = Path(args.data_dir)
    labels = Path(args.labels_dir)
    crops_path = out / "scan_crops.jsonl"
    scan_meta = json.loads((out / "scan_meta.json").read_text(encoding="utf-8"))
    if scan_meta["outputs"]["scan_crops_sha256"] != file_sha256(crops_path):
        raise RuntimeError("scan_crops.jsonl khác bản đã khóa trong scan_meta.json")
    crops = dg.read_jsonl(crops_path)
    a_paths = reader_a_files(labels)
    if not a_paths:
        raise RuntimeError(f"không có scan_reader_a_*.json trong {labels}")
    reader_a = read_verdicts(row for path in a_paths
                             for row in json.loads(path.read_text(encoding="utf-8")))
    b_path, arb_path = labels / "scan_reader_b.json", labels / "scan_arbitration.json"
    b_payload = json.loads(b_path.read_text(encoding="utf-8"))
    if b_payload.get("missing"):
        raise RuntimeError(f"lượt đọc thứ hai thiếu {len(b_payload['missing'])} mục")
    reader_b = read_verdicts(b_payload["verdicts"])
    arbitration = json.loads(arb_path.read_text(encoding="utf-8"))
    kept, log = lock_labels(crops, reader_a, reader_b, arbitration)
    import reverse_decontam

    report_path = Path(args.reverse_report)
    excluded = reverse_decontam.excluded_ids(reverse_decontam.load_report(report_path),
                                             SPOTCHECK_FILES)
    kept, log = drop_reverse_matches(crops, kept, log, excluded)

    by_id = {row["id"]: row for row in crops}
    proposed = sorted(row["id"] for row in crops if row["status"] == "proposed")
    stats = agreement(reader_a, reader_b, proposed)
    recorded = arbitration.get("pre_arbitration", {})
    if recorded and (recorded.get("table") != stats["table"]
                     or abs(recorded["cohen_kappa"] - stats["cohen_kappa"]) > 1e-3):
        raise RuntimeError("đồng thuận trước phân xử khác với số ghi trong file phân xử")
    by_group: dict[str, list[str]] = defaultdict(list)
    for item in proposed:
        by_group[f"{by_id[item]['set']}_{by_id[item]['lang']}"].append(item)

    groups: dict[tuple[str, str], list[dict]] = {key: [] for key in LABEL_FILES}
    for row in kept:
        crop = by_id[row["id"]]
        groups[(crop["set"], crop["lang"])].append(row)
    outputs: dict[str, str] = {}
    for key, name in LABEL_FILES.items():
        write_jsonl(out / name, groups[key])
        outputs[name] = file_sha256(out / name)
    spotcheck: dict[str, Any] = {"fraction": SPOTCHECK_FRACTION, "seed": args.seed,
                                 "key": "sha256(<seed>:spotcheck:<set>:<id>)", "sets": {}}
    for set_name, name in SPOTCHECK_FILES.items():
        population = [row for (s, _), rows in groups.items() if s == set_name for row in rows]
        sample = spotcheck_sample(population, args.seed, set_name)
        path = out / "spotcheck" / name
        write_spotcheck(path, sample)
        outputs[f"spotcheck/{name}"] = file_sha256(path)
        spotcheck["sets"][set_name] = {"population": len(population), "checked": len(sample),
                                       "file": f"data/v2/spotcheck/{name}"}

    initial = Counter(f"{row['set']}_{row['lang']}" for row in crops)
    kept_counts = {f"{s}_{lang}": len(rows) for (s, lang), rows in groups.items()}
    dg.write_json(out / "scan_labels_meta.json", {
        "plan": "ke_hoach_v2 4.5; eval_protocol_v2 muc 2 (nhan scan)",
        "seed": args.seed,
        "readers": {
            "reader_a": {"model": args.reader_a_model, "files": [p.name for p in a_paths]},
            "reader_b": {"model": args.reader_b_model, "tool": b_payload.get("reader"),
                         "reasoning_effort": b_payload.get("model_reasoning_effort"),
                         "files": [b_path.name]},
            "arbiter": {"model": args.arbiter_model, "files": [arb_path.name]},
            "input": ("anh cat va dich de xuat; khong thay ket luan cua luot kia "
                      "hay dau ra he thong"),
        },
        "rules": {
            "both_agree": "giu dich de xuat",
            "concordant_correction": "ca hai khong dong y voi cung chuoi sua: lay chuoi sua",
            "readers_unreadable": "ca hai khong doc duoc: loai",
            "dispute": "phan xu: giu dich de xuat, lay chuoi sua hoac loai",
            "binary_decision": "agree / khong agree (disagree, unsure, unreadable)",
        },
        "initial_crops": len(crops),
        "initial_by_group": dict(sorted(initial.items())),
        "proposed": len(proposed),
        "kept": {**dict(sorted(kept_counts.items())), "total": len(kept)},
        **log,
        "pre_arbitration": {**stats, "by_group": {
            group: agreement(reader_a, reader_b, items) for group, items in sorted(by_group.items())
        }},
        "spotcheck": spotcheck,
        "inputs": {
            "scan_crops_sha256": file_sha256(crops_path),
            "reader_a_sha256": {p.name: file_sha256(p) for p in a_paths},
            "reader_b_sha256": file_sha256(b_path),
            "arbitration_sha256": file_sha256(arb_path),
            "reverse_report_sha256": file_sha256(report_path),
        },
        "outputs": outputs,
    })
    print(f"[scan] ảnh cắt {len(crops)}, giữ {len(kept)} {kept_counts}, loại {log['removed']}, "
          f"kappa {stats['cohen_kappa']}", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("survey", "freeze"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--sources", type=Path, default=SOURCES)
        cmd.add_argument("--data_root", type=Path, default=DATA_ROOT)
        cmd.add_argument("--out_root", type=Path, default=OUT_ROOT)
        cmd.add_argument("--workers", type=int, default=12)
        if name == "survey":
            cmd.add_argument("--pairs", nargs="*", default=[])
            cmd.add_argument("--max_pages", type=int, default=0)
        else:
            cmd.add_argument("--data_dir", type=Path, default=DATA_V2)
            cmd.add_argument("--seed", type=int, default=SEED)
    cmd = sub.add_parser("labels")
    cmd.add_argument("--data_dir", type=Path, default=DATA_V2)
    cmd.add_argument("--labels_dir", type=Path, default=LABELS_DIR)
    cmd.add_argument("--seed", type=int, default=SEED)
    cmd.add_argument("--reverse_report", type=Path, required=True,
                     help="báo cáo của src/reverse_decontam.py; mục khớp bị bỏ")
    for role, model in READER_MODELS.items():
        cmd.add_argument(f"--{role}_model", default=model)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "survey":
        return command_survey(args)
    if args.command == "labels":
        return command_labels(args)
    return command_freeze(args)


if __name__ == "__main__":
    raise SystemExit(main())
