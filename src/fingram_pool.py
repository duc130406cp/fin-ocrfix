#!/usr/bin/env python3
"""v2 · Pool câu nguồn FinGram: tách câu bằng SaT từ văn bản báo cáo, lọc, lấy mẫu có seed, khóa hash.

Theo kế hoạch v2 mục 5.6 và 4.4: pool test khoảng 500 câu mỗi ngôn ngữ từ văn bản của doanh nghiệp
test-B (data/v2/sources_testB.csv: 8 tài liệu VI, 5 tài liệu EN), pool dev khoảng 150 câu mỗi ngôn
ngữ từ văn bản của doanh nghiệp val (data/v2/sources_val.csv: 4 tài liệu mỗi ngôn ngữ). Pool được
cố định trước khi khóa train và thuộc tập đích của bước lọc rò rỉ.

Đơn vị là câu dựng lại từ văn bản của toàn bộ báo cáo (mọi trang, không chỉ khoảng BCTC), không
phải dòng của tập đánh giá theo dòng:
- Trang: bỏ trang xoay, trang có lớp OCR ẩn (font lớp OCR hoặc trên 50% span ẩn), trang vượt
  MAX_DRAWINGS đối tượng vector, trang có tỷ lệ chữ ngoài bảng chữ trên MAX_FOREIGN_RATIO và, với tài
  liệu VI, trang có mật độ dấu dưới MIN_VI_DENSITY (các ngưỡng của datagen_v2; trang của bản dịch
  khác ngôn ngữ trong cùng file bị loại ở đây hoặc ở bước ngôn ngữ của câu).
- Dòng: chỉ văn bản hiển thị, nằm ngang; bỏ dòng ở lề trên/dưới 6% trang, dòng giao với bảng
  (find_tables lines_strict, từ hai cột), dòng có khoảng trống lớn giữa hai span (như large_gap của
  v1) và dòng lặp từ ba lần trở lên trong tài liệu (đầu trang, chân trang).
- Đoạn: các dòng còn lại liền nhau theo thứ tự của PyMuPDF, cùng cột (chồng lấn theo chiều ngang),
  ngắt ở dòng bị bỏ, ở dấu đầu dòng mới hoặc khi khoảng cách dọc vượt 1,5 lần chiều cao dòng. Nối dòng bằng khoảng trắng; với EN, từ bị gạch nối ở cuối dòng
  được nối liền khi dạng liền xuất hiện trong tài liệu nhiều hơn dạng có gạch (kiểm tra từ điển
  bằng chính từ vựng của tài liệu), nếu không thì giữ gạch nối.
- Câu: SaT (wtpsplit, mô hình segment-any-text/sat-3l-sm, ONNX trên CPU, ngưỡng mặc định), rồi lọc:
  5–60 từ, ít nhất 3 từ có chữ cái, tỷ lệ từ chứa chữ số không quá 0,5, không có ký tự điều khiển,
  định dạng ẩn, vùng riêng hay U+FFFD, không có chuỗi dẫn mục lục (từ bốn dấu chấm liền), không có
  chữ ngoài bảng chữ quá ngưỡng, ngôn ngữ theo datagen_v2.line_language trùng ngôn ngữ tài liệu.
- Trùng: câu trùng sau chuẩn hóa (NFC, casefold, gộp khoảng trắng) chỉ giữ bản đầu tiên theo thứ
  tự tài liệu, trang; câu của pool dev trùng một ứng viên của pool test bị bỏ khỏi dev.

Lấy mẫu: cỡ pool chia đều cho các tài liệu cùng ngôn ngữ (phần dư lớn nhất); trong mỗi tài liệu lấy
các câu có khóa sha256("<seed>:<tập>:<ngôn ngữ>:<id câu>") nhỏ nhất; tài liệu thiếu câu thì phần
thiếu chuyển cho các tài liệu còn câu theo cùng quy tắc. Seed của test và dev khác nhau. Mỗi câu
được gắn thẻ mô tả (heading, list, legal, numeric) để chọn câu "lạ nhưng đúng" về sau; thẻ không
dùng khi lấy mẫu.

Lệnh con:
- extract: dựng đoạn, ghi FIN_OCRFIX_DATA/v2/fingram/paragraphs_{test,dev}.jsonl.
- split: tách câu, lọc, lấy mẫu, ghi data/v2/fingram_pool_{test,dev}_{vi,en}.jsonl và
  data/v2/fingram_pool_meta.json.
Cả hai lệnh chạy trên máy chủ trong môi trường ảo có wtpsplit 2.2.3, onnxruntime và PyMuPDF 1.28.0
(cùng bản với container datagen).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
OUT_ROOT = DATA_ROOT / "v2" / "fingram"
SPLITS = {"test": DATA_V2 / "sources_testB.csv", "dev": DATA_V2 / "sources_val.csv"}
SEEDS = {"test": 20261214, "dev": 20261215}
POOL_SIZES = {"test": 500, "dev": 150}
LANGS = ("vi", "en")

SAT_MODEL = "segment-any-text/sat-3l-sm"
SAT_REVISION = "137da054051ad9f1eac42025f758db4ac9f22535"
MIN_WORDS = 5
MAX_WORDS = 60
MIN_ALPHA_WORDS = 3
MAX_DIGIT_WORD_SHARE = 0.5
MARGIN_FRACTION = 0.06
PARAGRAPH_GAP = 1.5
REPEATED_LINE_COUNT = 3

LEADER = re.compile(r"\.{4,}|…{2,}")
LIST_MARKER = re.compile(r"^([-–—•+*▪●■]|\(?([0-9]{1,2}|[ivx]{1,4}|[a-zđ])[.)])\s", re.I)
LEGAL = re.compile(
    r"\b(thông tư|nghị định|luật|quyết định|nghị quyết|công văn|circular|decree|law|decision|"
    r"resolution)\b[^.]{0,40}?\b(số|no\.?)?\s*\d+", re.I)
TERMINAL = tuple(".!?:;…")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def norm_key(text: str) -> str:
    return " ".join(nfc(text).casefold().split())


def sha_text(text: str) -> str:
    return hashlib.sha256(nfc(text).encode("utf-8")).hexdigest()


def read_sources(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return sorted(csv.DictReader(stream), key=lambda row: row["doc_id"])


def word_key(token: str) -> str:
    return re.sub(r"^[^\w]+|[^\w]+$", "", token).casefold()


def join_lines(lines: Sequence[str], lang: str, vocabulary: Counter) -> str:
    """Nối các dòng của một đoạn; EN nối từ bị gạch nối cuối dòng theo từ vựng của tài liệu."""
    text = ""
    for line in lines:
        line = line.strip()
        if not text:
            text = line
            continue
        match = re.search(r"(\w+)-$", text)
        head = re.match(r"([a-z]\w*)", line)
        if lang == "en" and match and head:
            joined = (match.group(1) + head.group(1)).casefold()
            hyphenated = f"{match.group(1)}-{head.group(1)}".casefold()
            if vocabulary[joined] > vocabulary[hyphenated]:
                text = text[:-1] + line
            else:
                text = text + line
            continue
        text = f"{text} {line}"
    return " ".join(text.split())


def sentence_tags(text: str, listed: bool = False) -> list[str]:
    """Thẻ mô tả: heading (heading_like), list (mục có dấu đầu dòng hoặc số/chữ thứ tự), legal
    (dẫn văn bản pháp luật có số hiệu), numeric (ít nhất 25% số từ chứa chữ số)."""
    tags = []
    words = text.split()
    if heading_like(text):
        tags.append("heading")
    if listed or LIST_MARKER.match(text):
        tags.append("list")
    if LEGAL.search(text):
        tags.append("legal")
    if words and sum(any(char.isdigit() for char in w) for w in words) / len(words) >= 0.25:
        tags.append("numeric")
    return tags


def heading_like(text: str) -> bool:
    """Không có dấu câu cuối và phần lớn chữ in hoa (từ 60%) hoặc không quá 12 từ."""
    letters = [char for char in text if char.isalpha()]
    upper = sum(char.isupper() for char in letters) / len(letters) if letters else 0.0
    return not text.rstrip().endswith(TERMINAL) and (upper >= 0.6 or len(text.split()) <= 12)


def sentence_filter(text: str, lang: str, listed: bool = False) -> str | None:
    """Lý do loại một câu, hoặc None nếu câu đạt. listed: câu đầu của một mục có dấu đầu dòng."""
    import datagen_v2 as dg

    words = text.split()
    if not MIN_WORDS <= len(words) <= MAX_WORDS:
        return "length"
    if sum(any(char.isalpha() for char in w) for w in words) < MIN_ALPHA_WORDS:
        return "few_words"
    if sum(any(char.isdigit() for char in w) for w in words) / len(words) > MAX_DIGIT_WORD_SHARE:
        return "numeric"
    if "\ufffd" in text or any(unicodedata.category(char) in {"Cc", "Cf", "Co", "Cs", "Cn"}
                               for char in text):
        return "bad_chars"
    if LEADER.search(text):
        return "toc_leader"
    if dg.foreign_line(text):
        return "foreign_letters"
    if dg.line_language(text) != lang:
        return "language"
    if text[0].isalpha() and text[0].islower():
        return "fragment"
    if not text.endswith(TERMINAL) and not (heading_like(text) or listed):
        return "no_terminal"
    return None


def page_gate(page, blocks: list[dict], lang: str) -> str | None:
    import datagen_v2 as dg

    if page.rotation:
        return "rotated"
    profile = dg.span_profile(blocks)
    if profile["hidden_font"] or profile["hidden_fraction"] > dg.HIDDEN_SPAN_FRACTION:
        return "hidden_ocr"
    if not profile["visible_text"].strip():
        return "no_text"
    letters = dg.letter_profile(profile["visible_text"])
    if letters["letters"] >= dg.MIN_GATE_LETTERS:
        if letters["foreign_ratio"] > dg.MAX_FOREIGN_RATIO:
            return "foreign_letters"
        if lang == "vi" and letters["vi_density"] < dg.MIN_VI_DENSITY:
            return "low_vi_density"
    if len(page.get_cdrawings()) > dg.MAX_DRAWINGS:
        return "vector_heavy"
    return None


BULLET_CHARS = frozenset("•▪●■◦‣∙·-–—+*")


def visible_line(line: dict) -> tuple[str, list[dict], bool]:
    """Văn bản hiển thị của dòng, các span hiển thị và cờ dấu đầu dòng."""
    import datagen_v2 as dg

    spans = [span for span in line["spans"] if span.get("alpha", 255) != 0
             and not any(name in span["font"].casefold() for name in dg.HIDDEN_FONTS)]
    text = " ".join("".join(span["text"] for span in spans).split())
    bullet = False
    while text and (unicodedata.category(text[0]) == "Co"
                    or (text[0] in BULLET_CHARS and text[1:2] == " ")):
        bullet = True
        text = text[1:].lstrip()
    return text, spans, bullet


def continues(previous: dict, line: dict) -> bool:
    """Dòng nối tiếp dòng trước trong cùng đoạn: cùng cột (chồng lấn theo chiều ngang), khoảng cách
    dọc không quá PARAGRAPH_GAP lần chiều cao dòng trước và không có dấu đầu dòng mới."""
    px0, py0, px1, py1 = previous["bbox"]
    x0, y0, x1, y1 = line["bbox"]
    height = py1 - py0
    gap = y0 - py1
    overlap = min(px1, x1) - max(px0, x0)
    return (not line["bullet"] and overlap > 0 and -0.5 * height <= gap
            <= PARAGRAPH_GAP * height)


def document_paragraphs(source: dict[str, str], data_root: Path) -> tuple[list[dict], dict]:
    """Các đoạn văn bản của một tài liệu theo các cổng trang và dòng ở docstring module."""
    import build_dataset as bd
    import datagen_v2 as dg
    import pymupdf

    lang = source["lang"]
    stats: Counter[str] = Counter()
    pages: list[tuple[int, str, list[dict]]] = []
    previous_section: str | None = None
    with pymupdf.open(data_root / source["filename"]) as doc:
        for page_no in range(1, len(doc) + 1):
            page = doc[page_no - 1]
            stats["pages"] += 1
            blocks = page.get_text("dict")["blocks"]
            reason = page_gate(page, blocks, lang)
            section, _ = dg.page_section(page.get_text(), previous_section)
            previous_section = section
            if reason:
                stats[f"page_{reason}"] += 1
                continue
            tables = [table.bbox for table in page.find_tables(strategy="lines_strict").tables
                      if table.col_count >= 2]
            height = page.rect.height
            lines = []
            for block in blocks:
                if block["type"] != 0:
                    continue
                for line in block["lines"]:
                    text, spans, bullet = visible_line(line)
                    if not text:
                        continue
                    bbox = tuple(line["bbox"])
                    drop = None
                    if tuple(line["dir"]) != (1.0, 0.0):
                        drop = "non_horizontal"
                    elif (bbox[1] < height * MARGIN_FRACTION
                          or bbox[3] > height * (1 - MARGIN_FRACTION)):
                        drop = "page_margin"
                    elif any(bd.intersects(bbox, table) for table in tables):
                        drop = "table"
                    elif any(right["bbox"][0] - left["bbox"][2] > max(16, left["size"] * 1.8)
                             for left, right in zip(spans, spans[1:])):
                        drop = "large_gap"
                    lines.append({"text": nfc(text), "bbox": bbox, "drop": drop,
                                  "bullet": bullet})
            pages.append((page_no, section, lines))
    counts = Counter(line["text"] for _, _, lines in pages for line in lines if not line["drop"])
    vocabulary: Counter[str] = Counter()
    for text, n in counts.items():
        for token in text.split():
            vocabulary[word_key(token)] += n
    paragraphs = []
    for page_no, section, lines in pages:
        parts: list[list[dict]] = []
        current: list[dict] = []
        for line in lines:
            stats["lines"] += 1
            drop = line["drop"] or ("repeated" if counts[line["text"]] >= REPEATED_LINE_COUNT
                                    else None)
            if drop:
                stats[f"line_{drop}"] += 1
                if current:
                    parts.append(current)
                current = []
                continue
            if current and not continues(current[-1], line):
                parts.append(current)
                current = []
            current.append(line)
        if current:
            parts.append(current)
        for part_no, part in enumerate(parts):
            text = join_lines([line["text"] for line in part], lang, vocabulary)
            paragraphs.append({
                "paragraph_id": f"{source['doc_id']}_p{page_no:03d}_{part_no:03d}",
                "doc_id": source["doc_id"], "company": source.get("ticker", ""), "lang": lang,
                "page": page_no, "section": section, "bullet": part[0]["bullet"],
                "n_lines": len(part), "text": nfc(text),
            })
    stats["paragraphs"] = len(paragraphs)
    return paragraphs, dict(stats)


def paragraphs_path(out_root: Path, split: str) -> Path:
    return Path(out_root) / f"paragraphs_{split}.jsonl"


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    assert_v2_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    count = 0
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    temporary.replace(path)
    return count


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    assert_v2_path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_task(task: tuple[dict[str, str], str]) -> tuple[str, list[dict], dict]:
    source, data_root = task
    pdf = Path(data_root) / source["filename"]
    if file_sha256(pdf) != source["sha256"]:
        raise RuntimeError(f"{source['doc_id']}: sha256 của PDF không khớp")
    paragraphs, stats = document_paragraphs(source, Path(data_root))
    return source["doc_id"], paragraphs, stats


def command_extract(args: argparse.Namespace) -> int:
    from concurrent.futures import ProcessPoolExecutor

    import pymupdf

    stats = {}
    for split, sources_path in SPLITS.items():
        tasks = [(source, str(args.data_root)) for source in read_sources(sources_path)]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for doc_id, paragraphs, doc_stats in executor.map(extract_task, tasks):
                rows.extend(paragraphs)
                stats[doc_id] = doc_stats
                print(f"[fingram] {split} {doc_id}: {len(paragraphs)} đoạn", flush=True)
        write_jsonl(paragraphs_path(args.out_root, split), rows)
    write_json(Path(args.out_root) / "paragraphs_meta.json", {
        "pymupdf": pymupdf.VersionBind, "python": platform.python_version(), "stats": stats})
    return 0


def sentence_id(split: str, lang: str, paragraph_id: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{paragraph_id}:{index}:{nfc(text)}".encode()).hexdigest()[:16]
    return f"fg_{split}_{lang}_{digest}"


def candidate_sentences(paragraphs: Sequence[dict], pieces: Sequence[Sequence[str]],
                        split: str) -> tuple[list[dict], Counter]:
    """Câu ứng viên từ kết quả tách câu của từng đoạn; đếm lý do loại."""
    reasons: Counter[str] = Counter()
    seen: set[str] = set()
    rows = []
    for paragraph, sentences in zip(paragraphs, pieces):
        for index, raw in enumerate(sentences):
            text = nfc(" ".join(raw.split()))
            if not text:
                continue
            listed = bool(paragraph.get("bullet")) and index == 0
            reason = sentence_filter(text, paragraph["lang"], listed)
            if reason is None and norm_key(text) in seen:
                reason = "duplicate"
            if reason:
                reasons[reason] += 1
                continue
            seen.add(norm_key(text))
            rows.append({
                "id": sentence_id(split, paragraph["lang"], paragraph["paragraph_id"], index, text),
                "split": split, "lang": paragraph["lang"], "doc_id": paragraph["doc_id"],
                "company": paragraph["company"], "page": paragraph["page"],
                "section": paragraph["section"], "paragraph_id": paragraph["paragraph_id"],
                "sentence_index": index, "text": text, "sha256": sha_text(text),
                "n_words": len(text.split()), "tags": sentence_tags(text, listed),
            })
    return rows, reasons


def allocate(total: int, capacity: dict[str, int]) -> dict[str, int]:
    """Chia đều total cho các tài liệu (phần dư lớn nhất theo thứ tự doc_id), không vượt sức chứa;
    phần thiếu của tài liệu ít câu chuyển cho các tài liệu còn câu theo cùng quy tắc."""
    quota = {doc: 0 for doc in capacity}
    remaining = total
    open_docs = sorted(doc for doc, cap in capacity.items() if cap > 0)
    while remaining > 0 and open_docs:
        share, extra = divmod(remaining, len(open_docs))
        for i, doc in enumerate(open_docs):
            quota[doc] += share + (1 if i < extra else 0)
        remaining = 0
        for doc in open_docs:
            if quota[doc] > capacity[doc]:
                remaining += quota[doc] - capacity[doc]
                quota[doc] = capacity[doc]
        open_docs = [doc for doc in open_docs if quota[doc] < capacity[doc]]
    return quota


def sample_pool(candidates: Sequence[dict], total: int, seed: int, split: str,
                lang: str) -> tuple[list[dict], dict[str, int]]:
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for row in candidates:
        by_doc[row["doc_id"]].append(row)
    quota = allocate(total, {doc: len(rows) for doc, rows in by_doc.items()})
    chosen = []
    for doc, rows in sorted(by_doc.items()):
        ordered = sorted(rows, key=lambda r: hashlib.sha256(
            f"{seed}:{split}:{lang}:{r['id']}".encode()).hexdigest())
        chosen.extend(ordered[:quota[doc]])
    chosen.sort(key=lambda r: (r["doc_id"], r["page"], r["paragraph_id"], r["sentence_index"]))
    return chosen, quota


def load_sat():
    from huggingface_hub import snapshot_download
    from wtpsplit import SaT

    local = snapshot_download(SAT_MODEL, revision=SAT_REVISION)
    return SaT(local, ort_providers=["CPUExecutionProvider"])


def split_by_length(sat: Any, texts: Sequence[str], batch_size: int) -> list[list[str]]:
    """Tách câu theo thứ tự độ dài rồi trả về theo thứ tự gốc. SaT đệm mọi văn bản của một lô ngoài
    tới văn bản dài nhất của lô, nên xếp theo độ dài chỉ đổi thời gian chạy, không đổi kết quả."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    pieces: list[list[str]] = [[] for _ in texts]
    for index, result in zip(order, sat.split([texts[i] for i in order], batch_size=batch_size),
                             strict=True):
        pieces[index] = list(result)
    return pieces


def split_versions() -> dict[str, Any]:
    from importlib.metadata import version

    import pymupdf

    return {name: version(name) for name in ("wtpsplit", "onnxruntime", "transformers",
                                             "huggingface-hub")} | {
        "pymupdf": pymupdf.VersionBind, "python": platform.python_version(),
        "sat_model": SAT_MODEL, "sat_revision": SAT_REVISION}


def summary(rows: Sequence[dict]) -> dict[str, Any]:
    return {
        "sentences": len(rows),
        "by_doc": dict(sorted(Counter(r["doc_id"] for r in rows).items())),
        "by_section": dict(sorted(Counter(r["section"] for r in rows).items())),
        "tags": dict(sorted(Counter(t for r in rows for t in r["tags"]).items())),
        "untagged": sum(not r["tags"] for r in rows),
        "mean_words": round(sum(r["n_words"] for r in rows) / len(rows), 2) if rows else None,
    }


def command_split(args: argparse.Namespace) -> int:
    sat = load_sat()
    candidates: dict[tuple[str, str], list[dict]] = {}
    reasons: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        paragraphs = read_jsonl(paragraphs_path(args.out_root, split))
        pieces = split_by_length(sat, [p["text"] for p in paragraphs], args.batch_size)
        rows, counts = candidate_sentences(paragraphs, pieces, split)
        reasons[split] = dict(sorted(counts.items()))
        for lang in LANGS:
            candidates[(split, lang)] = [r for r in rows if r["lang"] == lang]
        print(f"[fingram] {split}: {len(paragraphs)} đoạn, {len(rows)} câu ứng viên", flush=True)
    for lang in LANGS:
        test_keys = {norm_key(r["text"]) for r in candidates[("test", lang)]}
        before = len(candidates[("dev", lang)])
        candidates[("dev", lang)] = [r for r in candidates[("dev", lang)]
                                     if norm_key(r["text"]) not in test_keys]
        reasons["dev"][f"in_test_{lang}"] = before - len(candidates[("dev", lang)])
    meta: dict[str, Any] = {
        "plan": "ke_hoach_v2 5.6 va 4.4", "versions": split_versions(),
        "filters": {"min_words": MIN_WORDS, "max_words": MAX_WORDS,
                    "min_alpha_words": MIN_ALPHA_WORDS,
                    "max_digit_word_share": MAX_DIGIT_WORD_SHARE,
                    "margin_fraction": MARGIN_FRACTION, "paragraph_gap": PARAGRAPH_GAP,
                    "repeated_line_count": REPEATED_LINE_COUNT},
        "seeds": SEEDS, "pool_sizes": POOL_SIZES, "rejected": reasons,
        "inputs": {split: {"sources_sha256": file_sha256(path),
                           "paragraphs_sha256": file_sha256(paragraphs_path(args.out_root, split))}
                   for split, path in SPLITS.items()},
        "pools": {},
    }
    for (split, lang), rows in sorted(candidates.items()):
        chosen, quota = sample_pool(rows, POOL_SIZES[split], SEEDS[split], split, lang)
        path = Path(args.data_dir) / f"fingram_pool_{split}_{lang}.jsonl"
        write_jsonl(path, chosen)
        meta["pools"][f"{split}_{lang}"] = {
            "file": path.name, "sha256": file_sha256(path),
            "candidates_by_doc": dict(sorted(Counter(r["doc_id"] for r in rows).items())),
            "quota": quota, "candidate_summary": summary(rows), **summary(chosen),
        }
        print(f"[fingram] {split}_{lang}: {len(chosen)} câu từ {len(rows)} ứng viên", flush=True)
    write_json(Path(args.data_dir) / "fingram_pool_meta.json", meta)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("--data_root", type=Path, default=DATA_ROOT)
    extract.add_argument("--out_root", type=Path, default=OUT_ROOT)
    extract.add_argument("--workers", type=int, default=12)
    split = sub.add_parser("split")
    split.add_argument("--out_root", type=Path, default=OUT_ROOT)
    split.add_argument("--data_dir", type=Path, default=DATA_V2)
    split.add_argument("--batch_size", type=int, default=32)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "extract":
        return command_extract(args)
    return command_split(args)


if __name__ == "__main__":
    raise SystemExit(main())
