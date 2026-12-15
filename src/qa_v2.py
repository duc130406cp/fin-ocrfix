#!/usr/bin/env python3
"""v2 · Kiểm tra độc lập dữ liệu G1 trước khi khóa (kế hoạch v2 mục 4.1–4.7).

Mã ở đây không gọi lại decontam.py hay train_base.py: chuẩn hóa, luật so dòng và luật nội dung
chứa được viết lại từ chữ của kế hoạch mục 4.4 để kiểm tra chéo kết quả đã lọc.

Lệnh con:
- verify: tách biệt theo mã và bảng sở hữu, rò rỉ (độ giống lớn nhất trên mẫu đích có seed, luật
  nội dung chứa trên mọi đích), công thức val/test-B so với v1, lược đồ, NFC và LF, so khớp lần
  chạy lại generate; ghi data/v2/qa_verify.json.
- determinism-ids: chọn 200 dòng gốc (seed cố định) để chạy lại `datagen_v2 generate --ids`.
- qa-sample: chọn 100 dòng train/val cho QA đọc ảnh, ghi FIN_OCRFIX_DATA/v2/qa/trainval_sample.jsonl.
- qa-render: (trong container) vẽ ảnh sạch 200 dpi của từng dòng và ghép thành tờ để đọc.
- qa-record: gộp kiểm tra tự động lớp văn bản với kết quả đọc ảnh, ghi data/v2/qa_trainval.json
  và data/v2/spotcheck/qa_trainval.csv (10% có seed cho nhóm kiểm tra).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA_V2 = DATA / "v2"
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
QA_DIR = DATA_ROOT / "v2" / "qa"
BASE_DIR = DATA_ROOT / "v2" / "base_decontam"
PAIRS_DIR = DATA_ROOT / "v2" / "pairs"

SEED = 20261214
LANGS = ("vi", "en")
TEST_V1 = ("DHG", "FPT", "GMD", "HPG", "IMP", "PNJ", "REE", "SAB", "SSI", "VCB")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(unicodedata.normalize("NFC", text))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank_key(seed: int | str, *parts: str) -> str:
    """Khóa xếp hạng có seed: sha256("seed:part1:part2...")."""
    return hashlib.sha256(":".join((str(seed), *parts)).encode("utf-8")).hexdigest()


def seeded_sample(items: Iterable[str], k: int, seed: int | str, tag: str) -> list[str]:
    """k phần tử có khóa sha256 nhỏ nhất; không phụ thuộc thứ tự đầu vào."""
    return sorted(set(items), key=lambda item: rank_key(seed, tag, item))[:k]


# Chuẩn hóa và luật so sánh độc lập với decontam.py.

def normalize(text: str, keep_digits: bool = False) -> str:
    """NFC, casefold, ký tự dấu câu (loại P) thành khoảng trắng, chữ số thành 0, gộp khoảng trắng."""
    text = unicodedata.normalize("NFC", text).casefold()
    out = []
    for char in text:
        if unicodedata.category(char).startswith("P"):
            out.append(" ")
        elif char.isdigit() and not keep_digits:
            out.append("0")
        else:
            out.append(char)
    return " ".join("".join(out).split())


def word_ngrams(words: list[str], n: int) -> list[str]:
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


def contains_run(text: str, target: str) -> bool:
    """Văn bản chuẩn hóa chứa nguyên đích thành một đoạn liền, ranh giới theo từ."""
    return bool(target) and f" {target} " in f" {text} "


def window_hits(words: list[str], target_grams: set[str], n: int, window: int) -> int:
    """Số n-gram khác nhau của đích nằm trọn trong cửa sổ `window` từ tốt nhất của `words`."""
    positions = [(i, gram) for i, gram in enumerate(word_ngrams(words, n)) if gram in target_grams]
    best = 0
    for start_index, (start, _) in enumerate(positions):
        seen = set()
        for position, gram in positions[start_index:]:
            if position + n > start + window:
                break
            seen.add(gram)
        best = max(best, len(seen))
    return best


# Lần chạy lại generate để kiểm tra tính tất định.

def kept_base_lines(base_dir: Path = BASE_DIR) -> Iterator[dict]:
    """Dòng gốc được sinh cặp (gate null) của train và val-train, theo thứ tự file."""
    for path in sorted(base_dir.glob("*.lines.jsonl")):
        for row in iter_jsonl(path):
            if row["gate"] is None:
                yield row


def determinism_ids(base_ids: Iterable[str], k: int = 200, seed: int = SEED) -> list[str]:
    return sorted(seeded_sample(base_ids, k, seed, "determinism"))


def raw_lines_by_id(path: Path) -> dict[str, str]:
    """Dòng JSONL thô (đúng byte) theo id."""
    out = {}
    with open(path, "rb") as handle:
        for raw in handle:
            if raw.strip():
                out[json.loads(raw)["id"]] = raw.rstrip(b"\n").decode("utf-8")
    return out


def compare_rerun(rerun_dir: Path, pairs_dir: Path, ids: Iterable[str]) -> dict[str, Any]:
    """So từng dòng của lần chạy lại với file cặp đã khóa, đúng từng byte."""
    wanted = set(ids)
    reference: dict[str, str] = {}
    rerun: dict[str, str] = {}
    analysis_ref: dict[str, str] = {}
    analysis_new: dict[str, str] = {}
    for path in sorted(rerun_dir.glob("*.jsonl")):
        if path.name.endswith(".analysis.jsonl"):
            continue
        rows = raw_lines_by_id(path)
        if not rows:
            continue
        rerun.update(rows)
        ref = raw_lines_by_id(pairs_dir / path.name)
        reference.update({key: ref[key] for key in rows if key in ref})
        stem = path.name[:-len(".jsonl")]
        for target, source in ((analysis_new, rerun_dir), (analysis_ref, pairs_dir)):
            with open(source / f"{stem}.analysis.jsonl", "rb") as handle:
                for raw in handle:
                    if raw.strip():
                        row = json.loads(raw)
                        if row["base_id"] in wanted:
                            target[row["base_id"]] = raw.rstrip(b"\n").decode("utf-8")
    base_seen = {json.loads(line)["base_id"] for line in rerun.values()}
    mismatched = sorted(key for key in rerun if reference.get(key) != rerun[key])
    analysis_mismatched = sorted(key for key in analysis_new
                                 if analysis_ref.get(key) != analysis_new[key])
    return {
        "base_lines_requested": len(wanted), "base_lines_rerun": len(base_seen),
        "missing_base_lines": sorted(wanted - base_seen), "pair_rows_rerun": len(rerun),
        "pair_rows_identical": len(rerun) - len(mismatched), "pair_rows_mismatched": mismatched,
        "analysis_rows_identical": len(analysis_new) - len(analysis_mismatched),
        "analysis_rows_mismatched": analysis_mismatched,
        "identical": not mismatched and not analysis_mismatched and base_seen == wanted,
    }


# Tách biệt theo mã và bảng sở hữu.

EVAL_SETS = ("test_v1", "val", "testB_pool", "testB", "scan", "scan_app", "fingram_test",
             "fingram_dev")
CONTROL = ("parent", "subsidiary")


def ticker_of(doc_id: str) -> str:
    return doc_id.split("_", 1)[0]


def split_tickers(data: Path = DATA) -> dict[str, set[str]]:
    """Mã của từng tập theo các file nguồn đã commit."""
    v2 = data / "v2"
    sets: dict[str, set[str]] = {
        "test_v1": {ticker_of(row["doc_id"]) for row in read_csv(data / "sources.csv")},
        "train": {row["ticker"] for row in read_csv(v2 / "sources_train.csv")},
        "val": {row["ticker"] for row in read_csv(v2 / "sources_val.csv")},
        "val_train": {row["ticker"] for row in read_csv(v2 / "sources_valtrain.csv")},
        "testB_pool": {row["ticker"] for row in read_csv(v2 / "sources_testB_pool.csv")},
        "testB": {row["ticker"] for row in read_csv(v2 / "sources_testB.csv")},
    }
    for row in read_csv(v2 / "sources_scan.csv"):
        sets.setdefault(row["split"], set()).add(row["ticker"])
    for split in ("test", "dev"):
        sets[f"fingram_{split}"] = {row["company"] for lang in LANGS
                                    for row in iter_jsonl(v2 / f"fingram_pool_{split}_{lang}.jsonl")}
    return sets


def ownership_links(rows: list[dict[str, str]], train: set[str],
                    evaluation: set[str]) -> list[dict[str, str]]:
    """Cặp (mã train, mã đánh giá) có liên hệ chi phối theo bảng sở hữu."""
    def tokens(text: str) -> set[str]:
        text = re.sub(r"\([^)]*\)", " ", text)
        return {word for word in normalize(text).split() if len(word) > 2} - {
            "group", "jsc", "corporation", "company", "ltd", "co", "the", "tap", "doan", "and",
            "joint", "stock", "state", "owned", "commercial", "bank", "ultimate", "parent",
            "none", "unknown", "industries", "investment"}

    control = [row for row in rows if row["relation"] in CONTROL]
    found = []
    for row in control:
        mentioned = set(re.findall(r"(?<![.\w])[A-Z0-9]{3}\b",
                                   f"{row['parent_or_group']} {row['related_to']}"))
        for other in mentioned - {row["ticker"]}:
            pair = {row["ticker"], other}
            if pair & train and pair & evaluation and not pair <= (train & evaluation):
                found.append({"ticker": row["ticker"], "other": other, "rule": "named",
                              "parent_or_group": row["parent_or_group"]})
    for left in control:
        for right in control:
            if left["ticker"] >= right["ticker"]:
                continue
            pair = {left["ticker"], right["ticker"]}
            if not (pair & train and pair & evaluation) or len(pair & train) == 2:
                continue
            if tokens(left["parent_or_group"]) & tokens(right["parent_or_group"]):
                found.append({"ticker": left["ticker"], "other": right["ticker"],
                              "rule": "shared_parent",
                              "parent_or_group": f"{left['parent_or_group']} | "
                                                 f"{right['parent_or_group']}"})
    return found


def check_splits(data: Path = DATA, base_dir: Path = BASE_DIR) -> dict[str, Any]:
    v2 = data / "v2"
    sets = split_tickers(data)
    train = sets["train"]
    evaluation = set().union(*(sets[name] for name in EVAL_SETS))
    overlaps = {name: sorted(train & sets[name]) for name in (*EVAL_SETS, "val_train")}
    ownership = read_csv(v2 / "ownership.csv")
    tagged: dict[str, set[str]] = defaultdict(set)
    for row in ownership:
        match = re.search(r"set=([A-Za-z0-9_]+)", row["note"])
        tagged[row["ticker"]].add(match.group(1) if match else "")
    expected_tag = {"train": "train", "test_v1": "test_v1", "val": "val", "scan": "scan",
                    "scan_app": "scan_app"}
    tag_mismatch = []
    for name, tag in expected_tag.items():
        for ticker in sorted(sets[name]):
            if tag not in tagged.get(ticker, set()):
                tag_mismatch.append({"ticker": ticker, "set": name,
                                     "tags": sorted(tagged.get(ticker, set()))})
    for ticker in sorted(sets["testB_pool"]):
        if not any(tag.startswith("testB_") for tag in tagged.get(ticker, set())):
            tag_mismatch.append({"ticker": ticker, "set": "testB_pool",
                                 "tags": sorted(tagged.get(ticker, set()))})
    in_table = set(tagged)
    missing_rows = sorted((train | evaluation) - in_table)
    base_companies: dict[str, set[str]] = defaultdict(set)
    for path in sorted(base_dir.glob("*.lines.jsonl")):
        for row in iter_jsonl(path):
            base_companies[row["split"]].add(row["company"])
    data_companies = {f"base_decontam/{split}": sorted(values)
                      for split, values in base_companies.items()}
    for name in ("train_ocr_mix", "valtrain_ocr_mix"):
        companies = {row["company"] for lang in LANGS
                     for row in iter_jsonl(v2 / f"{name}_{lang}.jsonl")}
        data_companies[name] = sorted(companies)
    rq3b = json.loads((v2 / "rq3b_corpus_meta.json").read_text(encoding="utf-8"))
    rq3b_path = Path(rq3b["file"].replace("FIN_OCRFIX_DATA", str(DATA_ROOT)))
    if rq3b_path.exists():
        data_companies["rq3b_corpus"] = sorted({row["company"] for row in iter_jsonl(rq3b_path)})
    grammar = json.loads((v2 / "grammar_meta.json").read_text(encoding="utf-8"))
    data_companies["grammar/synthetic_train"] = sorted(
        grammar["sources"]["synthetic_train"]["companies"])
    data_companies["grammar/synthetic_val"] = sorted(
        grammar["sources"]["synthetic_val"]["companies"])
    train_like = ("base_decontam/train", "train_ocr_mix", "rq3b_corpus", "grammar/synthetic_train")
    leaks = {name: sorted(set(companies) - train) for name, companies in data_companies.items()
             if name in train_like}
    val_like = ("base_decontam/val_train", "valtrain_ocr_mix", "grammar/synthetic_val")
    leaks.update({name: sorted(set(companies) - sets["val"])
                  for name, companies in data_companies.items() if name in val_like})
    links = ownership_links(ownership, train, evaluation)
    cross = [{"ticker": row["ticker"], "parent_or_group": row["parent_or_group"],
              "related_to": row["related_to"]}
             for row in ownership if row["relation"] == "associate_below_control"
             and row["related_to"]]
    passed = (not any(overlaps.values()) and not any(leaks.values()) and not links
              and not missing_rows and not tag_mismatch and sets["testB"] <= sets["testB_pool"]
              and sets["val_train"] == sets["val"])
    return {
        "passed": passed, "sets": {name: sorted(values) for name, values in sets.items()},
        "train_overlap": overlaps, "data_companies": data_companies,
        "data_outside_split": leaks, "ownership_rows": len(ownership),
        "tickers_without_ownership_row": missing_rows, "set_tag_mismatch": tag_mismatch,
        "control_links_train_to_eval": links, "below_control_cross_links": cross,
    }


# Rò rỉ: tập đích và đơn vị huấn luyện.

def target_sets(data: Path = DATA) -> dict[tuple[str, str], dict[str, Any]]:
    """Văn bản đích theo (tập, ngôn ngữ); kind là standard hoặc proxy (chuỗi OCR của ảnh cắt)."""
    v2 = data / "v2"
    sets: dict[tuple[str, str], dict[str, Any]] = {}

    def add(name: str, lang: str, texts: Iterable[str], kind: str = "standard") -> None:
        entry = sets.setdefault((name, lang), {"kind": kind, "texts": []})
        entry["texts"].extend(text for text in texts if text)

    for lang in LANGS:
        add("test_v1", lang, (row["target"] for row in iter_jsonl(data / f"{lang}_test.jsonl")))
        add("dev_v1", lang, (row["target"] for row in iter_jsonl(data / f"{lang}_dev.jsonl")))
        add("val", lang, (row["target"] for row in iter_jsonl(v2 / f"val_{lang}.jsonl")))
        add("testB", lang, (row["target"] for row in iter_jsonl(v2 / f"testB_{lang}.jsonl")))
        for split in ("test", "dev"):
            add(f"fingram_pool_{split}", lang,
                (row["text"] for row in iter_jsonl(v2 / f"fingram_pool_{split}_{lang}.jsonl")))
            final = v2 / f"fingram_{split}_{lang}.jsonl"
            if final.exists():
                add(f"fingram_{split}", lang, (text for row in iter_jsonl(final)
                                               for text in (row["source"], *row["references"])))
        scan_gold = v2 / f"scan_eval_{lang}.jsonl"
        if scan_gold.exists():
            add("scan_gold", lang, (row["target"] for row in iter_jsonl(scan_gold)))
    if (v2 / "scan_app_vi.jsonl").exists():
        add("scan_app_gold", "vi", (row["target"] for row in iter_jsonl(v2 / "scan_app_vi.jsonl")))
    for row in iter_jsonl(v2 / "scan_crops.jsonl"):
        name = "scan_app_proxy" if row["set"] == "scan_app" else "scan_proxy"
        add(name, row["lang"], [row["ocr_proxy"]], kind="proxy")
    return sets


def training_units(data: Path = DATA, base_dir: Path = BASE_DIR,
                   data_root: Path = DATA_ROOT) -> dict[tuple[str, str], list[str]]:
    """Văn bản huấn luyện theo (nhóm, ngôn ngữ): dòng gốc train, dòng đối chứng, ngữ cảnh còn giữ,
    văn bản RQ3b, câu dữ liệu ngữ pháp (nguồn và đích) và dòng gốc val-train (chỉ để báo cáo)."""
    v2 = data / "v2"
    units: dict[tuple[str, str], list[str]] = defaultdict(list)
    for path in sorted(base_dir.glob("*.lines.jsonl")):
        for row in iter_jsonl(path):
            if row["gate"] is not None:
                continue
            group = "train_line" if row["split"] == "train" else "val_train_line"
            units[(group, row["lang"])].append(row["target"])
            if row["split"] != "train":
                continue
            dropped = set((row.get("decontam") or {}).get("context_dropped") or [])
            for side in ("prev", "next"):
                if row.get(side) and side not in dropped:
                    units[("context", row["lang"])].append(row[side]["text"])
    for lang in LANGS:
        for row in iter_jsonl(v2 / f"train_ocr_mix_{lang}.jsonl"):
            if row["component"] == "control":
                units[("control", lang)].append(row["target"])
    rq3b = data_root / "v2" / "rq3b" / "rq3b_corpus_vi.jsonl"
    if rq3b.exists():
        units[("rq3b", "vi")].extend(row["text"] for row in iter_jsonl(rq3b))
    for name in ("grammar_train.jsonl", "grammar_train_llm.jsonl"):
        path = data_root / "v2" / "grammar" / name
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            origin = row.get("origin") or ""
            group = "grammar_report" if origin.startswith("synthetic") else "grammar_public"
            units[(group, row["lang"])].extend((row["source"], row["target"]))
    return {key: sorted(set(values)) for key, values in units.items()}


def train_pages(base_dir: Path = BASE_DIR) -> dict[str, list[str]]:
    """Văn bản nối liền của các dòng train còn giữ theo (tài liệu, trang, nửa trang), theo ngôn ngữ."""
    pages: dict[tuple[str, str], list[str]] = defaultdict(list)
    for path in sorted(base_dir.glob("*.lines.jsonl")):
        for row in iter_jsonl(path):
            if row["gate"] is None and row["split"] == "train":
                key = (row["lang"], f"{row['doc_id']}|{row['page']}|{row.get('half')}")
                pages[key].append(row["target"])
    out: dict[str, list[str]] = defaultdict(list)
    for (lang, _), lines in sorted(pages.items()):
        out[lang].append(" ".join(lines))
    return out


STANDARD_RULES = {"ratio": 85, "token_set": 95, "token_set_length_ratio": 0.8, "partial": 95,
                  "partial_min_chars": 30, "partial_min_unit_words": 5}
PROXY_RULES = {"ratio": 80, "partial": 90, "partial_min_chars": 30, "partial_min_unit_words": 5}


def similarity_scan(targets: list[str], units: list[str], kind: str,
                    partial_limit: int | None = None) -> list[dict[str, Any]]:
    """Tính điểm khớp lớn nhất của từng đích tới các đơn vị theo ngưỡng độ dài của mỗi luật."""
    import numpy as np
    from rapidfuzz import fuzz, process

    rules = PROXY_RULES if kind == "proxy" else STANDARD_RULES
    out = [{"text": text, "ratio": 0, "ratio_unit": None} for text in targets]
    if not targets or not units:
        return out
    ratio = process.cdist(targets, units, scorer=fuzz.ratio, dtype=np.float32, workers=-1)
    best = ratio.argmax(axis=1)
    for index, row in enumerate(out):
        row["ratio"] = round(float(ratio[index, best[index]]), 2)
        row["ratio_unit"] = units[best[index]]
    del ratio
    if kind != "proxy":
        lengths_t = np.array([len(text) for text in targets], dtype=np.float32)[:, None]
        lengths_u = np.array([len(text) for text in units], dtype=np.float32)[None, :]
        token = process.cdist(targets, units, scorer=fuzz.token_set_ratio, dtype=np.float32,
                              workers=-1, score_cutoff=90)
        balanced = (np.minimum(lengths_t, lengths_u) / np.maximum(lengths_t, lengths_u)
                    >= rules["token_set_length_ratio"])
        token = np.where(balanced, token, 0)
        best = token.argmax(axis=1)
        for index, row in enumerate(out):
            row["token_set"] = round(float(token[index, best[index]]), 2)
            row["token_set_unit"] = units[best[index]] if row["token_set"] else None
        del token
    long_index = [i for i, text in enumerate(targets) if len(text) >= rules["partial_min_chars"]]
    if partial_limit is not None:
        long_index = long_index[:partial_limit]
    long_units = [unit for unit in units if len(unit.split()) >= rules["partial_min_unit_words"]]
    if long_index and long_units:
        partial = process.cdist([targets[i] for i in long_index], long_units,
                                scorer=fuzz.partial_ratio, dtype=np.float32, workers=-1,
                                score_cutoff=rules["partial"] - 5)
        best = partial.argmax(axis=1)
        for row_index, index in enumerate(long_index):
            score = round(float(partial[row_index, best[row_index]]), 2)
            out[index]["partial"] = score
            out[index]["partial_unit"] = long_units[best[row_index]] if score else None
    return out


def containment_scan(targets: Iterable[str], texts: Iterable[str], kind: str = "standard",
                     max_examples: int = 20) -> dict[str, Any]:
    """Kiểm tra nội dung chứa bằng chuỗi liền hoặc cửa sổ n-gram trên văn bản đã chuẩn hóa."""
    n, share, short_range = (5, 0.3, ()) if kind == "proxy" else (8, 0.5, (5, 6, 7))
    short: dict[int, set[str]] = defaultdict(set)
    tiny: dict[int, set[str]] = defaultdict(set)
    grams: dict[str, list[str]] = defaultdict(list)
    needed: dict[str, tuple[set[str], int]] = {}
    for target in set(targets):
        words = target.split()
        if len(words) in short_range:
            short[len(words)].add(target)
        elif len(words) >= n:
            distinct = set(word_ngrams(words, n))
            needed[target] = (distinct, len(words) + 2)
            for gram in distinct:
                grams[gram].append(target)
        elif 0 < len(words) < 5 and kind != "proxy":
            tiny[len(words)].add(target)
    hits: dict[str, str] = {}
    tiny_hits: set[str] = set()
    for text in texts:
        words = text.split()
        for size, pool in short.items():
            for gram in word_ngrams(words, size):
                if gram in pool and gram not in hits:
                    hits[gram] = text
        for size, pool in tiny.items():
            tiny_hits.update(gram for gram in word_ngrams(words, size) if gram in pool)
        candidates: Counter[str] = Counter()
        for gram in set(word_ngrams(words, n)):
            for target in grams.get(gram, ()):
                candidates[target] += 1
        for target, count in candidates.items():
            distinct, window = needed[target]
            if target in hits or count < share * len(distinct):
                continue
            if window_hits(words, distinct, n, window) >= share * len(distinct):
                hits[target] = text
    examples = [{"target": target, "text": text[:300]}
                for target, text in sorted(hits.items())[:max_examples]]
    return {
        "targets_short": sum(len(pool) for pool in short.values()),
        "targets_long": len(needed), "hits": len(hits), "examples": examples,
        "targets_under_5_words": sum(len(pool) for pool in tiny.values()),
        "under_5_words_contained": len(tiny_hits),
    }


# Câu công khai (W&I, FCE, bmd1905) không lấy từ báo cáo; partial_ratio chỉ tính cho văn bản báo cáo.
NO_PARTIAL = ("grammar_public",)
UNIT_GROUPS_TRAIN = ("train_line", "control", "context", "rq3b", "grammar_report",
                     "grammar_public")


def check_decontam(sample: int = 100, partial_limit: int = 60, seed: int = SEED,
                   data: Path = DATA, base_dir: Path = BASE_DIR,
                   data_root: Path = DATA_ROOT) -> dict[str, Any]:
    """Độ giống lớn nhất trên mẫu đích có seed (mọi đích của tập đại diện) và luật nội dung chứa
    trên mọi đích, so với từng nhóm đơn vị huấn luyện cùng ngôn ngữ và văn bản trang train."""
    targets = target_sets(data)
    units = training_units(data, base_dir, data_root)
    pages = train_pages(base_dir)
    result: dict[str, Any] = {"sample_per_set": sample, "partial_limit_per_set": partial_limit,
                              "seed": seed, "standard_rules": STANDARD_RULES,
                              "proxy_rules": PROXY_RULES, "sets": {}, "units": {}}
    for lang in LANGS:
        groups = {group: [normalize(text) for text in units.get((group, lang), [])]
                  for group in (*UNIT_GROUPS_TRAIN, "val_train_line")}
        groups = {group: sorted(set(texts)) for group, texts in groups.items() if texts}
        result["units"][lang] = {group: len(texts) for group, texts in groups.items()}
        page_texts = [normalize(text) for text in pages.get(lang, [])]
        result["units"][lang]["train_pages"] = len(page_texts)
        for (name, target_lang), entry in sorted(targets.items()):
            if target_lang != lang:
                continue
            kind = entry["kind"]
            normalized = sorted({normalize(text) for text in entry["texts"]} - {""})
            chosen = seeded_sample(normalized, sample, seed, f"{name}:{lang}") if (
                kind != "proxy") else normalized
            cell: dict[str, Any] = {"kind": kind, "unique_targets": len(normalized),
                                    "similarity_sample": len(chosen), "groups": {}}
            for group, texts in groups.items():
                limit = 0 if group in NO_PARTIAL else (None if kind == "proxy" else partial_limit)
                scores = similarity_scan(chosen, texts, kind, limit)
                summary: dict[str, Any] = {"max_ratio": max(row["ratio"] for row in scores)}
                rules = PROXY_RULES if kind == "proxy" else STANDARD_RULES
                summary["ratio_hits"] = sum(row["ratio"] >= rules["ratio"] for row in scores)
                if kind != "proxy":
                    summary["max_token_set_balanced"] = max(row.get("token_set", 0)
                                                            for row in scores)
                    summary["token_set_hits"] = sum(row.get("token_set", 0) >= rules["token_set"]
                                                    for row in scores)
                partial_rows = [row for row in scores if "partial" in row]
                summary["partial_checked"] = len(partial_rows)
                summary["max_partial_ge85"] = max((row["partial"] for row in partial_rows),
                                                  default=0)
                summary["partial_hits"] = sum(row["partial"] >= rules["partial"]
                                              for row in partial_rows)
                worst = sorted(scores, key=lambda row: (-row["ratio"], row["text"]))[:1]
                summary["worst_ratio_pair"] = [worst[0]["text"], worst[0]["ratio_unit"]]
                examples = [[row["text"], row["ratio_unit"], row["ratio"]] for row in scores
                            if row["ratio"] >= rules["ratio"]][:5]
                if examples:
                    summary["ratio_examples"] = examples
                examples = [[row["text"], row["partial_unit"]] for row in partial_rows
                            if row["partial"] >= rules["partial"]][:5]
                if examples:
                    summary["partial_examples"] = examples
                examples = [[row["text"], row["token_set_unit"]] for row in scores
                            if row.get("token_set", 0) >= STANDARD_RULES["token_set"]][:5]
                if examples:
                    summary["token_set_examples"] = examples
                summary["containment"] = containment_scan(normalized, texts, kind)
                cell["groups"][group] = summary
            cell["groups"]["train_pages"] = {"containment": containment_scan(normalized,
                                                                             page_texts, kind)}
            result["sets"][f"{name}/{lang}"] = cell
            print(f"[qa] decontam {name}/{lang}", flush=True)
    return result


# QA 100 dòng train/val.

QA_ALLOCATION = {("train", "v1"): 10, ("train", "spread"): 10, ("train", "bg_image"): 10,
                 ("val_train", "any"): 10, ("val", "any"): 10}
QA_SHEET_LINES = 5


def path_class(extraction_path: str) -> str:
    if extraction_path.startswith("bg_image"):
        return "bg_image"
    return "spread" if extraction_path.startswith("spread") else "v1"


def val_base_lines(data: Path = DATA) -> list[dict]:
    """Dòng gốc của val (một bản ghi light mỗi dòng gốc) kèm tệp PDF và hộp từ line manifest."""
    manifest = {row["id"]: row for row in iter_jsonl(data / "v2" / "val_line_manifest.jsonl")}
    rows = []
    for lang in LANGS:
        for record in iter_jsonl(data / "v2" / f"val_{lang}.jsonl"):
            if record["noise"] != "light":
                continue
            entry = manifest[record["id"]]
            rows.append({"base_id": record["id"].rsplit("_", 1)[0], "split": "val", "lang": lang,
                         "doc_id": record["doc_id"], "company": ticker_of(record["doc_id"]),
                         "filename": entry["filename"], "page": entry["page"],
                         "bbox": entry["bbox"], "half": None, "extraction_path": "v1_pipeline",
                         "section": "fs", "target": record["target"],
                         "has_number": record["has_number"], "clean_cer": None})
    return rows


def qa_sample(base_lines: Iterable[dict], val_lines: Iterable[dict], seed: int = SEED,
              allocation: dict[tuple[str, str], int] = QA_ALLOCATION) -> list[dict]:
    """Mẫu phân tầng có seed: mỗi ngôn ngữ 10 dòng train theo từng đường trích (v1, tách đôi, ảnh
    nền), 10 dòng val-train và 10 dòng val; khóa sha256("seed:qa:tầng:base_id")."""
    strata: dict[tuple[str, str, str], dict[str, dict]] = defaultdict(dict)
    for row in base_lines:
        kind = path_class(row["extraction_path"]) if row["split"] == "train" else "any"
        strata[(row["split"], kind, row["lang"])][row["base_id"]] = row
    for row in val_lines:
        strata[("val", "any", row["lang"])][row["base_id"]] = row
    chosen = []
    for (split, kind), count in allocation.items():
        for lang in LANGS:
            pool = strata.get((split, kind, lang), {})
            tag = f"qa:{split}:{kind}:{lang}"
            for base_id in seeded_sample(pool, count, seed, tag):
                row = dict(pool[base_id])
                row["stratum"] = f"{split}/{kind}/{lang}"
                chosen.append(row)
    for index, row in enumerate(chosen, start=1):
        row["qa_index"] = index
    return chosen


def sample_fields(row: dict) -> dict:
    keys = ("qa_index", "stratum", "base_id", "split", "lang", "company", "doc_id", "filename",
            "page", "half", "bbox", "extraction_path", "section", "target", "has_number",
            "clean_cer")
    return {key: row.get(key) for key in keys}


def text_checks(row: dict) -> dict[str, Any]:
    """Kiểm tra tự động lớp văn bản không cần PDF: NFC, ký tự PUA hoặc định dạng ẩn, độ dài 5–40
    từ, ngôn ngữ theo dòng, has_number khớp đích, CER ảnh sạch đã lưu."""
    from datagen_v2 import line_language

    target = row["target"]
    words = len(target.split())
    pua = any(0xE000 <= ord(char) <= 0xF8FF for char in target)
    hidden = any(unicodedata.category(char) == "Cf" for char in target)
    language = line_language(target)
    return {
        "nfc": unicodedata.normalize("NFC", target) == target, "pua": pua, "format_chars": hidden,
        "words": words, "length_ok": 5 <= words <= 40, "line_language": language,
        "language_ok": language in (row["lang"], "unk"),
        "has_number_ok": row["has_number"] == any(char.isdigit() for char in target),
    }


def render_sample(rows: list[dict], pdf_dir: Path, out_dir: Path, dpi: int = 200,
                  sheet_lines: int = QA_SHEET_LINES) -> list[dict]:
    """(Trong container) ảnh sạch của từng dòng ở `dpi`, văn bản lớp PDF trong hộp, OCR ảnh sạch
    300 dpi; ghép `sheet_lines` dòng một tờ PNG để đọc."""
    import pymupdf
    from PIL import Image, ImageDraw

    import datagen_v2 as dg

    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    crops = []
    for row in rows:
        pdf_path = pdf_dir / row["filename"]
        x0, y0, x1, y1 = row["bbox"]
        with pymupdf.open(pdf_path) as doc:
            page = doc[row["page"] - 1]
            clip = pymupdf.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2)
            pix = page.get_pixmap(dpi=dpi, clip=clip)
            crop = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            clip_text = " ".join(page.get_text("text", clip=pymupdf.Rect(row["bbox"])).split())
        clean = dg.render_clean(pdf_path, row["page"], row["bbox"])
        ocr = dg.ocr_image(clean, row["lang"])["text"]
        name = f"qa_{row['qa_index']:03d}.png"
        crop.save(out_dir / name)
        crops.append((row["qa_index"], crop))
        results.append({"qa_index": row["qa_index"], "crop": name,
                        "crop_pixel_sha256": dg.pixel_sha256(crop), "clip_text": clip_text,
                        "clean_ocr": ocr, "clean_ocr_cer": round(dg.cer(ocr, row["target"]), 6)})
    for start in range(0, len(crops), sheet_lines):
        part = crops[start:start + sheet_lines]
        scale = [min(1.0, 1500 / crop.width) for _, crop in part]
        sizes = [(int(crop.width * s), int(crop.height * s)) for (_, crop), s in zip(part, scale)]
        height = sum(h + 30 for _, h in sizes) + 10
        sheet = Image.new("RGB", (max(w for w, _ in sizes) + 20, height), "white")
        draw = ImageDraw.Draw(sheet)
        y = 5
        for (index, crop), size in zip(part, sizes):
            draw.text((10, y), f"#{index}", fill=(200, 0, 0))
            sheet.paste(crop.resize(size), (10, y + 14))
            y += size[1] + 30
        sheet.save(out_dir / f"sheet_{part[0][0]:03d}_{part[-1][0]:03d}.png")
    return results


LIGATURES = re.compile("[\ufb00-\ufb06]")
SPOTCHECK_SHARE = 0.1


def clip_contains(clip_text: str, target: str) -> bool:
    """Văn bản lớp PDF trong hộp (gộp khoảng trắng) chứa đích; hộp có thể chạm nét dòng kề."""
    def flat(text: str) -> str:
        return " ".join(unicodedata.normalize("NFC", text).split())

    return flat(target) in flat(clip_text)


def qa_record(sample: list[dict], render: list[dict], verdicts: list[dict], reader: dict[str, Any],
              seed: int = SEED) -> tuple[dict[str, Any], list[dict]]:
    """Gộp kiểm tra tự động và kết quả đọc ảnh thành báo cáo QA và hàng spotcheck."""
    rendered = {row["qa_index"]: row for row in render}
    read = {row["qa_index"]: row for row in verdicts}
    lines = []
    for row in sample:
        image = rendered[row["qa_index"]]
        verdict = read.get(row["qa_index"], {})
        checks = text_checks(row)
        checks["clip_contains_target"] = clip_contains(image["clip_text"], row["target"])
        checks["clean_ocr_cer"] = image["clean_ocr_cer"]
        checks["clean_ocr_ok"] = image["clean_ocr_cer"] <= 0.10
        checks["ligature_codepoint"] = bool(LIGATURES.search(row["target"]))
        automatic_ok = (checks["nfc"] and not checks["pua"] and not checks["format_chars"]
                        and checks["length_ok"] and checks["language_ok"]
                        and checks["has_number_ok"] and checks["clip_contains_target"]
                        and checks["clean_ocr_ok"])
        lines.append({
            "qa_index": row["qa_index"], "stratum": row["stratum"], "base_id": row["base_id"],
            "split": row["split"], "lang": row["lang"], "doc_id": row["doc_id"],
            "page": row["page"], "half": row["half"], "extraction_path": row["extraction_path"],
            "target": row["target"], "crop": image["crop"],
            "crop_pixel_sha256": image["crop_pixel_sha256"], "automatic": checks,
            "automatic_ok": automatic_ok, "reader_1": verdict.get("verdict"),
            "reader_1_correction": verdict.get("correction"), "reader_1_note": verdict.get("note"),
        })
    by_stratum: dict[str, Counter] = defaultdict(Counter)
    for line in lines:
        cell = by_stratum[line["stratum"]]
        cell["lines"] += 1
        cell["automatic_ok"] += line["automatic_ok"]
        cell[f"reader_1_{line['reader_1']}"] += 1
    agree = sum(line["reader_1"] == "agree" for line in lines)
    order = seeded_sample([line["base_id"] for line in lines],
                          round(SPOTCHECK_SHARE * len(lines)), seed, "qa_trainval_spotcheck")
    chosen = {base_id: index for index, base_id in enumerate(order)}
    spot = sorted((line for line in lines if line["base_id"] in chosen),
                  key=lambda line: chosen[line["base_id"]])
    report = {
        "plan": "ke_hoach_v2 4.3 QA 100 train/val lines; eval_protocol_v2 section 2",
        "seed": seed, "allocation": {f"{split}/{kind}": count
                                     for (split, kind), count in QA_ALLOCATION.items()},
        "allocation_rule": "per language: 10 train lines for each extraction path class (v1, "
                           "spread half, background image), 10 val-train, 10 val base lines; "
                           "key sha256(seed:qa:split:class:lang:base_id), smallest first",
        "automatic_rule": "target NFC, no PUA or Cf characters, 5-40 words, line language "
                          "matches, has_number matches digits, PDF text in the bbox contains the "
                          "target, clean 300 dpi OCR CER <= 0.10",
        "visual_rule": "reader sees the 200 dpi clean crop (bbox +2 pt) and the target; agree when "
                       "every character, diacritic and punctuation mark of the target is what the "
                       "crop shows for that line",
        "reader_1": reader,
        "reader_2": {"status": "pending", "note": "second reader from a different model family"
                                                  ", then arbitration of disagreements"},
        "summary": {
            "lines": len(lines), "automatic_ok": sum(line["automatic_ok"] for line in lines),
            "reader_1_agree": agree, "reader_1_disagree": sum(
                line["reader_1"] == "disagree" for line in lines),
            "reader_1_unreadable": sum(line["reader_1"] == "unreadable" for line in lines),
            "reader_1_missing": sum(line["reader_1"] is None for line in lines),
            "ligature_codepoint_targets": sum(line["automatic"]["ligature_codepoint"]
                                              for line in lines),
            "by_stratum": {key: dict(value) for key, value in sorted(by_stratum.items())},
            "automatic_failures": {
                key: sum(not line["automatic"][key] for line in lines)
                for key in ("nfc", "length_ok", "language_ok", "has_number_ok",
                            "clip_contains_target", "clean_ocr_ok")},
        },
        "spotcheck": {"share": SPOTCHECK_SHARE, "rows": len(spot), "seed": seed,
                      "file": "data/v2/spotcheck/qa_trainval.csv"},
        "lines": lines,
    }
    spot_rows = [{"qa_index": line["qa_index"], "base_id": line["base_id"],
                  "crop": f"FIN_OCRFIX_DATA/v2/qa/trainval/{line['crop']}",
                  "target": line["target"], "checker_ok": "", "checker_note": ""}
                 for line in spot]
    return report, spot_rows


def write_spotcheck(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["qa_index", "base_id", "crop", "target", "checker_ok", "checker_note"]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

# Công thức val/test-B so với test v1.

def recipe_profile(records: list[dict]) -> dict[str, Any]:
    """Số bản ghi, tài liệu, dòng gốc mỗi tài liệu, dòng có số mỗi tài liệu và mức nhiễu."""
    base: dict[str, dict] = {}
    noise: dict[str, set[str]] = defaultdict(set)
    for row in records:
        base_id = row["id"].rsplit("_", 1)[0]
        base[base_id] = row
        noise[base_id].add(row["noise"])
    per_doc = Counter(row["doc_id"] for row in base.values())
    numeric = Counter(row["doc_id"] for row in base.values() if row["has_number"])
    return {
        "records": len(records), "base_lines": len(base), "documents": len(per_doc),
        "lines_per_doc": sorted(set(per_doc.values())),
        "numeric_per_doc": sorted({numeric.get(doc, 0) for doc in per_doc}),
        "numeric_share": round(sum(numeric.values()) / max(1, len(base)), 4),
        "noise_levels": sorted({level for levels in noise.values() for level in levels}),
        "every_base_has_light_and_heavy": all(levels == {"light", "heavy"}
                                              for levels in noise.values()),
        "unique_ids": len({row["id"] for row in records}) == len(records),
        "fields": sorted({key for row in records for key in row}),
    }


def check_recipes(data: Path = DATA) -> dict[str, Any]:
    v2 = data / "v2"
    v1_meta = json.loads((data / "dataset.meta.json").read_text(encoding="utf-8"))
    v1_lock = json.loads((data / "dataset.lock.json").read_text(encoding="utf-8"))
    keys = ("seed", "render_dpi", "margin_px", "noise_settings", "ocr_config", "versions",
            "split_policy")
    out: dict[str, Any] = {"v1": {}, "sets": {}}
    v1_ids: set[str] = set()
    for lang in LANGS:
        records = read_jsonl(data / f"{lang}_test.jsonl")
        v1_ids.update(row["id"] for row in records)
        v1_ids.update(row["id"] for row in iter_jsonl(data / f"{lang}_dev.jsonl"))
        out["v1"][lang] = recipe_profile(records)
    passed = True
    seen: set[str] = set()
    for name, docs in (("val", {"vi": 4, "en": 4}), ("testB", {"vi": 8, "en": 5})):
        meta = json.loads((v2 / f"{name}_build_meta.json").read_text(encoding="utf-8"))
        stats = json.loads((v2 / f"{name}_stats.json").read_text(encoding="utf-8"))
        same = {key: meta.get(key) == v1_meta.get(key) for key in keys}
        cell: dict[str, Any] = {"meta_equal_to_v1": same,
                                "build_script_sha256_lf": stats.get("build_script_sha256_lf"),
                                "build_script_matches_v1_lock": stats.get(
                                    "build_script_sha256_lf") == v1_lock["build_script_sha256"],
                                "dev_lines": meta.get("dev_lines_per_language")}
        for lang in LANGS:
            records = read_jsonl(v2 / f"{name}_{lang}.jsonl")
            profile = recipe_profile(records)
            ids = {row["id"] for row in records}
            profile["ids_shared_with_v1"] = len(ids & v1_ids)
            profile["ids_shared_with_other_v2_set"] = len(ids & seen)
            seen |= ids
            expected_lines = 100 if lang == "vi" else 50
            profile["matches_recipe"] = (
                profile["documents"] == docs[lang] and profile["lines_per_doc"] == [expected_lines]
                and (lang == "en" or profile["numeric_per_doc"] == [20])
                and profile["every_base_has_light_and_heavy"] and profile["unique_ids"]
                and profile["fields"] == out["v1"][lang]["fields"]
                and not profile["ids_shared_with_v1"] and not profile["ids_shared_with_other_v2_set"])
            passed &= profile["matches_recipe"]
            cell[lang] = profile
        passed &= all(value for key, value in same.items() if key != "versions")
        passed &= cell["build_script_matches_v1_lock"] and cell["dev_lines"] == 0
        out["sets"][name] = cell
    out["passed"] = bool(passed)
    return out


# Tệp trong data/v2: UTF-8, LF, NFC, JSON hợp lệ, cỡ.

TEXT_SUFFIXES = (".json", ".jsonl", ".csv", ".m2", ".txt", ".md")
MAX_COMMIT_BYTES = 50 * 1024 * 1024


def committable_files(v2: Path = DATA_V2) -> list[Path]:
    """Tệp trong data/v2 mà git không bỏ qua (git check-ignore), sắp theo đường dẫn."""
    import subprocess

    files = sorted(path for path in v2.rglob("*") if path.is_file())
    relative = [path.relative_to(ROOT).as_posix() for path in files]
    # Đầu vào dạng byte: chế độ văn bản trên Windows đổi \n thành \r\n và git không khớp đường.
    ignored = set(subprocess.run(["git", "check-ignore", "--stdin"], cwd=ROOT,
                                 input="\n".join(relative).encode("utf-8"),
                                 capture_output=True).stdout.decode("utf-8").split())
    return [path for path, rel in zip(files, relative) if rel not in ignored]


def file_check(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    result: dict[str, Any] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if path.suffix not in TEXT_SUFFIXES:
        return result
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        result["utf8"] = False
        return result
    result.update({"utf8": True, "bom": text.startswith("﻿"), "crlf": "\r" in text,
                   "nfc": unicodedata.normalize("NFC", text) == text,
                   "final_newline": text.endswith("\n") or not text})
    if path.suffix == ".jsonl":
        bad = 0
        keys: Counter[tuple[str, ...]] = Counter()
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                keys[tuple(sorted(json.loads(line)))] += 1
            except json.JSONDecodeError:
                bad += 1
        result.update({"rows": sum(keys.values()), "invalid_rows": bad,
                       "schemas": len(keys)})
    elif path.suffix == ".json":
        try:
            json.loads(text)
            result["valid_json"] = True
        except json.JSONDecodeError:
            result["valid_json"] = False
    return result


def check_files(v2: Path = DATA_V2) -> dict[str, Any]:
    files = {path.relative_to(ROOT).as_posix(): file_check(path) for path in committable_files(v2)}
    problems = {name: info for name, info in files.items()
                if info.get("utf8") is False or info.get("bom") or info.get("crlf")
                or info.get("nfc") is False or info.get("invalid_rows")
                or info.get("valid_json") is False or info["bytes"] > MAX_COMMIT_BYTES
                or info.get("final_newline") is False}
    largest = sorted(files.items(), key=lambda item: -item[1]["bytes"])[:5]
    return {"passed": not problems, "files": len(files),
            "total_bytes": sum(info["bytes"] for info in files.values()),
            "largest": [[name, info["bytes"]] for name, info in largest],
            "problems": problems,
            "multi_schema_jsonl": {name: info["schemas"] for name, info in files.items()
                                   if info.get("schemas", 1) > 1}}


# Tổng hợp.

MIX_FILES = ("ocr_confusion.json", "ocr_mix_summary.json", "pairs_manifest.json",
             "train_ocr_mix_vi.jsonl", "train_ocr_mix_en.jsonl", "valtrain_ocr_mix_vi.jsonl",
             "valtrain_ocr_mix_en.jsonl")


def compare_files(left: Path, right: Path, names: Iterable[str]) -> dict[str, Any]:
    """So sha256 của các tệp cùng tên ở hai thư mục."""
    files = {}
    for name in names:
        a, b = left / name, right / name
        files[name] = {"identical": a.exists() and b.exists()
                       and file_sha256(a) == file_sha256(b),
                       "sha256": file_sha256(a) if a.exists() else None}
    return {"passed": all(info["identical"] for info in files.values()), "files": files}


def check_ligatures(data: Path = DATA, data_root: Path = DATA_ROOT) -> dict[str, Any]:
    """Chữ ghép U+FB00–FB06: đích huấn luyện, nguồn dòng đối chứng, văn bản RQ3b và câu ngữ pháp
    lấy từ báo cáo không được có; đích đánh giá và nguồn OCR chỉ được đếm."""
    v2 = data / "v2"

    def count(texts: Iterable[str]) -> int:
        return sum(bool(LIGATURES.search(text)) for text in texts)

    training: dict[str, int] = {}
    ocr_sources: dict[str, int] = {}
    for name in ("train_ocr_mix", "valtrain_ocr_mix"):
        for lang in LANGS:
            rows = list(iter_jsonl(v2 / f"{name}_{lang}.jsonl"))
            training[f"{name}_{lang}/target"] = count(row["target"] for row in rows)
            training[f"{name}_{lang}/control_source"] = count(
                row["source"] for row in rows if row["component"] == "control")
            ocr_sources[f"{name}_{lang}"] = count(
                row["source"] for row in rows if row["component"] != "control")
    rq3b = data_root / "v2" / "rq3b" / "rq3b_corpus_vi.jsonl"
    if rq3b.exists():
        training["rq3b_corpus_vi/text"] = count(row["text"] for row in iter_jsonl(rq3b))
    grammar = [data_root / "v2" / "grammar" / name
               for name in ("grammar_train.jsonl", "grammar_train_llm.jsonl")]
    for path in [*grammar, v2 / "grammar_val.jsonl"]:
        if path.exists():
            rows = [row for row in iter_jsonl(path)
                    if (row.get("origin") or "").startswith("synthetic")]
            training[f"{path.stem}/synthetic"] = count(
                text for row in rows for text in (row["source"], row["target"]))
    targets = {f"{name}/{lang}": count(entry["texts"])
               for (name, lang), entry in sorted(target_sets(data).items())}
    return {"passed": not any(training.values()), "training": training,
            "evaluation_targets_reported": {key: value for key, value in targets.items() if value},
            "ocr_sources_reported": ocr_sources}


def check_grammar_units(data: Path = DATA, data_root: Path = DATA_ROOT) -> dict[str, Any]:
    """Phía đơn vị: câu ngữ pháp dựng từ báo cáo train (nguồn và đích, cả hai tệp train) bị luật
    mục 4.4 loại khi so với mọi đích cùng ngôn ngữ (đủ, không lấy mẫu)."""
    import numpy as np
    from rapidfuzz import fuzz, process

    targets = target_sets(data)
    out: dict[str, Any] = {}
    for lang in LANGS:
        pools = {kind: sorted({normalize(text) for (_, target_lang), entry in targets.items()
                               if target_lang == lang and entry["kind"] == kind
                               for text in entry["texts"]} - {""})
                 for kind in ("standard", "proxy")}
        records: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for name in ("grammar_train.jsonl", "grammar_train_llm.jsonl"):
            path = data_root / "v2" / "grammar" / name
            if not path.exists():
                continue
            for row in iter_jsonl(path):
                if row["lang"] == lang and (row.get("origin") or "").startswith("synthetic"):
                    for text in (row["source"], row["target"]):
                        records[normalize(text)].append((name, row["id"]))
        units = sorted(records)
        if not units:
            continue
        flagged: dict[str, set[str]] = defaultdict(set)
        long_units = [unit for unit in units if len(unit.split()) >= 5]
        checks = (("ratio", units, pools["standard"], fuzz.ratio, 85, 0),
                  ("proxy_ratio", units, pools["proxy"], fuzz.ratio, 80, 0),
                  ("partial", long_units, pools["standard"], fuzz.partial_ratio, 95, 30),
                  ("proxy_partial", long_units, pools["proxy"], fuzz.partial_ratio, 90, 30))
        for rule, left, right, scorer, cutoff, min_chars in checks:
            right = [text for text in right if len(text) >= min_chars]
            scores = process.cdist(left, right, scorer=scorer, dtype=np.float32, workers=-1,
                                   score_cutoff=cutoff)
            flagged[rule].update(left[i] for i in np.where(scores.max(axis=1) >= cutoff)[0])
        for kind in ("standard", "proxy"):
            for unit in units:
                if containment_scan(pools[kind], [unit], kind)["hits"]:
                    flagged[f"containment_{kind}"].add(unit)
        hit = set().union(*flagged.values())
        out[lang] = {"unique_texts": len(units),
                     "records": len({item for items in records.values() for item in items}),
                     "flagged_texts_by_rule": {key: len(value) for key, value in flagged.items()},
                     "flagged_texts": len(hit),
                     "flagged_records": len({item for text in hit for item in records[text]}),
                     "examples": sorted(hit)[:10]}
    return out


FAMILIES = {"ocr_mode": ("train_line", "context", "control"), "rq3b": ("rq3b",),
            "grammar": ("grammar_report", "grammar_public")}


def summarize_decontam(result: dict[str, Any]) -> dict[str, Any]:
    """Tóm tắt kết quả lọc rò rỉ theo nhóm dữ liệu huấn luyện."""
    sets = {}
    family_pass = {family: True for family in FAMILIES}
    for name, cell in result["sets"].items():
        proxy = cell["kind"] == "proxy"
        rules = PROXY_RULES if proxy else STANDARD_RULES
        summary: dict[str, Any] = {"kind": cell["kind"], "unique_targets": cell["unique_targets"],
                                   "similarity_sample": cell["similarity_sample"]}
        for family, groups in FAMILIES.items():
            present = [cell["groups"][group] for group in groups if group in cell["groups"]]
            if not present:
                continue
            violations = {}
            for group in groups:
                value = cell["groups"].get(group)
                if not value:
                    continue
                counts = {"ratio": value["ratio_hits"], "partial": value["partial_hits"],
                          "token_set": value.get("token_set_hits", 0),
                          "containment": value["containment"]["hits"]}
                counts = {key: count for key, count in counts.items() if count}
                if counts:
                    violations[group] = counts
            entry = {"max_ratio": max(value["max_ratio"] for value in present),
                     "max_partial_ge_cutoff": max(value["max_partial_ge85"] for value in present),
                     "violations": violations}
            if not proxy:
                entry["max_token_set_balanced"] = max(value["max_token_set_balanced"]
                                                       for value in present)
            entry["passed"] = entry["max_ratio"] < rules["ratio"] and not violations
            family_pass[family] &= entry["passed"]
            summary[family] = entry
        pages = cell["groups"].get("train_pages")
        if pages:
            summary["train_pages_containment_approx"] = pages["containment"]["hits"]
        val_train = cell["groups"].get("val_train_line")
        if val_train:
            summary["val_train"] = {"max_ratio": val_train["max_ratio"],
                                    "ratio_hits": val_train["ratio_hits"],
                                    "containment_hits": val_train["containment"]["hits"]}
        sets[name] = summary
    return {"passed": all(family_pass.values()), "families_passed": family_pass,
            "sample_per_set": result["sample_per_set"],
            "partial_limit_per_set": result["partial_limit_per_set"], "seed": result["seed"],
            "units": result["units"], "sets": sets}


def command_verify(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {"plan": "ke_hoach_v2 4.1-4.7; independent G1 verification"}
    report["splits"] = check_splits()
    report["recipes"] = check_recipes()
    report["files"] = check_files()
    gate0 = json.loads(args.gate0.read_text(encoding="utf-8"))
    report["gate0_recheck"] = {"passed": gate0["passed"], "summary": gate0["summary"]["all"],
                               "pixel_hashes": gate0["pixel_hashes"],
                               "docker_image_id": gate0["environment"]["docker_image_id"],
                               "durations": gate0["durations"]}
    ids = args.determinism_ids.read_text(encoding="utf-8").split()
    determinism = compare_rerun(args.determinism_dir, args.pairs_dir, ids)
    determinism["passed"] = determinism.pop("identical")
    determinism["command"] = ("datagen_v2 generate --extract_dir /data/v2/base_decontam "
                              "--pdf_dir /data --ids <determinism_ids.txt> --workers 12")
    report["determinism_generate"] = determinism
    report["determinism_ocr_mix"] = compare_files(args.mix_dir, DATA_V2, MIX_FILES)
    report["ligatures"] = check_ligatures()
    if args.decontam.exists():
        detail = json.loads(args.decontam.read_text(encoding="utf-8"))
    else:
        detail = check_decontam(args.sample, args.partial_limit, args.seed)
        write_json(args.decontam, detail)
    report["decontam"] = summarize_decontam(detail)
    report["decontam"]["detail"] = {"path": str(args.decontam).replace(str(DATA_ROOT),
                                                                       "FIN_OCRFIX_DATA"),
                                    "sha256": file_sha256(args.decontam)}
    if args.grammar.exists():
        grammar = json.loads(args.grammar.read_text(encoding="utf-8"))
    else:
        grammar = check_grammar_units()
        write_json(args.grammar, grammar)
    report["grammar_units"] = {
        "passed": not any(cell["flagged_records"] for cell in grammar.values()),
        "scope": "grammar_train.jsonl and grammar_train_llm.jsonl rows built from train reports "
                 "(origin synthetic_*), source and target, against every target of plan 4.4",
        "languages": {lang: {key: value for key, value in cell.items() if key != "examples"}
                      for lang, cell in grammar.items()}}
    report["passed"] = all(value.get("passed") for value in report.values()
                           if isinstance(value, dict) and "passed" in value)
    write_json(args.out, report)
    print(json.dumps({key: value.get("passed") for key, value in report.items()
                      if isinstance(value, dict)}, ensure_ascii=False), flush=True)
    return 0

# Dòng lệnh.

def command_determinism_ids(args: argparse.Namespace) -> int:
    ids = determinism_ids((row["base_id"] for row in kept_base_lines(args.base_dir)), args.count,
                          args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(ids) + "\n")
    print(f"[qa] {len(ids)} id -> {args.out}", flush=True)
    return 0


def command_qa_sample(args: argparse.Namespace) -> int:
    rows = qa_sample(kept_base_lines(args.base_dir), val_base_lines(), args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(sample_fields(row), ensure_ascii=False) + "\n")
    print(f"[qa] {len(rows)} dòng -> {args.out}", flush=True)
    return 0


def command_qa_render(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.sample)
    results = render_sample(rows, args.pdf_dir, args.out_dir, args.dpi)
    with open(args.out_dir / "render.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[qa] {len(results)} ảnh -> {args.out_dir}", flush=True)
    return 0


def command_qa_record(args: argparse.Namespace) -> int:
    reader = json.loads(args.reader.read_text(encoding="utf-8"))
    report, spot = qa_record(read_jsonl(args.sample), read_jsonl(args.render),
                             reader.pop("verdicts"), reader, args.seed)
    write_json(args.out, report)
    write_spotcheck(args.spotcheck, spot)
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    ids = sub.add_parser("determinism-ids", help="Chọn dòng gốc để chạy lại generate.")
    ids.add_argument("--base_dir", type=Path, default=BASE_DIR)
    ids.add_argument("--count", type=int, default=200)
    ids.add_argument("--seed", type=int, default=SEED)
    ids.add_argument("--out", type=Path, default=QA_DIR / "determinism_ids.txt")
    sample = sub.add_parser("qa-sample", help="Chọn 100 dòng train/val cho QA.")
    sample.add_argument("--base_dir", type=Path, default=BASE_DIR)
    sample.add_argument("--seed", type=int, default=SEED)
    sample.add_argument("--out", type=Path, default=QA_DIR / "trainval_sample.jsonl")
    render = sub.add_parser("qa-render", help="(Container) ảnh sạch và tờ đọc của mẫu QA.")
    render.add_argument("--sample", type=Path, default=QA_DIR / "trainval_sample.jsonl")
    render.add_argument("--pdf_dir", type=Path, default=DATA_ROOT)
    render.add_argument("--out_dir", type=Path, default=QA_DIR / "trainval")
    render.add_argument("--dpi", type=int, default=200)
    verify = sub.add_parser("verify", help="Ghi data/v2/qa_verify.json.")
    verify.add_argument("--gate0", type=Path, default=QA_DIR / "gate0_recheck" / "gate0_report.json")
    verify.add_argument("--determinism_ids", type=Path, default=QA_DIR / "determinism_ids.txt")
    verify.add_argument("--determinism_dir", type=Path, default=QA_DIR / "determinism")
    verify.add_argument("--pairs_dir", type=Path, default=PAIRS_DIR)
    verify.add_argument("--mix_dir", type=Path, default=QA_DIR / "mix_rerun")
    verify.add_argument("--decontam", type=Path, default=QA_DIR / "decontam_check.json")
    verify.add_argument("--grammar", type=Path, default=QA_DIR / "grammar_leak_check.json")
    verify.add_argument("--sample", type=int, default=100)
    verify.add_argument("--partial_limit", type=int, default=60)
    verify.add_argument("--seed", type=int, default=SEED)
    verify.add_argument("--out", type=Path, default=DATA_V2 / "qa_verify.json")
    record = sub.add_parser("qa-record", help="Ghi data/v2/qa_trainval.json.")
    record.add_argument("--sample", type=Path, default=QA_DIR / "trainval_sample.jsonl")
    record.add_argument("--render", type=Path, default=QA_DIR / "trainval" / "render.jsonl")
    record.add_argument("--reader", type=Path, default=QA_DIR / "trainval" / "reader_1.json")
    record.add_argument("--seed", type=int, default=SEED)
    record.add_argument("--out", type=Path, default=DATA_V2 / "qa_trainval.json")
    record.add_argument("--spotcheck", type=Path,
                        default=DATA_V2 / "spotcheck" / "qa_trainval.csv")
    return parser.parse_args(argv)


COMMANDS = {"determinism-ids": command_determinism_ids, "qa-sample": command_qa_sample,
            "qa-render": command_qa_render, "qa-record": command_qa_record,
            "verify": command_verify}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
