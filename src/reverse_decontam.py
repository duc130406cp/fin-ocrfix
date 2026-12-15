#!/usr/bin/env python3
"""v2 · Lọc ngược mục tạo sau khi khóa so với dữ liệu huấn luyện (giao thức mục 2, kế hoạch mục 4.4).

Mục được kiểm tra: câu nguồn và mọi đáp án của mọi ứng viên FinGram đã được chấp nhận ở bước kiểm
định (test và dev; tập cuối là tập con), và đích cuối của scan và scan mặc định ứng dụng. Mỗi mục
được so với đơn vị huấn luyện cùng ngôn ngữ bằng đúng các luật của decontam.py (import, không chép):
- theo dòng (decontam.line_rule_hits, mục là đích chuẩn): exact, digits, ratio, token_set, partial;
- theo nội dung chứa (decontam.window_specs, containment_regions): window8 với mục từ 8 từ,
  contained_short với mục 5–7 từ, trên văn bản nối liền của từng trang train.

Đơn vị huấn luyện của train và val-train:
- FIN_OCRFIX_DATA/v2/base_decontam/*.lines.jsonl: đích của mọi dòng được chọn (gate rỗng; theo dòng và
  nối theo trang hoặc nửa trang theo thứ tự file) và văn bản dòng lân cận được giữ làm ngữ cảnh;
- các file chế độ OCR trong data/v2/dataset_v2.lock.json ({train,valtrain}_ocr_mix_{vi,en}.jsonl):
  đích;
- FIN_OCRFIX_DATA/v2/grammar/grammar_train*.jsonl: nguồn và đích (mỗi chuỗi là một trang).
Mọi văn bản qua decontam.fold_ligatures như khi lọc xuôi.

Báo cáo data/v2/reverse_decontam.json liệt kê mục khớp (tập, id, trường, luật, nguồn đơn vị). Mục
khớp bị bỏ bằng lệnh có sẵn: fingram_build assemble --reverse_report và scan_set labels
--reverse_report, các lệnh này ghi số mục bị bỏ vào meta.

    python -X utf8 src/reverse_decontam.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decontam as dc  # noqa: E402
from v2paths import DATA_V2  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
LABELS = DATA_ROOT / "v2" / "labels"
REPORT = DATA_V2 / "reverse_decontam.json"
LANGS = ("vi", "en")
FINGRAM_SPLITS = ("test", "dev")
SCAN_FILES = {"scan_eval": ("scan_eval_vi.jsonl", "scan_eval_en.jsonl"),
              "scan_app": ("scan_app_vi.jsonl",)}
OCR_MIX = ("train_ocr_mix", "valtrain_ocr_mix")
LINE_RULES = ("exact", "digits", "ratio", "token_set", "partial")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


# Mục cần kiểm tra


def fingram_items(split: str, labels_dir: Path = LABELS) -> list[dict]:
    """Nguồn và đáp án cuối (đáp án của phân xử nếu có) của mọi ứng viên được chấp nhận."""
    candidates = read_jsonl(Path(labels_dir) / f"fingram_candidates_{split}.jsonl")
    decisions = {row["id"]: row
                 for row in read_jsonl(Path(labels_dir) / f"fingram_validated_{split}.jsonl")}
    items = []
    for candidate in candidates:
        decision = decisions.get(candidate["id"], {})
        if not decision.get("accepted"):
            continue
        references = decision.get("references") or [candidate["target"]]
        texts = {"source": candidate["source"]}
        texts.update({f"reference_{k}": ref for k, ref in enumerate(references)})
        for field, text in texts.items():
            items.append({"set": f"fingram_{split}", "id": candidate["id"],
                          "lang": candidate["lang"], "field": field, "text": text})
    return items


def scan_items(data_dir: Path = DATA_V2) -> list[dict]:
    items = []
    for name, files in SCAN_FILES.items():
        for file in files:
            for row in read_jsonl(Path(data_dir) / file):
                items.append({"set": name, "id": row["id"], "lang": row["lang"],
                              "field": "target", "text": row["target"]})
    return items


# Đơn vị huấn luyện


def base_units(base_dir: Path) -> Iterator[tuple[str, str, str, list[str]]]:
    """Duyệt dòng train và ngữ cảnh được giữ theo trang hoặc nửa trang, giữ thứ tự file."""
    for path in sorted(Path(base_dir).glob("*.lines.jsonl")):
        pages: dict[tuple, list[str]] = defaultdict(list)
        lang = None
        for row in read_jsonl(path):
            if row.get("gate") is not None:
                continue
            lang = row["lang"]
            pages[(row["doc_id"], row["page"], row.get("half"))].append(row["target"])
            for side in ("prev", "next"):
                context = row.get(side)
                if context and context.get("text"):
                    yield lang, f"{row['base_id']}:{side}", "base_context", [context["text"]]
        for key, lines in pages.items():
            yield lang, ":".join(str(part) for part in key), "base_page", lines


def mix_units(data_dir: Path = DATA_V2) -> Iterator[tuple[str, str, str, list[str]]]:
    for name in OCR_MIX:
        for lang in LANGS:
            for row in read_jsonl(Path(data_dir) / f"{name}_{lang}.jsonl"):
                yield lang, row["id"], name, [row["target"]]


def grammar_units(grammar_dir: Path) -> Iterator[tuple[str, str, str, list[str]]]:
    for path in sorted(Path(grammar_dir).glob("grammar_train*.jsonl")):
        for row in read_jsonl(path):
            for field in ("source", "target"):
                if row.get(field):
                    yield row["lang"], f"{row['id']}:{field}", path.stem, [row[field]]


def training_units(base_dir: Path, data_dir: Path, grammar_dir: Path
                   ) -> Iterator[tuple[str, str, str, list[str]]]:
    yield from base_units(base_dir)
    yield from mix_units(data_dir)
    yield from grammar_units(grammar_dir)


# So khớp


def find_matches(items: Sequence[Mapping[str, Any]],
                 units: Iterable[tuple[str, str, str, Sequence[str]]]) -> list[dict]:
    """Mục khớp ít nhất một đơn vị huấn luyện cùng ngôn ngữ, mỗi (tập, id, trường) một lần, kèm
    luật ưu tiên cao nhất (thứ tự decontam.RULES) và đơn vị khớp."""
    items = [{**item, "kind": "standard", "text": dc.fold_ligatures(item["text"])}
             for item in items]
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_lang[item["lang"]].append(item)
    groups = {lang: dc.group_targets(rows) for lang, rows in by_lang.items()}
    specs = {lang: dc.window_specs(group) for lang, group in groups.items()}
    member_of = {lang: {(item["set"], item["id"]): [] for item in rows}
                 for lang, rows in by_lang.items()}
    for lang, rows in by_lang.items():
        for item in rows:
            member_of[lang][(item["set"], item["id"])].append(item)

    best: dict[tuple[str, int], tuple[int, str, str, str]] = {}

    def record(lang: str, gid: int, rule: str, source: str, key: str) -> None:
        candidate = (dc.RULE_RANK[rule], rule, source, key)
        if (lang, gid) not in best or candidate < best[(lang, gid)]:
            best[(lang, gid)] = candidate

    line_texts: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for lang, key, source, lines in units:
        if lang not in groups:
            continue
        lines = [dc.fold_ligatures(line) for line in lines]
        for line in lines:
            line_texts[lang].setdefault(line, (source, key))
        page = dc.page_text(key, lang, source, {"page": 0, "lines": [{"text": t} for t in lines]})
        for _, _, rule, gid in dc.containment_regions(page, *specs[lang]):
            record(lang, gid, rule, source, key)
    for lang, texts in line_texts.items():
        ordered = list(texts)
        # Chạy lại trên các mục chưa khớp vì line_rule_hits chỉ giữ đích khớp nhất theo từng luật.
        remaining = list(groups[lang])
        while remaining:
            found: set[int] = set()
            for index, hits in enumerate(dc.line_rule_hits(ordered, remaining)):
                for rule, gid in hits.items():
                    if rule in LINE_RULES:
                        source, key = texts[ordered[index]]
                        record(lang, gid, rule, source, f"{key}: {ordered[index]}")
                        found.add(gid)
            remaining = [group for group in remaining if group.gid not in found]
            if not found:
                break

    matches = []
    for (lang, gid), (_, rule, source, unit) in sorted(best.items()):
        group = groups[lang][gid]
        for set_name, item_id in dict.fromkeys(group.members):
            for item in member_of[lang][(set_name, item_id)]:
                if dc.normalize(item["text"], digits=False) == group.exact:
                    matches.append({"set": set_name, "id": item_id, "lang": lang,
                                    "field": item["field"], "text": item["text"], "rule": rule,
                                    "unit_source": source, "unit": unit})
    matches.sort(key=lambda m: (m["set"], m["id"], m["field"]))
    return matches


def excluded_ids(report: Mapping[str, Any], set_names: Iterable[str]) -> dict[str, list[str]]:
    """id -> các luật khớp của mục thuộc set_names trong một báo cáo lọc ngược."""
    names = set(set_names)
    found: dict[str, list[str]] = defaultdict(list)
    for match in report.get("matches", []):
        if match["set"] in names and match["rule"] not in found[match["id"]]:
            found[match["id"]].append(match["rule"])
    return dict(found)


def load_report(path: Path) -> dict[str, Any]:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("version") != dc.VERSION or "matches" not in report:
        raise ValueError(f"{path} không phải báo cáo lọc ngược của {dc.VERSION}")
    return report


def build_report(items: Sequence[Mapping[str, Any]], matches: Sequence[Mapping[str, Any]],
                 inputs: Mapping[str, Any]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"items": 0, "fields": 0})
    seen: set[tuple[str, str]] = set()
    for item in items:
        counts[item["set"]]["fields"] += 1
        if (item["set"], item["id"]) not in seen:
            seen.add((item["set"], item["id"]))
            counts[item["set"]]["items"] += 1
    matched = {(m["set"], m["id"]) for m in matches}
    for name in counts:
        counts[name]["matched_items"] = sum(1 for s, _ in matched if s == name)
    return {
        "version": dc.VERSION,
        "rules": {"line": list(LINE_RULES), "containment": ["window8", "contained_short"],
                  "decontam": dc.rules_payload()},
        "inputs": dict(inputs),
        "checked": dict(sorted(counts.items())),
        "matches": list(matches),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_dir", type=Path, default=DATA_V2)
    parser.add_argument("--labels_dir", type=Path, default=LABELS)
    parser.add_argument("--base_dir", type=Path, default=DATA_ROOT / "v2" / "base_decontam")
    parser.add_argument("--grammar_dir", type=Path, default=DATA_ROOT / "v2" / "grammar")
    parser.add_argument("--out", type=Path, default=REPORT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    items = [item for split in FINGRAM_SPLITS for item in fingram_items(split, args.labels_dir)]
    items += scan_items(args.data_dir)
    units = list(training_units(args.base_dir, args.data_dir, args.grammar_dir))
    matches = find_matches(items, units)
    unit_counts: dict[str, int] = defaultdict(int)
    for _, _, source, _ in units:
        unit_counts[source] += 1
    inputs = {
        "fingram": {f"fingram_{name}_{split}.jsonl": dc.file_sha256(
            args.labels_dir / f"fingram_{name}_{split}.jsonl")
            for split in FINGRAM_SPLITS for name in ("candidates", "validated")},
        "scan": {file: dc.file_sha256(args.data_dir / file)
                 for files in SCAN_FILES.values() for file in files},
        "units": dict(sorted(unit_counts.items())),
    }
    report = build_report(items, matches, inputs)
    dc.write_json(args.out, report)
    print(json.dumps({"checked": report["checked"], "matches": len(matches)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
