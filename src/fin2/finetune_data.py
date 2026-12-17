"""Fine-tune data for ByT5-base on real OCR errors: real pairs from train documents mixed with v2 data.

Pairs whose digits differ between source and target are dropped, real and v2 alike: the model cannot know a number the OCR
missed. Documents are split by a hash of doc_id: a few are held out to pick the checkpoint, the rest are trained on.
An equal number of v2 lines (Vietnamese and English) is mixed in so the model keeps what it learned.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261218
SELECTION_SHARE = 0.15
V2_SHARE = {"vi": 0.7, "en": 0.3}
V2_EVAL_SOURCES = ("sources_val.csv", "sources_valtrain.csv", "sources_testB.csv", "sources_testB_pool.csv",
                   "sources_scan.csv")
CONFUSABLE = {"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def touches_digit(chars: list[str], k: int, step: int) -> bool:
    n = k + step
    if 0 <= n < len(chars) and chars[n] in ".," and 0 <= n + step < len(chars):
        n += step
    return 0 <= n < len(chars) and chars[n].isdigit()


def digit_string(text: str) -> str:
    """Digits in reading order; O, o, l, I and | count as 0 or 1 only when they touch a digit (2O24, l.910)."""
    chars = list(text)
    mapped = [CONFUSABLE[ch] if ch in CONFUSABLE and (touches_digit(chars, k, -1) or touches_digit(chars, k, 1))
              else ch for k, ch in enumerate(chars)]
    return re.sub(r"\D", "", "".join(mapped))


def same_numbers(source: str, target: str) -> bool:
    """A pair asking the model to add or drop digits the OCR never read is unusable for training."""
    return digit_string(source) == digit_string(target)


def selection_document(doc_id: str) -> bool:
    digest = int(hashlib.sha256(f"{SEED}:{doc_id}".encode()).hexdigest()[:8], 16)
    return digest / 0xFFFFFFFF < SELECTION_SHARE


def eval_companies(data_v2: Path) -> set[str]:
    companies = set()
    for name in V2_EVAL_SOURCES:
        with (data_v2 / name).open(encoding="utf-8-sig", newline="") as handle:
            companies |= {row["ticker"] for row in csv.DictReader(handle)}
    for name in ("val_vi", "val_en", "grammar_val", "scan_eval_vi", "scan_app_vi"):
        companies |= {row["doc_id"].split("_")[0] for row in read_jsonl(data_v2 / f"{name}.jsonl")
                      if row.get("doc_id")}
    companies |= {row["id"].split("_")[2] for row in read_jsonl(data_v2 / "scan_app_vi.jsonl")}
    return companies


def build(pairs: list[dict], v2: dict[str, list[dict]], tickers: dict[str, str], blocked: set[str],
          v3_eval: set[str] = frozenset()) -> tuple[list[dict], list[dict], dict]:
    """blocked: companies of v2 evaluation files; v3_eval: companies of v3 heldout and test documents."""
    kept = [p for p in pairs if tickers[p["doc_id"]] not in blocked]
    if len(kept) != len(pairs):
        raise ValueError("cặp từ công ty thuộc tập đánh giá v2")
    mismatched = sum(not same_numbers(p["source"], p["target"]) for p in kept)
    kept = [p for p in kept if same_numbers(p["source"], p["target"])]
    selection = [p for p in kept if selection_document(p["doc_id"])]
    train = [p for p in kept if not selection_document(p["doc_id"])]
    held_out = v3_eval | {tickers[p["doc_id"]] for p in selection}
    rng = random.Random(SEED)
    excluded = Counter()
    v2_mismatched = 0
    mixed = [{"id": f"v3_{p['id']}", "lang": p["lang"], "source": p["source"], "target": p["target"]}
             for p in train]
    for lang, share in V2_SHARE.items():
        pool = []
        for r in v2[lang]:
            company = str(r.get("doc_id") or "").split("_")[0]
            if r.get("split") != "train":
                continue
            if company in held_out or company in blocked:
                excluded[company] += 1
                continue
            if not same_numbers(r["source"], r["target"]):
                v2_mismatched += 1
                continue
            pool.append(r)
        for row in rng.sample(pool, round(len(train) * share)):
            mixed.append({"id": f"v2_{row['id']}", "lang": lang, "source": row["source"], "target": row["target"]})
    rng.shuffle(mixed)
    val = [{"id": f"v3_{p['id']}", "lang": p["lang"], "source": p["source"], "target": p["target"]}
           for p in selection]
    stats = {"pairs": len(pairs), "dropped_number_mismatch": mismatched,
             "v2_dropped_number_mismatch": v2_mismatched, "train_documents": len({p["doc_id"] for p in train}),
             "selection_documents": sorted({p["doc_id"] for p in selection}),
             "train_real_pairs": len(train), "train_real_changed": sum(p["source"] != p["target"] for p in train),
             "selection_pairs": len(val), "selection_changed": sum(p["source"] != p["target"] for p in selection),
             "mix_rows": len(mixed), "mix_by_origin": dict(Counter(r["id"].split("_")[0] for r in mixed)),
             "mix_by_lang": dict(Counter(r["lang"] for r in mixed)),
             "v2_rows_excluded_by_company": dict(sorted(excluded.items()))}
    return mixed, val, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=ROOT / "data/v3/ocr_pairs/pairs.jsonl")
    parser.add_argument("--sources", type=Path, default=ROOT / "data/v3/sources_v3.csv")
    parser.add_argument("--data_v2", type=Path, default=ROOT / "data/v2")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "data/v3/finetune")
    parser.add_argument("--report", type=Path, default=ROOT / "results/v3/finetune_data.json")
    args = parser.parse_args(argv)
    with args.sources.open(encoding="utf-8-sig", newline="") as handle:
        sources = {r["doc_id"]: r for r in csv.DictReader(handle)}
    pairs = read_jsonl(args.pairs)
    if any(sources[p["doc_id"]]["split"] != "train" for p in pairs):
        raise SystemExit("cặp không thuộc split train")
    v2 = {lang: read_jsonl(args.data_v2 / f"train_ocr_mix_{lang}.jsonl") for lang in V2_SHARE}
    tickers = {doc: row["ticker"] for doc, row in sources.items()}
    v3_eval = {row["ticker"] for row in sources.values() if row["split"] in ("heldout", "test")}
    mixed, val, stats = build(pairs, v2, tickers, eval_companies(args.data_v2), v3_eval)
    stats["files"] = {"train_mix.jsonl": write_jsonl(args.out_dir / "train_mix.jsonl", mixed),
                      "selection_pairs.jsonl": write_jsonl(args.out_dir / "selection_pairs.jsonl", val)}
    stats["pairs_sha256"] = hashlib.sha256(args.pairs.read_bytes()).hexdigest()
    args.report.write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "files"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
