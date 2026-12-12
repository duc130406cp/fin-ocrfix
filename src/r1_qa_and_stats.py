#!/usr/bin/env python3
"""R1 · Thống kê mô tả dữ liệu (data.tex) và quy trình QA/gắn nhãn chéo 100 dòng (B2, B4).

Cung cấp 4 lệnh con:
  1. stats        Xuất bảng thống kê mô tả dữ liệu từ data/*.jsonl (JSON + Markdown).
  2. export-qa    Lấy mẫu phân tầng 100 dòng test (seed 42), chia phiếu chấm chéo cho 5 thành viên
                  (mỗi dòng 2 người gắn độc lập) kèm HTML viewer đối chiếu ảnh crop.
  3. aggregate-qa Tổng hợp 5 phiếu chấm, tính tỷ lệ loại (cảnh báo >10% theo B2), độ đồng thuận
                  (exact match, Jaccard, Cohen's kappa) và xuất bảng đối soát bất đồng.
  4. apply-labels Cập nhật duy nhất trường error_types vào vi_test.jsonl / en_test.jsonl sau khi
                  nhóm đã thống nhất nhãn; giữ nguyên 100% id, source, target.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import metrics  # noqa: E402

ANNOTATORS: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5")
VALID_LABELS: tuple[str, ...] = metrics.ERROR_LABELS
VALID_LABEL_SET = set(VALID_LABELS)
SHEET_COLUMNS: tuple[str, ...] = (
    "id",
    "lang",
    "noise",
    "doc_id",
    "page",
    "has_number",
    "clean_image",
    "ocr_image",
    "source",
    "target",
    "text_matches_image",
    "crop_ok",
    "reject",
    "error_types",
    "note",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, raw in enumerate(stream, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Lỗi JSON ở {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(content, encoding="utf-8")


def base_id_of(record_id: str) -> str:
    for suffix in ("_light", "_heavy"):
        if record_id.endswith(suffix):
            return record_id[: -len(suffix)]
    return record_id


def parse_bool_cell(value: str, field_name: str, row_id: str) -> bool:
    cleaned = value.strip().lower()
    if cleaned in {"1", "true", "yes", "y", "có", "co", "x"}:
        return True
    if cleaned in {"0", "false", "no", "n", "không", "khong", ""}:
        return False
    raise ValueError(f"Giá trị boolean không hợp lệ ở {row_id}.{field_name}: {value!r}")


def parse_error_labels(value: str, row_id: str) -> tuple[str, ...]:
    cleaned = value.strip()
    if not cleaned:
        return ()
    tokens = [tok.strip().upper() for tok in cleaned.replace(";", ",").replace("|", ",").split(",")]
    tokens = [tok for tok in tokens if tok]
    unknown = [tok for tok in tokens if tok not in VALID_LABEL_SET]
    if unknown:
        raise ValueError(
            f"Nhãn lỗi không hợp lệ ở {row_id}: {unknown}. Chỉ chấp nhận {list(VALID_LABELS)}."
        )
    # Chuẩn hoá thứ tự theo B4/C5 và loại trùng.
    seen = set(tokens)
    return tuple(label for label in VALID_LABELS if label in seen)


def cohen_kappa(y1: list[bool], y2: list[bool]) -> float | None:
    """Tính Cohen's kappa nhị phân; trả về None nếu phương sai kỳ vọng bằng 0."""
    if len(y1) != len(y2) or not y1:
        return None
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    p1_true = sum(y1) / n
    p2_true = sum(y2) / n
    pe = p1_true * p2_true + (1.0 - p1_true) * (1.0 - p2_true)
    if math.isclose(1.0 - pe, 0.0, abs_tol=1e-12):
        return None
    return (po - pe) / (1.0 - pe)


# ==============================================================================
# 1. Thống kê mô tả dữ liệu (stats)
# ==============================================================================


def _fmt_pct(value: float | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    return f"{value * 100:.2f}%"


def compute_dataset_stats(data_dir: Path, terms_path: Path | None = None) -> dict[str, Any]:
    terms_by_lang: dict[str, list[metrics.Term]] = {"vi": [], "en": []}
    if terms_path is not None and terms_path.exists():
        loaded = metrics.load_terms(terms_path)
        for lang_key, term_list in loaded.items():
            terms_by_lang[lang_key] = term_list

    company_by_doc: dict[str, str] = {}
    sources_path = data_dir / "sources.csv"
    if sources_path.exists():
        with sources_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                company_by_doc[row["doc_id"]] = row["company"]

    split_summaries: list[dict[str, Any]] = []
    company_rows: dict[str, dict[str, Any]] = {}

    for lang in ("vi", "en"):
        for split in ("dev", "test"):
            path = data_dir / f"{lang}_{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")
            records = read_jsonl(path)
            by_noise: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in records:
                by_noise[str(rec["noise"])].append(rec)
                doc_id = str(rec["doc_id"])
                ticker = doc_id.split("_")[0]
                entry = company_rows.setdefault(
                    ticker,
                    {
                        "ticker": ticker,
                        "company": company_by_doc.get(doc_id, ticker),
                        "vi_dev": 0,
                        "vi_test": 0,
                        "en_dev": 0,
                        "en_test": 0,
                    },
                )
                entry[f"{lang}_{split}"] += 1

            for noise in ("light", "heavy"):
                group = by_noise.get(noise, [])
                if not group:
                    continue
                sources = [str(r["source"]) for r in group]
                targets = [str(r["target"]) for r in group]
                n = len(group)
                n_num = sum(bool(r["has_number"]) for r in group)
                n_empty = sum(not metrics.normalize_text(s) for s in sources)
                n_unchanged = sum(
                    metrics.normalize_text(s) == metrics.normalize_text(t)
                    for s, t in zip(sources, targets)
                )
                n_labeled = sum(bool(r.get("error_types")) for r in group)
                avg_words = sum(len(metrics.normalize_text(t).split()) for t in targets) / n
                avg_chars = sum(len(metrics.normalize_text(t)) for t in targets) / n

                ocr_cer = metrics.corpus_cer(sources, targets)
                ocr_wer = metrics.corpus_wer(sources, targets)
                diac_rate: float | None = None
                if lang == "vi":
                    d_res = metrics.diacritic_error_rate(sources, targets)
                    d_rate = float(d_res["rate"])
                    diac_rate = None if math.isnan(d_rate) else d_rate

                term_occ = 0
                lines_with_terms = 0
                lang_terms = terms_by_lang.get(lang, [])
                if lang_terms:
                    for tgt in targets:
                        found = metrics.find_terms(tgt, lang_terms)
                        if found:
                            lines_with_terms += 1
                            term_occ += sum(found.values())

                split_summaries.append(
                    {
                        "lang": lang,
                        "split": split,
                        "noise": noise,
                        "n_records": n,
                        "n_docs": len({r["doc_id"] for r in group}),
                        "n_has_number": n_num,
                        "has_number_rate": round(n_num / n, 6),
                        "n_unchanged": n_unchanged,
                        "unchanged_rate": round(n_unchanged / n, 6),
                        "n_empty": n_empty,
                        "empty_rate": round(n_empty / n, 6),
                        "n_labeled": n_labeled,
                        "avg_target_words": round(avg_words, 2),
                        "avg_target_chars": round(avg_chars, 2),
                        "n_term_occurrences": term_occ,
                        "n_lines_with_terms": lines_with_terms,
                        "ocr_cer": round(ocr_cer, 6),
                        "ocr_wer": round(ocr_wer, 6),
                        "ocr_diacritic_error_rate": (
                            None if diac_rate is None else round(diac_rate, 6)
                        ),
                    }
                )

    # CER OCR thô theo từng doanh nghiệp trên tập test (light/heavy)
    for lang in ("vi", "en"):
        test_records = read_jsonl(data_dir / f"{lang}_test.jsonl")
        grouped_doc: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for rec in test_records:
            ticker = str(rec["doc_id"]).split("_")[0]
            grouped_doc[(ticker, str(rec["noise"]))].append(rec)
        for (ticker, noise), grp in grouped_doc.items():
            cer = metrics.corpus_cer(
                [str(r["source"]) for r in grp], [str(r["target"]) for r in grp]
            )
            company_rows[ticker][f"{lang}_test_{noise}_cer"] = round(cer, 6)

    companies_sorted = []
    for ticker in sorted(company_rows):
        item = company_rows[ticker]
        item["total_records"] = (
            item["vi_dev"] + item["vi_test"] + item["en_dev"] + item["en_test"]
        )
        companies_sorted.append(item)

    return {
        "total_records": sum(row["n_records"] for row in split_summaries),
        "total_base_lines": sum(row["n_records"] for row in split_summaries) // 2,
        "companies_count": len(companies_sorted),
        "splits": split_summaries,
        "by_company": companies_sorted,
    }


def render_stats_markdown(stats: dict[str, Any]) -> str:
    lines = [
        "# R1 · Thống kê mô tả bộ dữ liệu chính thức",
        "",
        (
            f"Tổng cộng **{stats['total_base_lines']:,} dòng gốc** "
            f"(**{stats['total_records']:,} bản ghi** gồm `light` và `heavy`) "
            f"từ **{stats['companies_count']} doanh nghiệp** niêm yết năm 2024 (VI + EN)."
        ),
        "",
        "## 1. Thống kê theo tập, ngôn ngữ và mức nhiễu",
        "",
        "| Ngôn ngữ | Tập | Nhiễu | Số dòng | Có số | Khớp target | Rỗng | Từ TB | Ký tự TB | Thuật ngữ (lượt) | CER OCR | WER OCR | Lỗi dấu OCR |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats["splits"]:
        lines.append(
            f"| {s['lang'].upper()} | `{s['split']}` | `{s['noise']}` | {s['n_records']} | "
            f"{s['n_has_number']} ({_fmt_pct(s['has_number_rate'])}) | "
            f"{s['n_unchanged']} ({_fmt_pct(s['unchanged_rate'])}) | "
            f"{s['n_empty']} | {s['avg_target_words']:.1f} | {s['avg_target_chars']:.1f} | "
            f"{s['n_term_occurrences']} | {_fmt_pct(s['ocr_cer'])} | {_fmt_pct(s['ocr_wer'])} | "
            f"{_fmt_pct(s['ocr_diacritic_error_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Phân bố và CER OCR thô theo 10 doanh nghiệp (tập test)",
            "",
            "| Mã | Doanh nghiệp | VI dev | VI test | EN dev | EN test | Tổng | VI light CER | VI heavy CER | EN light CER | EN heavy CER |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in stats["by_company"]:
        lines.append(
            f"| **{c['ticker']}** | {c['company']} | {c['vi_dev']} | {c['vi_test']} | "
            f"{c['en_dev']} | {c['en_test']} | {c['total_records']} | "
            f"{_fmt_pct(c.get('vi_test_light_cer'))} | {_fmt_pct(c.get('vi_test_heavy_cer'))} | "
            f"{_fmt_pct(c.get('en_test_light_cer'))} | {_fmt_pct(c.get('en_test_heavy_cer'))} |"
        )
    lines.append("")
    return "\n".join(lines)


# ==============================================================================
# 2. Xuất gói kiểm tra chất lượng & gắn nhãn chéo 100 dòng (export-qa)
# ==============================================================================


def select_qa_sample(
    vi_test: list[dict[str, Any]],
    en_test: list[dict[str, Any]],
    vi_count: int = 60,
    en_count: int = 40,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Lấy mẫu phân tầng theo (ngôn ngữ, doanh nghiệp, mức nhiễu), không lặp dòng gốc."""
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []

    for lang, records, quota in (("vi", vi_test, vi_count), ("en", en_test, en_count)):
        if quota == 0:
            continue
        by_doc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: {"light": [], "heavy": []}
        )
        for rec in sorted(records, key=lambda r: str(r["id"])):
            by_doc[str(rec["doc_id"])][str(rec["noise"])].append(rec)

        docs = sorted(by_doc)
        if not docs:
            raise ValueError(f"Không có bản ghi nào trong {lang}_test.")

        # Phân bổ đều quota cho các doanh nghiệp, chia đôi light/heavy.
        base_per_doc, extra_docs = divmod(quota, len(docs))
        used_base_ids: set[str] = set()
        lang_picked: list[dict[str, Any]] = []

        for idx, doc_id in enumerate(docs):
            doc_quota = base_per_doc + (1 if idx < extra_docs else 0)
            heavy_quota = doc_quota // 2 + (doc_quota % 2 if idx % 2 == 1 else 0)
            light_quota = doc_quota - heavy_quota

            # Ưu tiên chọn các base_id riêng biệt giữa light và heavy để tối đa độ phủ ảnh.
            for noise, n_need in (("heavy", heavy_quota), ("light", light_quota)):
                pool = [
                    r for r in by_doc[doc_id][noise] if base_id_of(str(r["id"])) not in used_base_ids
                ]
                if len(pool) < n_need:
                    pool = list(by_doc[doc_id][noise])
                if len(pool) < n_need:
                    raise ValueError(f"{doc_id} ({noise}): cần {n_need}, chỉ có {len(pool)}")
                # Ưu tiên giữ tỷ lệ dòng có số tương tự tập gốc.
                numeric = [r for r in pool if r.get("has_number")]
                non_num = [r for r in pool if not r.get("has_number")]
                want_num = min(len(numeric), round(n_need * (len(numeric) / len(pool))))
                want_non = n_need - want_num
                if want_non > len(non_num):
                    want_non = len(non_num)
                    want_num = n_need - want_non
                chosen = rng.sample(numeric, want_num) + rng.sample(non_num, want_non)
                for r in chosen:
                    used_base_ids.add(base_id_of(str(r["id"])))
                    lang_picked.append(r)

        selected.extend(lang_picked)

    rng.shuffle(selected)
    return selected


def assign_double_annotators(
    records: list[dict[str, Any]], annotators: tuple[str, ...] = ANNOTATORS
) -> list[tuple[dict[str, Any], str, str]]:
    """Chia mỗi dòng cho 2 thành viên độc lập theo lịch vòng cân bằng."""
    k = len(annotators)
    if k < 2:
        raise ValueError("Cần ít nhất 2 thành viên để gắn nhãn chéo.")
    pairs = [(annotators[i], annotators[(i + 1) % k]) for i in range(k)]
    assigned: list[tuple[dict[str, Any], str, str]] = []
    for idx, rec in enumerate(records):
        ann_a, ann_b = pairs[idx % len(pairs)]
        assigned.append((rec, ann_a, ann_b))
    return assigned


def render_qa_viewer_html(master_rows: list[dict[str, Any]]) -> str:
    options = "\n".join(
        f'<option value="{a}">{a}</option>' for a in ANNOTATORS
    )
    cards = []
    for idx, row in enumerate(master_rows, 1):
        rid = html.escape(str(row["id"]))
        src = html.escape(str(row["source"]))
        tgt = html.escape(str(row["target"]))
        clean_img = html.escape(f"../{row['clean_image']}") if row["clean_image"] else ""
        ocr_img = html.escape(f"../{row['ocr_image']}") if row["ocr_image"] else ""
        a1 = html.escape(str(row["annotator_a"]))
        a2 = html.escape(str(row["annotator_b"]))
        meta = (
            f"#{idx} · {rid} · {row['doc_id']} p.{row['page']} · "
            f"{row['lang'].upper()} / {row['noise']} · has_number={row['has_number']} · "
            f"Chấm: {a1}, {a2}"
        )
        cards.append(
            f'<div class="card" data-a="{a1}" data-b="{a2}" data-lang="{row["lang"]}">\n'
            f'  <div class="meta">{html.escape(meta)}</div>\n'
            f'  <div class="imgs">\n'
            f'    <div><small>Ảnh sạch (300 DPI)</small><br><img src="{clean_img}" loading="lazy"></div>\n'
            f'    <div><small>Ảnh OCR ({row["noise"]})</small><br><img src="{ocr_img}" loading="lazy"></div>\n'
            f'  </div>\n'
            f'  <div class="txt"><b>Target (PDF):</b> <code>{tgt}</code></div>\n'
            f'  <div class="txt"><b>Source (OCR):</b> <code>{src}</code></div>\n'
            f'</div>'
        )
    cards_html = "\n".join(cards)
    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>fin-ocrfix · QA 100 dòng (B2/B4)</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 16px; background: #f7f7f8; color: #111; }}
  .bar {{ position: sticky; top: 0; background: #fff; padding: 10px 14px; border: 1px solid #ddd; border-radius: 8px; margin-bottom: 14px; display: flex; gap: 16px; align-items: center; }}
  .card {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin-bottom: 12px; }}
  .meta {{ font-size: 13px; color: #444; margin-bottom: 8px; font-weight: 600; }}
  .imgs {{ display: flex; flex-direction: column; gap: 6px; margin-bottom: 8px; }}
  .imgs img {{ max-width: 100%; border: 1px solid #ccc; background: #fff; padding: 2px; }}
  .txt {{ margin: 4px 0; font-size: 14px; line-height: 1.5; }}
  code {{ background: #f1f3f5; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<div class="bar">
  <strong>QA 100 dòng (B2/B4)</strong>
  <label>Thành viên:
    <select id="member" onchange="filterCards()">
      <option value="ALL">Tất cả (100 dòng)</option>
      {options}
    </select>
  </label>
  <label>Ngôn ngữ:
    <select id="lang" onchange="filterCards()">
      <option value="ALL">VI + EN</option>
      <option value="vi">VI</option>
      <option value="en">EN</option>
    </select>
  </label>
  <span id="count"></span>
</div>
{cards_html}
<script>
function filterCards() {{
  const m = document.getElementById('member').value;
  const l = document.getElementById('lang').value;
  let shown = 0;
  for (const el of document.querySelectorAll('.card')) {{
    const okM = (m === 'ALL') || (el.dataset.a === m) || (el.dataset.b === m);
    const okL = (l === 'ALL') || (el.dataset.lang === l);
    el.style.display = (okM && okL) ? '' : 'none';
    if (okM && okL) shown++;
  }}
  document.getElementById('count').textContent = 'Đang hiện: ' + shown + ' dòng';
}}
filterCards();
</script>
</body>
</html>
"""


def export_qa_package(
    data_dir: Path,
    out_dir: Path,
    vi_count: int = 60,
    en_count: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    vi_test = read_jsonl(data_dir / "vi_test.jsonl")
    en_test = read_jsonl(data_dir / "en_test.jsonl")
    manifest_map: dict[str, dict[str, Any]] = {}
    manifest_path = data_dir / "line_manifest.jsonl"
    if manifest_path.exists():
        for item in read_jsonl(manifest_path):
            manifest_map[str(item["id"])] = item

    sample = select_qa_sample(vi_test, en_test, vi_count=vi_count, en_count=en_count, seed=seed)
    assigned = assign_double_annotators(sample)

    out_dir.mkdir(parents=True, exist_ok=True)
    master_rows: list[dict[str, Any]] = []
    sheets: dict[str, list[dict[str, Any]]] = {ann: [] for ann in ANNOTATORS}

    for rec, ann_a, ann_b in assigned:
        m = manifest_map.get(str(rec["id"]), {})
        clean_img = str(m.get("clean_image", ""))
        ocr_img = str(m.get("ocr_image", ""))
        master_rows.append(
            {
                "id": rec["id"],
                "lang": rec["lang"],
                "noise": rec["noise"],
                "doc_id": rec["doc_id"],
                "page": rec["page"],
                "has_number": rec["has_number"],
                "clean_image": clean_img,
                "ocr_image": ocr_img,
                "source": rec["source"],
                "target": rec["target"],
                "annotator_a": ann_a,
                "annotator_b": ann_b,
            }
        )
        sheet_row = {
            "id": rec["id"],
            "lang": rec["lang"],
            "noise": rec["noise"],
            "doc_id": rec["doc_id"],
            "page": rec["page"],
            "has_number": rec["has_number"],
            "clean_image": clean_img,
            "ocr_image": ocr_img,
            "source": rec["source"],
            "target": rec["target"],
            "text_matches_image": "",
            "crop_ok": "",
            "reject": "",
            "error_types": "",
            "note": "",
        }
        sheets[ann_a].append(sheet_row)
        sheets[ann_b].append(sheet_row)

    master_cols = [
        "id",
        "lang",
        "noise",
        "doc_id",
        "page",
        "has_number",
        "clean_image",
        "ocr_image",
        "source",
        "target",
        "annotator_a",
        "annotator_b",
    ]
    with (out_dir / "qa_master_100.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=master_cols)
        writer.writeheader()
        writer.writerows(master_rows)

    for ann, rows in sheets.items():
        with (out_dir / f"sheet_{ann}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(SHEET_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)

    (out_dir / "viewer.html").write_text(render_qa_viewer_html(master_rows), encoding="utf-8")

    readme_text = "\n".join(
        [
            "# Gói kiểm tra chất lượng & gắn nhãn chéo 100 dòng (B2 & B4)",
            "",
            f"- Tổng số dòng mẫu: **{len(master_rows)} dòng** (`{vi_count}` VI + `{en_count}` EN, seed `{seed}`, phân tầng đều 10 doanh nghiệp × 2 mức nhiễu).",
            "- Cơ chế gắn chéo: **5 thành viên** (`R1`–`R5`), mỗi thành viên chấm **40 dòng** (20 dòng chính + 20 dòng chéo) để mỗi dòng có đúng **2 người gắn độc lập**.",
            "- Mở `viewer.html` bằng trình duyệt (khi có thư mục `data/lines/r1/` cục bộ) và chọn vai trò của mình để xem trực tiếp ảnh sạch + ảnh OCR song song với `target` và `source`.",
            "",
            "## Hướng dẫn điền phiếu `sheet_R*.csv`",
            "",
            "1. `text_matches_image`: điền `1` nếu `target` khớp nguyên văn ảnh sạch, `0` nếu lớp text PDF bị lỗi font/mất dấu/sai thứ tự.",
            "2. `crop_ok`: điền `1` nếu ảnh cắt đúng 1 dòng (không mất chữ, không dính dòng khác), `0` nếu cắt hỏng.",
            "3. `reject`: điền `1` nếu dòng cần loại (khi `text_matches_image=0` hoặc `crop_ok=0`), ngược lại `0`.",
            "4. `error_types`: điền các mã lỗi OCR xuất hiện ở `source` so với `target`, cách nhau bằng dấu phẩy (để trống nếu `source == target` hoặc không có lỗi):",
            "   - `DAU`: sai/mất dấu thanh, dấu phụ (tiếng Việt)",
            "   - `KT`: nhầm ký tự chữ (`rn↔m`, `cl↔d`, ...)",
            "   - `SO`: sai ký tự trong số, dấu phân cách hoặc đơn vị (`0↔O`, `1↔l`, ...)",
            "   - `TACH`: tách hoặc gộp sai từ, mất/thừa khoảng trắng",
            "   - `MAT`: mất hoặc thừa ký tự, từ",
            "5. `note`: ghi chú ngắn nếu cần (không sửa trực tiếp cột `source` hoặc `target`).",
            "",
            "## Tổng hợp & cập nhật nhãn (R1)",
            "",
            "```bash",
            "python src/r1_qa_and_stats.py aggregate-qa --qa_dir data/qa",
            "# Sau khi nhóm chốt các dòng bất đồng trong data/qa/adjudication.csv:",
            "python src/r1_qa_and_stats.py apply-labels --labels data/qa/adjudication.csv --data_dir data",
            "```",
            "",
        ]
    )
    (out_dir / "README.md").write_text(readme_text, encoding="utf-8")

    return {
        "total_lines": len(master_rows),
        "by_lang": dict(Counter(r["lang"] for r in master_rows)),
        "by_noise": dict(Counter(r["noise"] for r in master_rows)),
        "per_annotator": {ann: len(rows) for ann, rows in sheets.items()},
    }


# ==============================================================================
# 3. Tổng hợp kết quả QA 2 người chấm (aggregate-qa)
# ==============================================================================


def aggregate_qa_sheets(qa_dir: Path, *, write_adjudication: bool = True) -> dict[str, Any]:
    master_path = qa_dir / "qa_master_100.csv"
    if not master_path.exists():
        raise FileNotFoundError(f"Thiếu file master: {master_path}")

    with master_path.open("r", encoding="utf-8-sig", newline="") as f:
        master_rows = list(csv.DictReader(f))

    by_annotator: dict[str, dict[str, dict[str, Any]]] = {}
    for ann in ANNOTATORS:
        sheet_path = qa_dir / f"sheet_{ann}.csv"
        if not sheet_path.exists():
            raise FileNotFoundError(f"Thiếu phiếu chấm của {ann}: {sheet_path}")
        ann_map: dict[str, dict[str, Any]] = {}
        with sheet_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                rid = row["id"].strip()
                if not rid:
                    continue
                reject = parse_bool_cell(row.get("reject", ""), "reject", rid)
                labels = parse_error_labels(row.get("error_types", ""), rid)
                ann_map[rid] = {
                    "text_matches_image": parse_bool_cell(
                        row.get("text_matches_image", "1"), "text_matches_image", rid
                    ),
                    "crop_ok": parse_bool_cell(row.get("crop_ok", "1"), "crop_ok", rid),
                    "reject": reject,
                    "error_types": labels,
                    "note": row.get("note", "").strip(),
                }
        by_annotator[ann] = ann_map

    reject_a: list[bool] = []
    reject_b: list[bool] = []
    labels_a: list[tuple[str, ...]] = []
    labels_b: list[tuple[str, ...]] = []
    adjudication_rows: list[dict[str, Any]] = []

    exact_label_matches = 0
    jaccards: list[float] = []

    for m in master_rows:
        rid = m["id"]
        ann_a, ann_b = m["annotator_a"], m["annotator_b"]
        if rid not in by_annotator[ann_a] or rid not in by_annotator[ann_b]:
            raise ValueError(f"Thiếu kết quả chấm cho dòng {rid} ({ann_a}, {ann_b}).")
        ra = by_annotator[ann_a][rid]
        rb = by_annotator[ann_b][rid]

        reject_a.append(ra["reject"])
        reject_b.append(rb["reject"])
        labels_a.append(ra["error_types"])
        labels_b.append(rb["error_types"])

        set_a, set_b = set(ra["error_types"]), set(rb["error_types"])
        if set_a == set_b:
            exact_label_matches += 1
        union = set_a | set_b
        jaccards.append(1.0 if not union else len(set_a & set_b) / len(union))

        disagree = (ra["reject"] != rb["reject"]) or (set_a != set_b)
        consensus_labels = ",".join(ra["error_types"]) if not disagree else ""
        consensus_reject = ("1" if ra["reject"] else "0") if not disagree else ""
        adjudication_rows.append(
            {
                "id": rid,
                "lang": m["lang"],
                "noise": m["noise"],
                "doc_id": m["doc_id"],
                "source": m["source"],
                "target": m["target"],
                "annotator_a": ann_a,
                "reject_a": int(ra["reject"]),
                "labels_a": ",".join(ra["error_types"]),
                "annotator_b": ann_b,
                "reject_b": int(rb["reject"]),
                "labels_b": ",".join(rb["error_types"]),
                "needs_adjudication": int(disagree),
                "reject": consensus_reject,
                "error_types": consensus_labels,
            }
        )

    n = len(master_rows)
    rejected_both = sum(a and b for a, b in zip(reject_a, reject_b))
    rejected_either = sum(a or b for a, b in zip(reject_a, reject_b))
    reject_agreement = sum(a == b for a, b in zip(reject_a, reject_b)) / n if n else 0.0

    per_label_kappa: dict[str, float | None] = {}
    per_label_agreement: dict[str, float] = {}
    for label in VALID_LABELS:
        ya = [label in s for s in labels_a]
        yb = [label in s for s in labels_b]
        per_label_agreement[label] = round(sum(a == b for a, b in zip(ya, yb)) / n, 4) if n else 0.0
        k_val = cohen_kappa(ya, yb)
        per_label_kappa[label] = None if k_val is None else round(k_val, 4)

    reject_kappa = cohen_kappa(reject_a, reject_b)
    summary = {
        "n_lines": n,
        "rejected_both": rejected_both,
        "rejected_either": rejected_either,
        "rejection_rate_both": round(rejected_both / n, 4) if n else 0.0,
        "rejection_rate_either": round(rejected_either / n, 4) if n else 0.0,
        "exceeds_10pct_threshold": (rejected_either / n) > 0.10 if n else False,
        "reject_agreement_rate": round(reject_agreement, 4),
        "reject_cohen_kappa": None if reject_kappa is None else round(reject_kappa, 4),
        "label_exact_match_rate": round(exact_label_matches / n, 4) if n else 0.0,
        "label_mean_jaccard": round(sum(jaccards) / n, 4) if n else 0.0,
        "per_label_agreement": per_label_agreement,
        "per_label_cohen_kappa": per_label_kappa,
        "needs_adjudication_count": sum(r["needs_adjudication"] for r in adjudication_rows),
    }

    (qa_dir / "qa_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if write_adjudication:
        adj_cols = list(adjudication_rows[0].keys()) if adjudication_rows else []
        with (qa_dir / "adjudication.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=adj_cols)
            writer.writeheader()
            writer.writerows(adjudication_rows)

    return summary


# ==============================================================================
# 4. Cập nhật trường error_types sau khi nhóm chốt nhãn (apply-labels)
# ==============================================================================


def apply_consensus_labels(labels_csv: Path, data_dir: Path) -> dict[str, int]:
    """Cập nhật duy nhất trường error_types trong vi_test.jsonl và en_test.jsonl."""
    label_map: dict[str, list[str]] = {}
    with labels_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rid = row["id"].strip()
            if not rid:
                continue
            if row.get("needs_adjudication", "").strip() == "1" and not row.get("error_types", "").strip() and row.get("reject", "").strip() == "":
                raise ValueError(f"Dòng {rid} vẫn chưa được chốt nhãn đồng thuận.")
            label_map[rid] = list(parse_error_labels(row.get("error_types", ""), rid))

    if not label_map:
        raise ValueError(f"Không có nhãn nào trong {labels_csv}.")

    updated_counts: dict[str, int] = {}
    matched_ids: set[str] = set()
    for fname in ("vi_test.jsonl", "en_test.jsonl"):
        path = data_dir / fname
        rows = read_jsonl(path)
        count = 0
        for row in rows:
            rid = str(row["id"])
            if rid in label_map:
                row["error_types"] = label_map[rid]
                matched_ids.add(rid)
                count += 1
        write_jsonl(path, rows)
        updated_counts[fname] = count

    unknown_ids = sorted(set(label_map) - matched_ids)
    if unknown_ids:
        raise ValueError(f"Các ID không tồn tại trong vi_test/en_test: {unknown_ids[:10]}")

    return updated_counts


# ==============================================================================
# CLI
# ==============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="Xuất bảng thống kê mô tả bộ dữ liệu.")
    p_stats.add_argument("--data_dir", type=Path, default=Path("data"))
    p_stats.add_argument("--terms", type=Path, default=Path("data/terms.csv"))
    p_stats.add_argument("--out_json", type=Path, default=Path("data/dataset_stats.json"))
    p_stats.add_argument("--out_md", type=Path, default=Path("docs/r1_data_stats.md"))

    p_exp = sub.add_parser("export-qa", help="Xuất gói chấm chéo 100 dòng cho 5 thành viên.")
    p_exp.add_argument("--data_dir", type=Path, default=Path("data"))
    p_exp.add_argument("--out_dir", type=Path, default=Path("data/qa"))
    p_exp.add_argument("--vi_count", type=int, default=60)
    p_exp.add_argument("--en_count", type=int, default=40)
    p_exp.add_argument("--seed", type=int, default=42)

    p_agg = sub.add_parser("aggregate-qa", help="Tổng hợp 5 phiếu chấm và tính độ đồng thuận.")
    p_agg.add_argument("--qa_dir", type=Path, default=Path("data/qa"))
    p_agg.add_argument("--summary_only", action="store_true", help="Giữ nguyên các quyết định đồng thuận đã chốt.")

    p_apply = sub.add_parser(
        "apply-labels", help="Cập nhật trường error_types vào vi_test/en_test sau khi chốt."
    )
    p_apply.add_argument("--labels", type=Path, required=True)
    p_apply.add_argument("--data_dir", type=Path, default=Path("data"))

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "stats":
        stats = compute_dataset_stats(args.data_dir, args.terms)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_stats_markdown(stats), encoding="utf-8")
        print(f"[R1][stats] Đã xuất {args.out_json} và {args.out_md}")
    elif args.command == "export-qa":
        info = export_qa_package(
            args.data_dir,
            args.out_dir,
            vi_count=args.vi_count,
            en_count=args.en_count,
            seed=args.seed,
        )
        print(f"[R1][export-qa] Đã xuất {info['total_lines']} dòng vào {args.out_dir}: {info}")
    elif args.command == "aggregate-qa":
        summary = aggregate_qa_sheets(args.qa_dir, write_adjudication=not args.summary_only)
        print(f"[R1][aggregate-qa] Tổng kết: {json.dumps(summary, ensure_ascii=False)}")
    elif args.command == "apply-labels":
        updated = apply_consensus_labels(args.labels, args.data_dir)
        print(f"[R1][apply-labels] Đã cập nhật error_types: {updated}")


if __name__ == "__main__":
    main()
