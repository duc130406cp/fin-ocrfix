#!/usr/bin/env python3
"""v2 · Danh sách nguồn: bảng sở hữu, sources_*.csv theo tập, bốc thăm test-B có seed và kiểm hạn ngạch.

Theo kế hoạch v2 mục 4.1, 4.5 và giao thức mục 2. Đầu vào là kết quả thu thập nguồn G1a trong
FIN_OCRFIX_DATA/g1a (ownership.csv, ownership_extra.csv, sources_trainval.csv, sources_testb.csv,
sources_testb_extra.csv, sources_scan.csv, scan_documents.csv) và PDF trong FIN_OCRFIX_DATA/pdf.

Lệnh con:
- build: ghi data/v2/ownership.csv và data/v2/sources_{train,val,valtrain,testB_pool,scan}.csv;
  sha256 của mọi PDF được tính lại và phải khớp số ghi ở G1a. sources_valtrain.csv là PDF đầy đủ
  của 4 mã val (split val_train); khoảng trang BCTC của val trong cột fs_page_* bị loại khi dựng
  dòng gốc val-train. Cột filename tương đối với FIN_OCRFIX_DATA, nên
  build_dataset chạy với --pdf_dir trỏ tới FIN_OCRFIX_DATA.
- draw: bốc thăm test-B theo seed, kiểm hạn ngạch v1 trên khoảng trang BCTC bằng extract_candidates
  nguyên trạng cho val và các mã được rút, thay mã không đạt theo thủ tục dưới đây; ghi
  data/v2/testB_draw.json, data/v2/sources_testB.csv và data/v2/quota_check.csv. Chạy trong
  container datagen (PyMuPDF 1.28.0).

Thủ tục bốc thăm (cố định trước khi rút): mỗi mã có khóa xếp hạng sha256("<seed>:<lang>:<mã>").
VI: LPB (ngân hàng duy nhất) luôn được rút, cộng 7 mã phi ngân hàng có khóa nhỏ nhất. EN: liệt kê
theo thứ tự từ điển mọi tổ hợp 5 mã của pool có ít nhất một ngân hàng và tối đa hai công ty chứng
khoán, chọn tổ hợp thứ sha256("<seed>:en:subset") mod số tổ hợp. Thay thế: mã không đạt được thay
bằng mã chưa rút có khóa nhỏ nhất cùng tầng; hết tầng thì lấy mã chưa rút có khóa nhỏ nhất trong cả
pool mà vẫn giữ ràng buộc. Hạn ngạch tính sau khi bỏ đích trùng chính xác giữa các tài liệu cùng
ngôn ngữ trong cùng tập (cách tính bảo thủ: đích trùng không tính cho tài liệu nào).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from v2paths import DATA_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("FIN_OCRFIX_DATA", Path(__file__).resolve().parents[1] / "data/external"))
G1A = DATA_ROOT / "g1a"
SEED = 20261214

TEST_V1 = ("DHG", "FPT", "GMD", "HPG", "IMP", "PNJ", "REE", "SAB", "SSI", "VCB")
TRAIN = ("MBB", "TCB", "VPB", "HDB", "CTG", "SHB", "MSB", "HCM", "PVI", "BMI", "VHM", "VRE",
         "NLG", "MSN", "VNM", "STK", "GEX", "POW", "PET", "PVS", "DBD", "STG", "HAH", "VJC")
VAL = ("STB", "BVH", "KDC", "BMP")
SCAN = ("ACB", "EIB", "NVL", "PDR")
SCAN_APP = ("RAL", "KHG")

VI_STRATA = {
    "bank": ("LPB",),
    "non_bank": ("TRA", "PC1", "KDH", "DXG", "HPT", "BAF", "BSI", "LHG", "NBB", "HQC", "CTF"),
}
EN_STRATA = {
    "bank": ("VBB", "SSB"),
    "securities": ("VCI", "VDS", "DSE", "AGR"),
    "other": ("CTD", "VNG", "VCS"),
}
VI_DRAW = {"bank": 1, "non_bank": 7}
EN_DRAW = 5
EN_MIN_BANKS = 1
EN_MAX_SECURITIES = 2
DROPPED_BEFORE_DRAW = {
    "VTP": "phông chữ hỏng ở các trang tường thuật; mật độ dấu trên khoảng BCTC 143,5, dưới dải "
           "151,8–168,6 của pool",
}
TESTB_VI = tuple(t for members in VI_STRATA.values() for t in members)
TESTB_EN = tuple(t for members in EN_STRATA.values() for t in members)

QUOTA_VI_NUMERIC = 20
QUOTA_VI_TEXT = 80
QUOTA_EN = 50


@dataclass(frozen=True)
class Company:
    name: str
    sector: str
    auditor: str
    group: str = ""
    fiscal_year_end: str = "2024-12-31"


COMPANIES: dict[str, Company] = {
    "MBB": Company("Ngân hàng TMCP Quân đội", "bank", "KPMG"),
    "TCB": Company("Ngân hàng TMCP Kỹ thương Việt Nam", "bank", "EY"),
    "VPB": Company("Ngân hàng TMCP Việt Nam Thịnh Vượng", "bank", "EY"),
    "HDB": Company("Ngân hàng TMCP Phát triển Thành phố Hồ Chí Minh", "bank", "PwC"),
    "CTG": Company("Ngân hàng TMCP Công Thương Việt Nam", "bank", "Deloitte"),
    "SHB": Company("Ngân hàng TMCP Sài Gòn – Hà Nội", "bank", "Deloitte"),
    "MSB": Company("Ngân hàng TMCP Hàng Hải Việt Nam", "bank", ""),
    "HCM": Company("Công ty Cổ phần Chứng khoán Thành phố Hồ Chí Minh", "securities", "PwC"),
    "PVI": Company("Công ty Cổ phần PVI", "insurance", ""),
    "BMI": Company("Tổng Công ty Cổ phần Bảo Minh", "insurance", "KPMG"),
    "VHM": Company("Công ty Cổ phần Vinhomes", "real_estate", "EY", "Vingroup"),
    "VRE": Company("Công ty Cổ phần Vincom Retail", "real_estate", "Deloitte"),
    "NLG": Company("Công ty Cổ phần Đầu tư Nam Long", "real_estate", "EY",
                   fiscal_year_end="2023-12-31"),
    "MSN": Company("Công ty Cổ phần Tập đoàn Masan", "consumer", "KPMG"),
    "VNM": Company("Công ty Cổ phần Sữa Việt Nam", "consumer", "KPMG"),
    "STK": Company("Công ty Cổ phần Sợi Thế Kỷ", "industrials", "EY"),
    "GEX": Company("Công ty Cổ phần Tập đoàn GELEX", "industrials", "Deloitte"),
    "POW": Company("Tổng Công ty Điện lực Dầu khí Việt Nam – CTCP", "utilities", "", "PVN"),
    "PET": Company("Tổng Công ty Cổ phần Dịch vụ Tổng hợp Dầu khí", "trade", "PwC"),
    "PVS": Company("Tổng Công ty Cổ phần Dịch vụ Kỹ thuật Dầu khí Việt Nam", "energy", "PwC",
                   "PVN"),
    "DBD": Company("Công ty Cổ phần Dược – Trang thiết bị Y tế Bình Định", "healthcare", "EY"),
    "STG": Company("Công ty Cổ phần Kho vận Miền Nam", "transport", "EY", "ITL"),
    "HAH": Company("Công ty Cổ phần Vận tải và Xếp dỡ Hải An", "transport", ""),
    "VJC": Company("Công ty Cổ phần Hàng không Vietjet", "transport", "UHY"),
    "STB": Company("Ngân hàng TMCP Sài Gòn Thương Tín", "bank", "KPMG"),
    "BVH": Company("Tập đoàn Bảo Việt", "insurance", "EY"),
    "KDC": Company("Công ty Cổ phần Tập đoàn KIDO", "consumer", "EY"),
    "BMP": Company("Công ty Cổ phần Nhựa Bình Minh", "industrials", "KPMG", "SCG"),
    "TRA": Company("Công ty Cổ phần Traphaco", "healthcare", "EY"),
    "PC1": Company("Công ty Cổ phần Tập đoàn PC1", "construction", "KPMG"),
    "KDH": Company("Công ty Cổ phần Đầu tư và Kinh doanh Nhà Khang Điền", "real_estate", "PwC"),
    "DXG": Company("Công ty Cổ phần Tập đoàn Đất Xanh", "real_estate", "EY"),
    "HPT": Company("Công ty Cổ phần Dịch vụ Công nghệ Tin học HPT", "technology", "Moore AISC",
                   fiscal_year_end="2025-03-31"),
    "BAF": Company("Công ty Cổ phần Nông nghiệp BaF Việt Nam", "agriculture", "EY"),
    "LPB": Company("Ngân hàng TMCP Lộc Phát Việt Nam", "bank", "Deloitte"),
    "BSI": Company("Công ty Cổ phần Chứng khoán BIDV", "securities", "EY", "BIDV"),
    "LHG": Company("Công ty Cổ phần Long Hậu", "real_estate", "AFC"),
    "NBB": Company("Công ty Cổ phần Đầu tư Năm Bảy Bảy", "real_estate", "Kiểm toán Quốc tế",
                   "CII"),
    "HQC": Company("Công ty Cổ phần Tư vấn – Thương mại – Dịch vụ Địa ốc Hoàng Quân",
                   "real_estate", "AFC"),
    "CTF": Company("Công ty Cổ phần City Auto", "trade", "DFK"),
    "VCI": Company("Công ty Cổ phần Chứng khoán Vietcap", "securities", "PwC"),
    "VBB": Company("Ngân hàng TMCP Việt Nam Thương Tín", "bank", "EY"),
    "CTD": Company("Công ty Cổ phần Xây dựng Coteccons", "construction", "EY",
                   fiscal_year_end="2024-06-30"),
    "SSB": Company("Ngân hàng TMCP Đông Nam Á", "bank", "KPMG"),
    "VDS": Company("Công ty Cổ phần Chứng khoán Rồng Việt", "securities", "EY"),
    "DSE": Company("Công ty Cổ phần Chứng khoán DNSE", "securities", "KPMG", "Encapital"),
    "AGR": Company("Công ty Cổ phần Chứng khoán Agribank", "securities", "KPMG", "Agribank"),
    "VNG": Company("Công ty Cổ phần Du lịch Thành Thành Công", "hospitality", "EY", "TTC"),
    "VCS": Company("Công ty Cổ phần Vicostone", "industrials", "EY", "Phenikaa"),
    "ACB": Company("Ngân hàng TMCP Á Châu", "bank", "KPMG"),
    "EIB": Company("Ngân hàng TMCP Xuất Nhập khẩu Việt Nam", "bank", "PwC"),
    "NVL": Company("Công ty Cổ phần Tập đoàn Đầu tư Địa ốc No Va", "real_estate", "Moore AISC"),
    "PDR": Company("Công ty Cổ phần Phát triển Bất động sản Phát Đạt", "real_estate", "EY"),
    "RAL": Company("Công ty Cổ phần Bóng đèn Phích nước Rạng Đông", "industrials", "AASC"),
    "KHG": Company("Công ty Cổ phần Tập đoàn Khải Hoàn Land", "real_estate", "An Việt"),
}

REPORT_TYPES = {
    "annual_report": "Báo cáo thường niên",
    "audited_fs_scan": "BCTC kiểm toán, bản scan ký",
}
SOURCE_FIELDS = (
    "doc_id", "company", "year", "report_type", "lang", "filename", "url", "page_start",
    "page_end", "sha256", "ticker", "split", "group", "sector", "auditor", "fiscal_year_end",
    "local_path", "status", "fs_page_start", "fs_page_end", "pages", "notes",
)
SCAN_FIELDS = SOURCE_FIELDS + ("role", "pair", "page_map")
STAT_FIELDS = (
    "pages", "raw_lines", "invalid_text", "table_or_columns", "scan_pages_skipped",
    "rotated_pages_skipped", "page_margin", "repeated_lines",
)
QUOTA_FIELDS = (
    "set", "doc_id", "ticker", "lang", "page_start", "page_end", "candidates", "cross_doc_dup",
    "numeric", "non_numeric", "quota_ok",
) + STAT_FIELDS


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[dict[str, Any]]) -> int:
    assert_v2_path(path)
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n",
                                extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: nfc(str(row.get(key, ""))) for key in fields})
    return len(rows)


def write_json(path: Path, payload: Any) -> None:
    assert_v2_path(path)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    path.write_text(nfc(text), encoding="utf-8", newline="\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assignments() -> dict[str, str]:
    """Trả về tập cuối cùng của từng mã theo quyết định chọn pool."""
    result = {ticker: "test_v1" for ticker in TEST_V1}
    result.update({ticker: "train" for ticker in TRAIN})
    result.update({ticker: "val" for ticker in VAL})
    result.update({ticker: "testB_vi_pool" for ticker in TESTB_VI})
    result.update({ticker: "testB_en_pool" for ticker in TESTB_EN})
    result.update({ticker: "scan" for ticker in SCAN})
    result.update({ticker: "scan_app" for ticker in SCAN_APP})
    return result


def check_disjoint() -> None:
    """Mỗi mã chỉ thuộc một tập; train không giao với tập đánh giá nào."""
    groups = [TEST_V1, TRAIN, VAL, TESTB_VI, TESTB_EN, SCAN, SCAN_APP]
    seen: Counter[str] = Counter(t for group in groups for t in group)
    repeated = sorted(t for t, n in seen.items() if n > 1)
    if repeated:
        raise ValueError(f"mã thuộc nhiều tập: {', '.join(repeated)}")
    missing = sorted(t for t in seen if t not in COMPANIES and t not in TEST_V1)
    if missing:
        raise ValueError(f"thiếu thông tin doanh nghiệp: {', '.join(missing)}")


# Bảng sở hữu

SET_TAG = re.compile(r"set=[^;]*")


def merge_ownership(rows: Iterable[dict[str, str]],
                    sets: dict[str, str] | None = None) -> list[dict[str, str]]:
    """Gộp thông tin sở hữu liên quan tới các tập và ứng viên, giữ thẻ tập trong ghi chú."""
    sets = assignments() if sets is None else sets
    merged = []
    for row in rows:
        ticker = row["ticker"]
        note = row.get("note", "")
        if row.get("relation") == "unknown":
            named = {t for t in re.findall(r"\b[A-Z0-9]{3}\b", note) if t in sets and t != ticker}
            if not named and not row.get("related_to"):
                continue
        row = dict(row)
        final = sets.get(ticker)
        if ticker in DROPPED_BEFORE_DRAW:
            final = "testB_vi_dropped"
        if final and SET_TAG.search(note):
            row["note"] = SET_TAG.sub(f"set={final}", note, count=1)
        merged.append(row)
    return merged


# Dòng sources

def fs_range(text: str) -> tuple[str, str]:
    match = re.match(r"\s*(\d+)\s*-\s*(\d+)", text or "")
    return (match.group(1), match.group(2)) if match else ("", "")


def relative_path(path: str) -> str:
    """Đường dẫn tương đối với FIN_OCRFIX_DATA, dạng pdf/<MÃ>/<file>."""
    path = path.replace("\\", "/")
    for prefix in (str(DATA_ROOT).replace("\\", "/") + "/", "F:/fin-ocrfix-data/", "/data/"):
        if path.startswith(prefix):
            return path[len(prefix):]
    return path


def doc_id_for(ticker: str, year: str, lang: str, kind: str = "BCTN", part: str = "") -> str:
    suffix = f"_{re.sub(r'[^A-Za-z0-9]', '', part).upper()}" if part else ""
    return f"{ticker}_{year}_{kind}_{lang.upper()}{suffix}"


def source_row(ticker: str, lang: str, year: str, doc_type: str, url: str, sha256: str,
               local_path: str, split: str, pages: str, fs: tuple[str, str],
               whole: bool, status: str, notes: str, part: str = "",
               kind: str = "BCTN") -> dict[str, str]:
    company = COMPANIES[ticker]
    page_start, page_end = ("1", pages) if whole else fs
    return {
        "doc_id": doc_id_for(ticker, year, lang, kind, part), "company": company.name,
        "year": year, "report_type": REPORT_TYPES[doc_type], "lang": lang,
        "filename": local_path, "url": url, "page_start": page_start, "page_end": page_end,
        "sha256": sha256, "ticker": ticker, "split": split, "group": company.group or ticker,
        "sector": company.sector, "auditor": company.auditor,
        "fiscal_year_end": company.fiscal_year_end, "local_path": local_path, "status": status,
        "fs_page_start": fs[0], "fs_page_end": fs[1], "pages": pages, "notes": notes,
    }


def trainval_rows(rows: Iterable[dict[str, str]], tickers: Sequence[str], split: str,
                  whole: bool) -> list[dict[str, str]]:
    result = []
    for row in rows:
        if row["ticker"] not in tickers or row["status"] != "ok":
            continue
        result.append(source_row(row["ticker"], row["lang"], row["year"], row["doc_type"],
                                 row["url"], row["sha256"], row["file"], split, row["pages"],
                                 fs_range(row["fs_pages"]), whole, row["status"], row["notes"],
                                 part=row.get("part", "")))
    return sorted(result, key=lambda r: r["doc_id"])


def testb_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    sets = assignments()
    result = []
    for row in rows:
        ticker = row["ticker"]
        if row["status"] != "ok" or sets.get(ticker) != f"testB_{row['lang']}_pool":
            continue
        split = "testB_" + row["lang"]
        fs = (row["fs_page_start"], row["fs_page_end"])
        result.append(source_row(ticker, row["lang"], row["year"], row["doc_type"], row["url"],
                                 row["sha256"], "pdf/" + row["filename"], split, row["pages"],
                                 fs, False, "ok", row["notes"]))
    return sorted(result, key=lambda r: r["doc_id"])


def scan_rows(pairs: Iterable[dict[str, str]],
              documents: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    """Mỗi cặp (mã, ngôn ngữ) có một dòng bản scan ký và một dòng bản số (khoảng trang BCTC)."""
    documents = list(documents)
    by_sha = {doc["sha256"]: doc for doc in documents}
    by_sha.update({(doc["sha256"], doc["lang"]): doc for doc in documents})
    result = []
    for pair in pairs:
        ticker, lang = pair["ticker"], pair["lang"]
        if ticker not in SCAN + SCAN_APP or not pair["status"].startswith("ok"):
            continue
        split = "scan" if ticker in SCAN else "scan_app"
        scan_doc = by_sha.get((pair["scan_sha256"], lang)) or by_sha[pair["scan_sha256"]]
        digital_doc = (by_sha.get((pair["digital_sha256"], lang))
                       or by_sha[pair["digital_sha256"]])
        mapped = re.match(r"scan (\d+)-(\d+) = digital", pair["page_map"])
        if not mapped:
            raise ValueError(f"{ticker} {lang}: không đọc được page_map")
        scan_fs = (mapped.group(1), mapped.group(2))
        digital_fs = fs_range(pair["digital_pages"])
        name = f"{ticker}_{lang}"
        for role, doc, fs, kind in (("scan", scan_doc, scan_fs, "BCTCKT"),
                                    ("digital", digital_doc, digital_fs, "BCTN")):
            row = source_row(ticker, lang, doc["year"], doc["doc_type"], doc["url"],
                             doc["sha256"], relative_path(doc["local_path"]), split,
                             doc["pages"], fs, False, "ok", doc["status"], kind=kind)
            row.update({"role": role, "pair": name, "page_map": pair["page_map"]})
            result.append(row)
    return sorted(result, key=lambda r: (r["split"], r["pair"], r["role"]))


def verify_files(rows: Iterable[dict[str, str]], data_root: Path) -> None:
    hashes: dict[str, str] = {}
    for row in rows:
        path = data_root / row["local_path"]
        if row["local_path"] not in hashes:
            if not path.is_file():
                raise FileNotFoundError(f"{row['doc_id']}: thiếu {path}")
            hashes[row["local_path"]] = file_sha256(path)
        if hashes[row["local_path"]] != row["sha256"]:
            raise ValueError(f"{row['doc_id']}: sha256 khác số ghi ở G1a")


def command_build(args: argparse.Namespace) -> int:
    check_disjoint()
    g1a, out = args.g1a, args.out_dir
    ownership = merge_ownership(read_csv(g1a / "ownership.csv")
                                + read_csv(g1a / "ownership_extra.csv"))
    fields = list(read_csv(g1a / "ownership.csv")[0].keys())
    trainval = read_csv(g1a / "sources_trainval.csv")
    train = trainval_rows(trainval, TRAIN, "train", whole=True)
    val = trainval_rows(trainval, VAL, "val", whole=False)
    valtrain = trainval_rows(trainval, VAL, "val_train", whole=True)
    pool = testb_rows(read_csv(g1a / "sources_testb.csv")
                      + read_csv(g1a / "sources_testb_extra.csv"))
    scan = scan_rows(read_csv(g1a / "sources_scan.csv"), read_csv(g1a / "scan_documents.csv"))
    for name, rows, tickers in (("train", train, TRAIN), ("val", val, VAL),
                                ("testB_pool", pool, TESTB_VI + TESTB_EN),
                                ("scan", scan, SCAN + SCAN_APP)):
        missing = sorted(set(tickers) - {row["ticker"] for row in rows})
        if missing:
            raise ValueError(f"{name}: thiếu nguồn cho {', '.join(missing)}")
        verify_files(rows, args.data_root)
    owned = {row["ticker"] for row in ownership}
    missing = sorted(set(assignments()) - owned)
    if missing:
        raise ValueError(f"ownership: thiếu {', '.join(missing)}")
    out.mkdir(parents=True, exist_ok=True)
    print("ownership", write_csv(out / "ownership.csv", fields, ownership))
    print("train", write_csv(out / "sources_train.csv", SOURCE_FIELDS, train))
    print("val", write_csv(out / "sources_val.csv", SOURCE_FIELDS, val))
    print("valtrain", write_csv(out / "sources_valtrain.csv", SOURCE_FIELDS, valtrain))
    print("testB_pool", write_csv(out / "sources_testB_pool.csv", SOURCE_FIELDS, pool))
    print("scan", write_csv(out / "sources_scan.csv", SCAN_FIELDS, scan))
    return 0


# Bốc thăm

def rank_key(seed: int, lang: str, ticker: str) -> str:
    return hashlib.sha256(f"{seed}:{lang}:{ticker}".encode("utf-8")).hexdigest()


def ranked(seed: int, lang: str, tickers: Iterable[str]) -> list[str]:
    return sorted(tickers, key=lambda t: rank_key(seed, lang, t))


def stratum_of(ticker: str, strata: dict[str, tuple[str, ...]]) -> str:
    return next(name for name, members in strata.items() if ticker in members)


def en_valid(subset: Iterable[str]) -> bool:
    subset = set(subset)
    return (len(subset & set(EN_STRATA["bank"])) >= EN_MIN_BANKS
            and len(subset & set(EN_STRATA["securities"])) <= EN_MAX_SECURITIES)


def vi_valid(subset: Iterable[str]) -> bool:
    return len(set(subset)) == sum(VI_DRAW.values())


def en_subsets() -> list[tuple[str, ...]]:
    return [combo for combo in combinations(sorted(TESTB_EN), EN_DRAW) if en_valid(combo)]


def initial_draw(seed: int, lang: str) -> list[str]:
    if lang == "vi":
        drawn: list[str] = []
        for name, count in VI_DRAW.items():
            drawn += ranked(seed, "vi", VI_STRATA[name])[:count]
        return drawn
    subsets = en_subsets()
    index = int(hashlib.sha256(f"{seed}:en:subset".encode("utf-8")).hexdigest(), 16)
    return list(subsets[index % len(subsets)])


def draw(seed: int, lang: str, failed: Iterable[str] = ()) -> tuple[list[str], list[dict]]:
    """Danh sách rút cuối cùng và nhật ký thay thế, khi các mã trong failed không đạt hạn ngạch."""
    strata = VI_STRATA if lang == "vi" else EN_STRATA
    valid: Callable[[Iterable[str]], bool] = vi_valid if lang == "vi" else en_valid
    pool = [t for members in strata.values() for t in members]
    failed = set(failed)
    drawn = initial_draw(seed, lang)
    ever = set(drawn)
    log = []
    while any(t in failed for t in drawn):
        index = next(i for i, t in enumerate(drawn) if t in failed)
        out = drawn[index]
        rest = drawn[:index] + drawn[index + 1:]
        same = [t for t in ranked(seed, lang, strata[stratum_of(out, strata)]) if t not in ever]
        other = [t for t in ranked(seed, lang, pool) if t not in ever and valid(rest + [t])]
        replacement = same[0] if same and valid(rest + same[:1]) else (other[0] if other else None)
        log.append({"out": out, "in": replacement, "rule": (
            "same_stratum" if same and replacement == same[0] else
            "pool_fallback" if replacement else "none_left")})
        if replacement is None:
            drawn = rest
        else:
            drawn[index] = replacement
            ever.add(replacement)
    return drawn, log


# Hạn ngạch

def quota_counts(candidates: dict[str, list[tuple[str, bool]]]) -> dict[str, dict[str, int]]:
    """Đếm ứng viên mỗi tài liệu sau khi bỏ đích trùng chính xác với tài liệu khác cùng tập."""
    owners: dict[str, set[str]] = {}
    for doc_id, items in candidates.items():
        for target, _ in items:
            owners.setdefault(target, set()).add(doc_id)
    result = {}
    for doc_id, items in candidates.items():
        own = [(target, numeric) for target, numeric in items if len(owners[target]) == 1]
        numeric = sum(1 for _, flag in own if flag)
        result[doc_id] = {"candidates": len(items), "cross_doc_dup": len(items) - len(own),
                          "numeric": numeric, "non_numeric": len(own) - numeric}
    return result


def quota_ok(lang: str, counts: dict[str, int]) -> bool:
    if lang == "vi":
        return counts["numeric"] >= QUOTA_VI_NUMERIC and counts["non_numeric"] >= QUOTA_VI_TEXT
    return counts["numeric"] + counts["non_numeric"] >= QUOTA_EN


def extract_task(task: tuple[dict[str, str], Path]) -> tuple[str, list[tuple[str, bool]], dict]:
    import build_dataset as bd

    source, pdf_dir = task
    candidates, stats = bd.extract_candidates(source, pdf_dir)
    return source["doc_id"], [(c.target, c.has_number) for c in candidates], stats


def evaluate_set(name: str, rows: list[dict[str, str]],
                 extracted: dict[str, tuple[list[tuple[str, bool]], dict]]) -> list[dict]:
    result = []
    for lang in ("vi", "en"):
        docs = [row for row in rows if row["lang"] == lang]
        counts = quota_counts({row["doc_id"]: extracted[row["doc_id"]][0] for row in docs})
        for row in docs:
            stats = extracted[row["doc_id"]][1]
            entry = {"set": name, "doc_id": row["doc_id"], "ticker": row["ticker"],
                     "lang": lang, "page_start": row["page_start"], "page_end": row["page_end"],
                     **counts[row["doc_id"]], "quota_ok": quota_ok(lang, counts[row["doc_id"]])}
            entry.update({key: stats.get(key, 0) for key in STAT_FIELDS})
            result.append(entry)
    return result


def command_draw(args: argparse.Namespace) -> int:
    import pymupdf

    import build_dataset as bd

    check_disjoint()
    out = args.out_dir
    val = read_csv(out / "sources_val.csv")
    pool = read_csv(out / "sources_testB_pool.csv")
    by_ticker = {(row["ticker"], row["lang"]): row for row in pool}
    tasks = [(row, args.data_root) for row in val + pool]
    extracted: dict[str, tuple[list[tuple[str, bool]], dict]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for doc_id, items, stats in executor.map(extract_task, tasks, chunksize=1):
            extracted[doc_id] = (items, stats)
            print(f"[sources] {doc_id}: {len(items)} ứng viên", flush=True)
    val_quota = evaluate_set("val", val, extracted)
    failed_val = [row["doc_id"] for row in val_quota if not row["quota_ok"]]

    drawn: dict[str, list[str]] = {}
    logs: dict[str, list[dict]] = {}
    rounds: dict[str, list[dict]] = {}
    testb_quota: list[dict] = []
    for lang in ("vi", "en"):
        failed: set[str] = set()
        failed_quota: list[dict] = []
        rounds[lang] = []
        while True:
            tickers, log = draw(args.seed, lang, failed)
            rows = [by_ticker[(t, lang)] for t in tickers]
            quota = evaluate_set("testB", rows, extracted)
            newly = [row for row in quota if not row["quota_ok"]]
            rounds[lang].append({"drawn": tickers, "failed": [row["ticker"] for row in newly]})
            if not newly:
                break
            failed |= {row["ticker"] for row in newly}
            failed_quota += [{**row, "set": "testB_failed"} for row in newly]
        drawn[lang], logs[lang] = tickers, log
        testb_quota += quota + failed_quota

    drawn_rows = [by_ticker[(t, lang)] for lang in ("vi", "en") for t in drawn[lang]]
    drawn_rows = sorted(drawn_rows, key=lambda r: r["doc_id"])
    write_csv(out / "sources_testB.csv", SOURCE_FIELDS, drawn_rows)
    write_csv(out / "quota_check.csv", QUOTA_FIELDS, val_quota + testb_quota)
    subsets = en_subsets()
    payload = {
        "seed": args.seed,
        "procedure": {
            "rank_key": "sha256('<seed>:<lang>:<ticker>') dạng hex, tăng dần",
            "vi": "LPB (ngân hàng duy nhất của pool) luôn được rút; 7 mã phi ngân hàng có khóa "
                  "xếp hạng nhỏ nhất",
            "en": "liệt kê theo thứ tự từ điển mọi tổ hợp 5 mã (itertools.combinations trên "
                  "danh sách mã đã sắp xếp) có ít nhất 1 ngân hàng và tối đa 2 công ty chứng "
                  "khoán; chọn tổ hợp thứ int(sha256('<seed>:en:subset'), 16) mod số tổ hợp",
            "replacement": "mã không đạt hạn ngạch được thay bằng mã chưa từng được rút có khóa "
                           "nhỏ nhất cùng tầng; hết tầng thì lấy mã chưa rút có khóa nhỏ nhất "
                           "trong pool mà vẫn giữ ràng buộc; lặp tới khi mọi mã được rút đều đạt",
            "quota": "extract_candidates v1 nguyên trạng trên khoảng trang BCTC; bỏ đích trùng "
                     "chính xác giữa các tài liệu cùng ngôn ngữ trong cùng tập (đích trùng không "
                     "tính cho tài liệu nào); VI cần >= 20 dòng có số và >= 80 dòng không số, "
                     "EN cần >= 50 dòng",
            "implementation": "src/sources_v2.py (draw, initial_draw, en_subsets, quota_counts)",
        },
        "pool": {"vi": VI_STRATA, "en": EN_STRATA},
        "dropped_before_draw": DROPPED_BEFORE_DRAW,
        "en_valid_subsets": len(subsets),
        "rank_order": {"vi": {name: ranked(args.seed, "vi", members)
                              for name, members in VI_STRATA.items()},
                       "en": {name: ranked(args.seed, "en", members)
                              for name, members in EN_STRATA.items()}},
        "initial": {lang: initial_draw(args.seed, lang) for lang in ("vi", "en")},
        "drawn": {lang: sorted(drawn[lang]) for lang in ("vi", "en")},
        "n_vi": len(drawn["vi"]),
        "replacements": logs,
        "rounds": rounds,
        "val_quota_failed": failed_val,
        "environment": {"pymupdf": pymupdf.__version__, "python": platform.python_version(),
                        "build_dataset_sha256": bd.file_sha256(Path(bd.__file__)),
                        "image_id": os.environ.get("DATAGEN_IMAGE_ID", "")},
    }
    write_json(out / "testB_draw.json", payload)
    print(json.dumps({"drawn": payload["drawn"], "replacements": logs,
                      "val_quota_failed": failed_val}, ensure_ascii=False), flush=True)
    return 1 if failed_val else 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Ghi ownership.csv và sources_*.csv từ kết quả G1a.")
    build.add_argument("--g1a", type=Path, default=G1A)
    build.add_argument("--data_root", type=Path, default=DATA_ROOT)
    build.add_argument("--out_dir", type=Path, default=DATA_V2)
    drawp = sub.add_parser("draw", help="Bốc thăm test-B và kiểm hạn ngạch val, test-B.")
    drawp.add_argument("--seed", type=int, default=SEED)
    drawp.add_argument("--data_root", type=Path, default=DATA_ROOT)
    drawp.add_argument("--out_dir", type=Path, default=DATA_V2)
    drawp.add_argument("--workers", type=int, default=12)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return {"build": command_build, "draw": command_draw}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
