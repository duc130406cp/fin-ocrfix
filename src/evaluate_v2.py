"""v2 · Chấm file dự đoán bằng bộ chỉ số v2 (kế hoạch v2 mục 6, giao thức mục 5 và 12).

Đầu vào: file {tên}_{lang}_{noise}.jsonl, mỗi dòng có id, prediction (source nếu có phải khớp gold),
cùng bố cục với results/predictions của v1. noise thuộc light, heavy, rand, scan; FinGram dùng nhãn
gram. Tên nên chứa cả tập, ví dụ s2s-b-s1-val_vi_heavy.jsonl, để file chỉ số không đè nhau. Gold
đọc theo tập (--split) qua GOLD_SPLITS (đúng tên file do các bộ dựng ghi) hoặc --gold.

Mỗi file dự đoán cho một results/v2/metrics/{tên}_{lang}_{noise}.json:
  - metrics: metrics_v2.compute_v2 trên dự đoán đúng như đã lưu, là thứ recompute_v2 tính lại;
  - variants: verbatim (như đã lưu), raw (qua postprocess.clean_output), guard (thêm
    guardrails.apply_guard), raw_notrim và guard_notrim (như trên nhưng tắt bước cắt sinh thừa,
    cho phân tích có và không có bước cắt ở giao thức mục 13). Mỗi biến thể có metrics, wer, số
    dòng bị đổi, cờ đã bật và khối documents (số đếm cộng được theo tài liệu, kèm doanh nghiệp,
    cho stats_v2).
results/v2/summary.csv được dựng lại từ mọi file chỉ số, một hàng cho mỗi biến thể.

Tập test (test v1, test-B, scan, FinGram test) chỉ chấm với --official_test, qua cùng kiểm tra
với runner (provenance.verify_protocol: SHA-256 chuẩn hóa LF của docs/eval_protocol_v2.md khớp
docs/eval_protocol_v2.sha256, cả hai đã commit và đã đẩy lên remote); mỗi lần chấm được ghi vào
results/v2/test_access.log. Một gold là test khi đường dẫn của nó là file gold của một tập test hoặc
sha256 của nó trùng hash đã khóa của một file test (test_gold_identity), bất kể --split hay --gold.
Không bao giờ ghi vào đường dẫn của v1.

    python -X utf8 src/evaluate_v2.py --split val --pred results/v2/predictions/<tên>.jsonl \\
        --variants raw guard --guard_config <cấu hình>.json
    python -X utf8 src/evaluate_v2.py --split test_v1 --official_test --pred_dir <thư mục>

--guard_config và --postprocess_config nhận cấu hình phẳng hoặc {"vi": {...}, "en": {...}};
cấu hình theo ngôn ngữ phải có mọi ngôn ngữ được chấm.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
import metrics_v2  # noqa: E402
import provenance  # noqa: E402
from evaluate import EvaluationError, display_path, format_pct, read_jsonl  # noqa: E402
from guardrails import GuardConfig, apply_guard, load_kenlm_scorer  # noqa: E402
from postprocess import PostprocessConfig, clean_output  # noqa: E402
from v2paths import RESULTS_V2, V1PathError, assert_v2_path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LANGS = ("vi", "en")
NOISE_LABELS = ("light", "heavy", "rand", "scan", "dia")
FINGRAM_NOISE = "gram"
VARIANTS = ("verbatim", "raw", "guard", "raw_notrim", "guard_notrim")
NOTRIM = "_notrim"

DEFAULT_TERMS = ROOT / "data" / "terms.csv"
V1_LOCK = ROOT / "data" / "dataset.lock.json"
V2_LOCK = ROOT / "data" / "v2" / "dataset_v2.lock.json"
# File gold của các tập test (giao thức mục 2), kể cả bản M2 của FinGram test.
TEST_GOLD_FILES = (
    "data/vi_test.jsonl",
    "data/en_test.jsonl",
    "data/v2/testB_vi.jsonl",
    "data/v2/testB_en.jsonl",
    "data/v2/scan_eval_vi.jsonl",
    "data/v2/scan_eval_en.jsonl",
    "data/v2/fingram_test_vi.jsonl",
    "data/v2/fingram_test_en.jsonl",
    "data/v2/fingram_test_vi.m2",
    "data/v2/fingram_test_en.m2",
    "data/v2/l1_vi.jsonl",
    "data/v2/l1_en.jsonl",
)
METRICS_DIR = RESULTS_V2 / "metrics"
SUMMARY = RESULTS_V2 / "summary.csv"
ACCESS_LOG = provenance.TEST_ACCESS_LOG

STEM_RE = re.compile(rf"^(.+)_({'|'.join(LANGS)})_({'|'.join((*NOISE_LABELS, FINGRAM_NOISE))})$")

SUMMARY_RATES = (
    "cer",
    "cer_src",
    "delta_cer",
    "wer",
    "worse_rate",
    "clean_corrupted_rate",
    "exact_line_rate",
    "cer_edge",
    "edit_corr_f05",
    "num_acc",
    "num_acc_src",
    "num_broken_rate",
    "num_repaired_rate",
    "term_recall",
    "term_recall_src",
    "term_broken_rate",
    "abbr_broken_rate",
    "der_fixed",
    "der_fixed_src",
    "syl_er",
    "syl_er_src",
    "diac_harm_rate",
)
SUMMARY_COUNTS = ("num_value_change_introduced", "n_changed", "n_postprocess_flagged", "n_guard_fired")
SUMMARY_COLUMNS = (
    "run",
    "system",
    "split",
    "variant",
    "lang",
    "noise",
    "n_lines",
    *(f"{key}_pct" for key in SUMMARY_RATES),
    *SUMMARY_COUNTS,
)


@dataclasses.dataclass(frozen=True)
class GoldRow:
    id: str
    lang: str
    noise: str
    doc_id: str
    source: str
    target: str


GoldReader = Callable[[Path, str, str], list[GoldRow]]


@dataclasses.dataclass(frozen=True)
class GoldSplit:
    """Một tập đánh giá: đường dẫn gold theo ngôn ngữ, cách đọc, và có phải tập test không."""

    name: str
    path: str
    is_test: bool
    reader: GoldReader

    def gold_path(self, lang: str, override: str | Path | None = None) -> Path:
        template = str(override) if override is not None else self.path
        path = Path(template.format(lang=lang))
        return path if path.is_absolute() else ROOT / path


@dataclasses.dataclass(frozen=True)
class PredFile:
    path: Path
    stem: str
    system: str
    lang: str
    noise: str


# Gold


def _require_text(row: Mapping[str, Any], field: str, path: Path) -> str:
    value = row.get(field)
    if not isinstance(value, str):
        raise EvaluationError(
            f"Gold {path}: id {row.get('id')!r} thiếu hoặc sai kiểu trường '{field}'."
        )
    return value


def _require_target(value: str, row: Mapping[str, Any], path: Path) -> str:
    # CER/WER chia cho độ dài đích; v1 cũng từ chối đích rỗng (metrics.normalize_pairs).
    if not metrics.normalize_text(value):
        raise EvaluationError(f"Gold {path}: id {row.get('id')!r} có đích rỗng.")
    return value


def read_ocr_gold(path: Path, lang: str, noise: str) -> list[GoldRow]:
    """Bản ghi kiểu data/{lang}_test.jsonl (id, lang, noise, doc_id, source, target), lọc theo ô."""
    rows = [
        row
        for row in read_jsonl(path)
        if row.get("noise") == noise and row.get("lang", lang) == lang
    ]
    if not rows:
        raise EvaluationError(f"Gold {path} không có dòng nào với lang='{lang}', noise='{noise}'.")
    return [
        GoldRow(
            id=_require_text(row, "id", path),
            lang=lang,
            noise=noise,
            doc_id=_require_text(row, "doc_id", path),
            source=_require_text(row, "source", path),
            target=_require_target(_require_text(row, "target", path), row, path),
        )
        for row in rows
    ]


def read_fingram_gold(path: Path, lang: str, noise: str) -> list[GoldRow]:
    """Bản ghi FinGram (id, lang, doc_id, source, references, ...); đích là đáp án đầu tiên."""
    if noise != FINGRAM_NOISE:
        raise EvaluationError(f"FinGram chỉ có nhãn '{FINGRAM_NOISE}', nhận noise='{noise}'.")
    rows = [row for row in read_jsonl(path) if row.get("lang", lang) == lang]
    if not rows:
        raise EvaluationError(f"Gold {path} không có dòng nào với lang='{lang}'.")
    gold = []
    for row in rows:
        references = row.get("references")
        if not (isinstance(references, list) and references and isinstance(references[0], str)):
            raise EvaluationError(
                f"Gold {path}: id {row.get('id')!r} thiếu danh sách 'references'."
            )
        gold.append(
            GoldRow(
                id=_require_text(row, "id", path),
                lang=lang,
                noise=noise,
                doc_id=_require_text(row, "doc_id", path),
                source=_require_text(row, "source", path),
                target=_require_target(references[0], row, path),
            )
        )
    return gold


def read_scan_gold(path: Path, lang: str, noise: str) -> list[GoldRow]:
    """Bản ghi scan (id, lang, doc_id, ocr, target; không có noise): nguồn là chuỗi OCR."""
    if noise != "scan":
        raise EvaluationError(f"Tập scan chỉ có nhãn 'scan', nhận noise='{noise}'.")
    rows = [row for row in read_jsonl(path) if row.get("lang", lang) == lang]
    if not rows:
        raise EvaluationError(f"Gold {path} không có dòng nào với lang='{lang}'.")
    return [
        GoldRow(
            id=_require_text(row, "id", path),
            lang=lang,
            noise=noise,
            doc_id=_require_text(row, "doc_id", path),
            source=_require_text(row, "ocr", path),
            target=_require_target(_require_text(row, "target", path), row, path),
        )
        for row in rows
    ]


GOLD_SPLITS: dict[str, GoldSplit] = {
    split.name: split
    for split in (
        GoldSplit("test_v1", "data/{lang}_test.jsonl", True, read_ocr_gold),
        GoldSplit("test_b", "data/v2/testB_{lang}.jsonl", True, read_ocr_gold),
        GoldSplit("val", "data/v2/val_{lang}.jsonl", False, read_ocr_gold),
        GoldSplit("scan", "data/v2/scan_eval_{lang}.jsonl", True, read_scan_gold),
        GoldSplit("scan_app", "data/v2/scan_app_{lang}.jsonl", False, read_scan_gold),
        GoldSplit("fingram_dev", "data/v2/fingram_dev_{lang}.jsonl", False, read_fingram_gold),
        GoldSplit("fingram_test", "data/v2/fingram_test_{lang}.jsonl", True, read_fingram_gold),
        GoldSplit("l1", "data/v2/l1_{lang}.jsonl", True, read_ocr_gold),
        GoldSplit("rq3b", "data/l4/rq3b/{lang}_rq3b_test.jsonl", True, read_ocr_gold),
    )
}


def register_split(split: GoldSplit) -> None:
    """Thêm hoặc thay một tập đánh giá (ví dụ bộ đo L1) mà không sửa module này."""
    GOLD_SPLITS[split.name] = split


def _path_key(path: Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _file_hashes(path: Path) -> set[str]:
    """sha256 byte thô và sha256 sau khi đổi CRLF thành LF."""
    data = Path(path).read_bytes()
    return {hashlib.sha256(data).hexdigest(),
            hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()}


def _lock_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def locked_test_hashes() -> dict[str, str]:
    """sha256 -> tên của mọi file gold test: hash đã khóa trong data/dataset.lock.json và
    data/v2/dataset_v2.lock.json (cả bộ đo RQ3b dẫn xuất), cộng hash của các file đang có."""
    hashes: dict[str, str] = {}
    v1 = _lock_json(V1_LOCK).get("files", {})
    v2 = _lock_json(V2_LOCK)
    for name in TEST_GOLD_FILES:
        entry = v2.get("files", {}).get(name) or {}
        locked = entry.get("sha256") if isinstance(entry, dict) else None
        if name.count("/") == 1:
            locked = v1.get(name.split("/", 1)[1])
        if isinstance(locked, str):
            hashes[locked] = name
        if (ROOT / name).is_file():
            hashes.update(dict.fromkeys(_file_hashes(ROOT / name), name))
    rq3b = v2.get("rq3b_eval", {}).get("sha256")
    if isinstance(rq3b, str):
        hashes[rq3b] = "rq3b_eval"
    return hashes


def test_gold_identity(path: Path) -> str | None:
    """Nhận diện gold test theo đường dẫn hoặc hash nội dung; trả về None nếu không khớp."""
    key = _path_key(path)
    for name in TEST_GOLD_FILES:
        if _path_key(ROOT / name) == key:
            return name
    for split in GOLD_SPLITS.values():
        for lang in LANGS:
            if split.is_test and _path_key(split.gold_path(lang)) == key:
                return display_path(split.gold_path(lang))
    if not Path(path).is_file():
        return None
    hashes = locked_test_hashes()
    return next((hashes[h] for h in _file_hashes(Path(path)) if h in hashes), None)


def is_test_gold(path: Path, lang: str | None = None) -> bool:
    """Gold là file của một tập test (test_gold_identity), kể cả khi trỏ tới qua tập khác."""
    return test_gold_identity(path) is not None


def company_of(doc_id: str) -> str:
    """Mã doanh nghiệp của tài liệu, 'VCB_2024_BCTN_VI' -> 'VCB'; cụm của H8, H9 và C6."""
    return doc_id.split("_", 1)[0]


# Dự đoán


def parse_pred_file(path: str | Path) -> PredFile:
    path = Path(path)
    match = STEM_RE.match(path.stem) if path.suffix == ".jsonl" else None
    if not match:
        raise EvaluationError(
            f"Tên file dự đoán sai mẫu: '{path.name}'. Cần {{tên}}_{{lang}}_{{noise}}.jsonl với "
            f"lang thuộc {'|'.join(LANGS)} và noise thuộc "
            f"{'|'.join((*NOISE_LABELS, FINGRAM_NOISE))}."
        )
    system, lang, noise = match.groups()
    return PredFile(path, path.stem, system, lang, noise)


def align_predictions(gold: Sequence[GoldRow], path: Path) -> list[str]:
    """Dự đoán theo thứ tự gold; id thiếu, trùng hoặc lạ và source lệch gold đều là lỗi."""
    rows = read_jsonl(path)
    for index, row in enumerate(rows, start=1):
        if "id" not in row:
            raise EvaluationError(f"{path}: dòng dữ liệu thứ {index} thiếu trường 'id'.")
        if not isinstance(row.get("prediction"), str):
            raise EvaluationError(f"{path}: id {row['id']!r} thiếu 'prediction' dạng chuỗi.")
        if "source" in row and not isinstance(row["source"], str):
            raise EvaluationError(f"{path}: id {row['id']!r} có 'source' không phải chuỗi.")
    try:
        preds = metrics.align_predictions([{"id": g.id} for g in gold], rows)
    except ValueError as exc:
        raise EvaluationError(f"{path}: {exc}") from exc
    sources = {row["id"]: row["source"] for row in rows if "source" in row}
    normalize = metrics.normalize_text
    for g in gold:
        if g.id in sources and normalize(sources[g.id]) != normalize(g.source):
            raise EvaluationError(
                f"{path}: source của id {g.id!r} lệch với gold (dự đoán chạy trên dữ liệu khác)."
            )
    return preds


# Truy cập test


def check_protocol(repo: Path) -> dict[str, str]:
    """provenance.verify_protocol: hash khớp file đã đăng ký, đã commit và đã đẩy lên remote."""
    try:
        return provenance.verify_protocol(repo)
    except provenance.ProtocolMismatch as exc:
        raise EvaluationError(f"Từ chối chấm --official_test: {exc}") from exc


def log_test_access(
    log_path: Path,
    split: str,
    protocol: Mapping[str, str],
    pred_files: Sequence[PredFile],
    gold_paths: Iterable[Path] = (),
) -> None:
    assert_v2_path(log_path)
    event = {
        "tool": "evaluate_v2",
        "split": split,
        **protocol,
        "pred_files": {display_path(p.path): provenance.file_hash(p.path) for p in pred_files},
        "gold_files": {display_path(p): provenance.file_hash(p)
                       for p in dict.fromkeys(gold_paths) if Path(p).is_file()},
    }
    provenance.log_test_access(event, log_path)


def require_access(split: GoldSplit, gold_paths: Mapping[str, Path], official_test: bool) -> None:
    """Báo lỗi khi cờ --official_test không khớp với việc lần chấm có chạm vào gold test."""
    touches_test = split.is_test or any(is_test_gold(path) for path in gold_paths.values())
    if touches_test and not official_test:
        raise EvaluationError(
            f"'{split.name}' dùng gold của tập test: chỉ chấm với --official_test "
            "(giao thức mục 12)."
        )
    if official_test and not touches_test:
        raise EvaluationError(
            f"--official_test chỉ dùng cho tập test; '{split.name}' không phải tập test và không "
            "được ghi vào nhật ký truy cập test."
        )


# Hậu xử lý


@dataclasses.dataclass(frozen=True)
class Processing:
    """Cấu hình hậu xử lý dùng chung cho mọi file của một lần chấm."""

    variants: tuple[str, ...] = ()
    prompt_texts: tuple[str, ...] = ()
    postprocess_config: PostprocessConfig | None = None
    guard_config: GuardConfig | None = None
    lexicon: frozenset[str] | None = None
    lm_score: Callable[[str], float] | None = None
    guard_inputs: Mapping[str, str | None] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        config = self.guard_config or GuardConfig()
        guarded = any(v.startswith("guard") for v in self.variants)
        if guarded and config.lexicon_gate and not (self.lexicon or self.lm_score):
            raise EvaluationError(
                "Cấu hình guard bật lexicon_gate nhưng không có --lexicon hoặc --kenlm: cổng từ "
                "vựng sẽ bị bỏ qua mà không báo."
            )


def load_lexicon(path: Path) -> frozenset[str]:
    """Từ điển cho cổng từ vựng: mỗi dòng một từ, đưa về NFC chữ thường như guardrails."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise EvaluationError(f"Không đọc được từ điển {path}: {exc}") from exc
    words = frozenset(unicodedata.normalize("NFC", line.strip()).lower() for line in lines)
    words -= {""}
    if not words:
        raise EvaluationError(f"Từ điển {path} rỗng.")
    return words


@dataclasses.dataclass(frozen=True)
class VariantOutput:
    texts: list[str]
    postprocess_flags: list[tuple[str, ...]]
    guard_fired: list[tuple[str, ...]]


def variant_postprocess_config(variant: str, processing: Processing) -> PostprocessConfig:
    config = processing.postprocess_config or PostprocessConfig()
    return dataclasses.replace(config, trim=False) if variant.endswith(NOTRIM) else config


def run_variant(
    variant: str, sources: Sequence[str], preds: Sequence[str], lang: str, processing: Processing
) -> VariantOutput:
    """Đầu ra của một biến thể; raw và guard đều đi qua clean_output, guard chỉ thêm apply_guard."""
    n = len(preds)
    if variant == "verbatim":
        return VariantOutput(list(preds), [()] * n, [()] * n)
    if variant not in VARIANTS:
        raise EvaluationError(f"Biến thể không hợp lệ: {variant!r}")
    config = variant_postprocess_config(variant, processing)
    cleaned = [
        clean_output(s, p, lang, processing.prompt_texts, config) for s, p in zip(sources, preds)
    ]
    flags = [tuple(result.flags) for result in cleaned]
    if variant.removesuffix(NOTRIM) == "raw":
        return VariantOutput([result.text for result in cleaned], flags, [()] * n)
    guard_config = processing.guard_config or GuardConfig()
    evidence = {"lexicon": processing.lexicon, "lm_score": processing.lm_score}
    guarded = [
        apply_guard(s, result.text, lang, guard_config, **evidence)
        for s, result in zip(sources, cleaned)
    ]
    return VariantOutput(
        [result.text for result in guarded], flags, [tuple(result.fired) for result in guarded]
    )


def load_kenlm(path: Path) -> Callable[[str], float]:
    if not path.is_file():
        raise EvaluationError(f"Không tìm thấy mô hình KenLM {path}.")
    try:
        return load_kenlm_scorer(str(path))
    except ImportError as exc:
        raise EvaluationError("--kenlm cần gói kenlm (tùy chọn, xem requirements.txt).") from exc


# Chấm


def line_counts(labels_by_line: Iterable[tuple[str, ...]]) -> dict[str, int]:
    """Số dòng mang từng nhãn (một dòng mang nhãn hai lần vẫn tính một)."""
    counts = Counter(label for labels in labels_by_line for label in set(labels))
    return dict(sorted(counts.items()))


def scalar_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not key.startswith("line_")}


def _count(ratio: float, n: int) -> int:
    return 0 if n == 0 or math.isnan(ratio) else round(ratio * n)


def document_counts(
    gold: Sequence[GoldRow],
    texts: Sequence[str],
    result: Mapping[str, Any],
    lang: str,
    terms: Sequence[metrics.Term] | None,
) -> dict[str, dict[str, Any]]:
    """Gộp tử số và mẫu số của các chỉ số theo tài liệu hoặc doanh nghiệp."""
    by_doc: dict[str, list[int]] = {}
    for index, row in enumerate(gold):
        by_doc.setdefault(row.doc_id, []).append(index)
    e_h, e_s = result["line_e_h"], result["line_e_s"]
    lengths, clean = result["line_target_len"], result["line_clean"]
    num_n, num_src_ok = result["line_num_n"], result["line_num_src_ok"]
    num_broken, num_repaired = result["line_num_broken"], result["line_num_repaired"]

    documents: dict[str, dict[str, Any]] = {}
    normalize = metrics.normalize_text
    for doc_id in sorted(by_doc):
        idx = by_doc[doc_id]
        broken = sum(num_broken[i] for i in idx)
        repaired = sum(num_repaired[i] for i in idx)
        src_ok = sum(num_src_ok[i] for i in idx)
        counts: dict[str, Any] = {
            "company": company_of(doc_id),
            "n_lines": len(idx),
            "lines_changed": sum(normalize(texts[i]) != normalize(gold[i].source) for i in idx),
            "target_chars": sum(lengths[i] for i in idx),
            "errors": sum(e_h[i] for i in idx),
            "errors_src": sum(e_s[i] for i in idx),
            "lines_worse": sum(e_h[i] > e_s[i] for i in idx),
            "lines_clean": sum(bool(clean[i]) for i in idx),
            "clean_corrupted": sum(bool(clean[i]) and e_h[i] > 0 for i in idx),
            "exact_lines": sum(e_h[i] == 0 for i in idx),
            "num_n": sum(num_n[i] for i in idx),
            "num_ok": src_ok - broken + repaired,
            "num_ok_src": src_ok,
            "num_broken": broken,
            "num_repaired": repaired,
        }
        preds = [texts[i] for i in idx]
        sources = [gold[i].source for i in idx]
        targets = [gold[i].target for i in idx]
        if terms is not None:
            t = metrics_v2.term_scores(preds, sources, targets, terms)
            counts.update(
                term_n=t["term_n"],
                term_ok=t["term_src_ok"] - t["term_broken"] + t["term_restored"],
                term_ok_src=t["term_src_ok"],
                term_broken=t["term_broken"],
            )
        if lang == "vi":
            d = metrics_v2.diacritic_scores(preds, sources, targets)
            n = d["syl_n"]
            counts.update(
                syl_n=n,
                syl_ok=n - _count(d["syl_er"], n),
                syl_ok_src=n - _count(d["syl_er_src"], n),
                diac=_count(d["der_fixed"], n),
                diac_src=_count(d["der_fixed_src"], n),
                diac_src_ok=d["diac_src_ok"],
                diac_harmed=d["diac_harmed"],
            )
        documents[doc_id] = counts
    return documents


def score_variant(
    gold: Sequence[GoldRow],
    texts: Sequence[str],
    preds: Sequence[str],
    output: VariantOutput,
    lang: str,
    terms: Sequence[metrics.Term] | None,
) -> dict[str, Any]:
    sources = [g.source for g in gold]
    targets = [g.target for g in gold]
    result = metrics_v2.compute_v2(texts, sources, targets, lang, terms)
    normalize = metrics.normalize_text
    return {
        "metrics": scalar_metrics(result),
        "wer": metrics.corpus_wer(texts, targets),
        "wer_src": metrics.corpus_wer(sources, targets),
        "n_changed": sum(normalize(t) != normalize(p) for t, p in zip(texts, preds)),
        "postprocess_flags": line_counts(output.postprocess_flags),
        "n_postprocess_flagged": sum(bool(flags) for flags in output.postprocess_flags),
        "guard_fired": line_counts(output.guard_fired),
        "n_guard_fired": sum(bool(fired) for fired in output.guard_fired),
        "documents": document_counts(gold, texts, result, lang, terms),
    }


def text_hash(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def evaluate_file(
    pred: PredFile,
    split: GoldSplit,
    *,
    processing: Processing = Processing(),
    gold_override: str | Path | None = None,
    terms_path: Path | None = DEFAULT_TERMS,
    protocol: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Bản ghi chỉ số của một file dự đoán (chưa ghi ra đĩa)."""
    gold_path = split.gold_path(pred.lang, gold_override)
    gold = split.reader(gold_path, pred.lang, pred.noise)
    preds = align_predictions(gold, pred.path)
    terms = None
    if terms_path is not None:
        terms = metrics.load_terms(terms_path).get(pred.lang)
        if not terms:
            raise EvaluationError(f"{terms_path} không có thuật ngữ nào cho lang='{pred.lang}'.")

    sources = [g.source for g in gold]
    variants: dict[str, Any] = {}
    for variant in dict.fromkeys(("verbatim", *processing.variants)):
        output = run_variant(variant, sources, preds, pred.lang, processing)
        block = score_variant(gold, output.texts, preds, output, pred.lang, terms)
        if variant != "verbatim":
            config = variant_postprocess_config(variant, processing)
            block["postprocess_config"] = dataclasses.asdict(config)
        if variant.startswith("guard"):
            block["guard_config"] = dataclasses.asdict(processing.guard_config or GuardConfig())
            block["guard_inputs"] = dict(processing.guard_inputs)
        variants[variant] = block

    return {
        "run": pred.stem,
        "system": pred.system,
        "split": split.name,
        "lang": pred.lang,
        "noise": pred.noise,
        "n_lines": len(gold),
        "pred_file": display_path(pred.path),
        "pred_sha256": provenance.file_hash(pred.path),
        "gold_file": display_path(gold_path),
        "gold_sha256": provenance.file_hash(gold_path),
        "terms_file": display_path(terms_path) if terms_path is not None else None,
        "terms_sha256": provenance.file_hash(terms_path) if terms_path is not None else None,
        "prompt_sha256": [text_hash(text) for text in processing.prompt_texts],
        "official_test": protocol is not None,
        "protocol_sha256": protocol["protocol_sha256"] if protocol else None,
        "protocol_commit": protocol["protocol_commit"] if protocol else None,
        "metrics": variants["verbatim"]["metrics"],
        "variants": variants,
    }


# Ghi kết quả


def _finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {key: _finite(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def write_record(record: Mapping[str, Any], metrics_dir: Path) -> Path:
    out = metrics_dir / f"{record['run']}.json"
    assert_v2_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        _finite(record), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
    )
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    return out


def summary_rows(record: Mapping[str, Any], source: Path) -> list[dict[str, str]]:
    try:
        rows = []
        for variant, block in record["variants"].items():
            values = {**block["metrics"], "wer": block["wer"]}
            row = {
                "run": record["run"],
                "system": record["system"],
                "split": record["split"],
                "variant": variant,
                "lang": record["lang"],
                "noise": record["noise"],
                "n_lines": str(record["n_lines"]),
            }
            for key in SUMMARY_RATES:
                row[f"{key}_pct"] = format_pct(values.get(key))
            for key in SUMMARY_COUNTS:
                value = values.get(key, block.get(key))
                row[key] = "" if value is None else str(int(value))
            rows.append(row)
    except (KeyError, TypeError, AttributeError) as exc:
        raise EvaluationError(f"File chỉ số {source} sai cấu trúc: {exc!r}") from exc
    return rows


def build_summary(
    metrics_dir: Path = METRICS_DIR, summary_path: Path = SUMMARY
) -> list[dict[str, str]]:
    """Dựng lại summary từ mọi {metrics_dir}/*.json, sắp theo (tập, tên, biến thể)."""
    assert_v2_path(summary_path)
    rows: list[dict[str, str]] = []
    for path in sorted(metrics_dir.glob("*.json")):
        if path.name.endswith(".gec.json"):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"File chỉ số hỏng: {path} ({exc.msg}).") from exc
        rows.extend(summary_rows(record, path))
    order = {name: k for k, name in enumerate(VARIANTS)}
    rows.sort(key=lambda r: (r["split"], r["run"], order.get(r["variant"], len(order))))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


# CLI


def _load_config(path: Path | None, factory: Callable[..., Any], lang: str | None = None) -> Any:
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"Không đọc được cấu hình {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EvaluationError(f"{path} phải là một JSON object.")
    if set(data) <= set(LANGS) and data:
        if lang not in data or not isinstance(data[lang], dict):
            raise EvaluationError(f"{path}: thiếu cấu hình cho ngôn ngữ {lang!r}.")
        data = data[lang]
    try:
        return factory(**data)
    except TypeError as exc:
        raise EvaluationError(f"{path}: {exc}") from exc


def collect_pred_files(
    paths: Iterable[Path], pred_dir: Path | None, pattern: str
) -> list[PredFile]:
    files = list(paths)
    if pred_dir is not None:
        if not pred_dir.is_dir():
            raise EvaluationError(f"Không tìm thấy thư mục {pred_dir}.")
        files += sorted(pred_dir.glob(pattern))
    if not files:
        raise EvaluationError("Không có file dự đoán nào (dùng --pred hoặc --pred_dir).")
    parsed = [parse_pred_file(path) for path in dict.fromkeys(files)]
    stems = Counter(p.stem for p in parsed)
    duplicated = sorted(stem for stem, count in stems.items() if count > 1)
    if duplicated:
        raise EvaluationError(f"Hai file dự đoán trùng tên, file chỉ số sẽ đè nhau: {duplicated}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=sorted(GOLD_SPLITS))
    parser.add_argument("--pred", type=Path, nargs="*", default=[], help="File dự đoán.")
    parser.add_argument("--pred_dir", type=Path, default=None)
    parser.add_argument("--glob", default="*.jsonl", help="Mẫu tên file trong --pred_dir.")
    parser.add_argument(
        "--gold", default=None, help="Gold thay cho mặc định của tập; '{lang}' được thay."
    )
    parser.add_argument("--terms", type=Path, default=DEFAULT_TERMS)
    parser.add_argument("--no_terms", action="store_true", help="Không chấm thuật ngữ.")
    parser.add_argument("--variants", nargs="*", default=["raw"], choices=VARIANTS[1:])
    parser.add_argument(
        "--prompt", type=Path, nargs="*", default=[], help="Prompt để nhận diện lặp prompt."
    )
    parser.add_argument("--postprocess_config", type=Path, default=None)
    parser.add_argument("--guard_config", type=Path, default=None)
    parser.add_argument(
        "--lexicon", type=Path, default=None, help="Từ điển cho cổng từ vựng, mỗi dòng một từ."
    )
    parser.add_argument("--kenlm", type=Path, default=None, help="Mô hình KenLM cho cổng từ vựng.")
    parser.add_argument("--metrics_dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--official_test", action="store_true")
    parser.add_argument(
        "--protocol_repo",
        type=Path,
        default=provenance.PROTOCOL_REPO,
        help="Repo chứa docs/eval_protocol_v2.md và docs/eval_protocol_v2.sha256.",
    )
    parser.add_argument("--access_log", type=Path, default=ACCESS_LOG)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    split = GOLD_SPLITS[args.split]
    try:
        for path in (args.metrics_dir, args.summary, args.access_log):
            assert_v2_path(path)
        pred_files = collect_pred_files(args.pred, args.pred_dir, args.glob)
        gold_paths = {p.lang: split.gold_path(p.lang, args.gold) for p in pred_files}
        require_access(split, gold_paths, args.official_test)
        protocol = check_protocol(args.protocol_repo) if args.official_test else None

        lexicon = load_lexicon(args.lexicon) if args.lexicon else None
        processing = Processing(
            variants=tuple(args.variants),
            prompt_texts=tuple(p.read_text(encoding="utf-8") for p in args.prompt),
            lexicon=lexicon,
            lm_score=load_kenlm(args.kenlm) if args.kenlm else None,
            guard_inputs={
                "lexicon_file": display_path(args.lexicon) if args.lexicon else None,
                "lexicon_sha256": provenance.file_hash(args.lexicon) if args.lexicon else None,
                "kenlm_file": display_path(args.kenlm) if args.kenlm else None,
                "kenlm_sha256": provenance.stream_hash(args.kenlm) if args.kenlm else None,
            },
        )
        processing_by_lang = {
            lang: dataclasses.replace(
                processing,
                postprocess_config=_load_config(args.postprocess_config, PostprocessConfig, lang),
                guard_config=_load_config(args.guard_config, GuardConfig, lang),
            )
            for lang in {pred.lang for pred in pred_files}
        }

        if protocol is not None:
            log_test_access(args.access_log, split.name, protocol, pred_files,
                            gold_paths.values())
        for pred in pred_files:
            record = evaluate_file(
                pred,
                split,
                processing=processing_by_lang[pred.lang],
                gold_override=args.gold,
                terms_path=None if args.no_terms else args.terms,
                protocol=protocol,
            )
            out = write_record(record, args.metrics_dir)
            cer = {name: block["metrics"].get("cer") for name, block in record["variants"].items()}
            shown = ", ".join(f"{name} {format_pct(value)}" for name, value in cer.items())
            print(f"{pred.stem}: CER% {shown} -> {display_path(out)}")
        build_summary(args.metrics_dir, args.summary)
    except (EvaluationError, V1PathError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
