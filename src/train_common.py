"""Đọc dữ liệu, định dạng đầu vào và cung cấp vòng huấn luyện, checkpoint cùng manifest cho seq2seq và LLM."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from v2paths import RESULTS_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = 1
TRAINING_MANIFEST = "training_manifest.json"
DSC_CONFIG = "dsc_config.json"
DSC_WEIGHTS = "dsc.safetensors"
EXTRA_WEIGHTS = "trained_extra.safetensors"
BEST_INFO = "best_info.json"
STATE_FILE = "trainer_state.pt"

OCR, GEC, DIA = "ocr", "gec", "dia"
MODES = (OCR, GEC, DIA)
LANGS = ("vi", "en")
MODE_LANGS = {OCR: LANGS, GEC: LANGS, DIA: ("vi",)}
LLM_INSTRUCTIONS = {
    OCR: "Correct OCR errors [{lang}]:",
    GEC: "Correct grammar errors [{lang}]:",
    DIA: "Restore diacritics [{lang}]:",
}
CONTEXT_BYTES = 120
PLACEHOLDER_RE = re.compile(r"\d+(?:[.,]\d+)*")
PLACEHOLDER_TOKEN_RE = re.compile(r"<N(\d+)>")
TEST_FILE_RE = re.compile(r"(?:^|[^a-z])(?:test|scan)", re.IGNORECASE)
SELECTION_REFUSED_RE = re.compile(r"(?:^|[^a-z])(?:dev|val_?train)(?:[^a-z]|$)", re.IGNORECASE)
VAL_TRAIN_SPLIT = "val_train"
ROLES = ("train", "val", "curve")
MBART_ELLIPSIS = "<ell>"
MBART_DOUBLE_SPACE = "<dsp>"

# (nguồn, đích) tối đa theo token kể cả token đặc biệt; với ByT5 một byte là một token.
LENGTH_LIMITS = {
    "byt5": (320, 320),
    "t5": (256, 256),
    "mbart": (256, 256),
    "bart": (256, 256),
}
CONTEXT_SOURCE_LIMIT = {"byt5": 640}
QWEN_MAX_TOKENS = 384

DEFAULT_BUDGET = 160_000
DSC_BUDGET = 120_000
EFFECTIVE_BATCH = 64
WARMUP_FRACTION = 0.05
FINAL_LR_FRACTION = 0.10
MAX_GRAD_NORM = 1.0
EVAL_EVERY = 500
ADAMW_WEIGHT_DECAY = 0.01
MEGABATCH_FACTOR = 50

LR_GRIDS = {
    "byt5-base": (1e-4, 2e-4, 4e-4),
    "byt5-small": (1e-4, 2e-4, 4e-4),
    "byt5-small-dsc": (3e-4, 1e-3, 3e-3),
    "byt5-large": (5e-5, 1e-4, 2e-4),
    "mbart": (1e-5, 3e-5, 1e-4),
    "vn-spell": (5e-5,),
    "qwen-full": (1e-5, 2e-5, 5e-5),
    "qwen-lora": (1e-4, 2e-4, 4e-4),
}

CODE_FILES = (
    "src/train_common.py",
    "src/train_seq2seq.py",
    "src/train_llm.py",
    "src/dsc.py",
    "src/run_llm.py",
    "src/runner_v2.py",
    "src/provenance.py",
)
VERSION_PACKAGES = (
    "torch", "transformers", "tokenizers", "accelerate", "peft", "safetensors",
    "sentencepiece", "numpy", "jiwer",
)


# Dữ liệu


@dataclass(frozen=True)
class Example:
    id: str
    lang: str
    mode: str
    source: str
    target: str
    prev: str | None = None
    next: str | None = None
    noise: str | None = None


def context_text(value: Any) -> str | None:
    """Trường prev/next của datagen_v2 là {"source": chuỗi OCR, ...} hoặc None; chuỗi cũng được nhận."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("source")
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Ngữ cảnh phải là chuỗi hoặc dict có 'source', nhận {type(value).__name__}")
    return value


def strip_vi_diacritics(text: str) -> str:
    from metrics import strip_vi_diacritics as strip

    return strip(text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: mỗi dòng phải là JSON object")
            rows.append(row)
    return rows


def refuse_test_file(path: Path) -> None:
    """Huấn luyện và chọn checkpoint không bao giờ đọc test v1, test-B, scan hay file phụ của chúng."""
    if TEST_FILE_RE.search(Path(path).stem):
        raise ValueError(f"{path}: file test/scan không được dùng khi huấn luyện hay chọn checkpoint")


def refuse_selection_file(path: Path) -> None:
    """File dùng để chọn checkpoint chỉ là val: không test/scan, không dev v1 (cùng tài liệu với test),
    không val-train (mục 4.1, 5.8)."""
    refuse_test_file(path)
    if SELECTION_REFUSED_RE.search(Path(path).stem):
        raise ValueError(f"{path}: dev v1 và val-train không được dùng để chọn checkpoint")


def parse_data_spec(spec: str | Path) -> tuple[Path, str | None]:
    """`đường_dẫn@chế_độ` đặt chế độ mặc định cho các dòng không có trường mode."""
    text = str(spec)
    path, _, mode = text.rpartition("@")
    if path and mode in MODES:
        return Path(path), mode
    if path and re.fullmatch(r"[a-z]{2,4}", mode):
        raise ValueError(f"Chế độ không hợp lệ trong {text!r}; chọn trong {MODES}")
    return Path(text), None


def load_examples(
    specs: Sequence[str | Path],
    *,
    default_mode: str = OCR,
    langs: Sequence[str] = LANGS,
    splits: Sequence[str] | None = None,
    context: dict[str, dict[str, Any]] | None = None,
    limit: int | None = None,
    role: str = "train",
    skipped: Counter[str] | None = None,
) -> list[Example]:
    """Đọc JSONL thành ví dụ theo chế độ và ngôn ngữ, ghép ngữ cảnh và lọc các tập được phép."""
    if role not in ROLES:
        raise ValueError(f"Vai trò không hợp lệ: {role}")
    examples: list[Example] = []
    seen: set[str] = set()
    for spec in specs:
        path, file_mode = parse_data_spec(spec)
        if role == "val":
            refuse_selection_file(path)
        else:
            refuse_test_file(path)
        for row in read_jsonl(path):
            rid = str(row.get("id") or "")
            if not rid:
                raise ValueError(f"{path}: bản ghi thiếu id")
            if str(row.get("split") or "") == VAL_TRAIN_SPLIT and role != "curve":
                if role == "val":
                    raise ValueError(f"{rid}: bản ghi val-train không được dùng để chọn checkpoint")
                if skipped is not None:
                    skipped[VAL_TRAIN_SPLIT] += 1
                continue
            if rid in seen:
                raise ValueError(f"ID trùng giữa các file huấn luyện: {rid}")
            lang = str(row.get("lang") or "").lower()
            if lang not in langs:
                continue
            if splits is not None and str(row.get("split") or "") not in splits:
                continue
            mode = str(row.get("mode") or file_mode or default_mode)
            if mode not in MODES:
                raise ValueError(f"{rid}: chế độ không hợp lệ {mode!r}")
            if lang not in MODE_LANGS[mode]:
                raise ValueError(f"{rid}: chế độ {mode} không có ngôn ngữ {lang}")
            target = row.get("target")
            if not isinstance(target, str):
                raise ValueError(f"{rid}: thiếu target")
            source = strip_vi_diacritics(target) if mode == DIA else row.get("source")
            if not isinstance(source, str):
                raise ValueError(f"{rid}: thiếu source")
            extra = (context or {}).get(rid, row)
            seen.add(rid)
            examples.append(Example(
                id=rid, lang=lang, mode=mode,
                source=unicodedata.normalize("NFC", source),
                target=unicodedata.normalize("NFC", target),
                prev=context_text(extra.get("prev")), next=context_text(extra.get("next")),
                noise=None if row.get("noise") is None else str(row["noise"]).lower(),
            ))
            if limit is not None and len(examples) >= limit:
                return examples
    return examples


def val_mode_for(train_mode: str) -> str:
    """Chế độ mặc định của bản ghi val: dia khi huấn luyện strip→restore (RQ3b, val là đích val bỏ
    dấu, mục 5.7), còn lại là OCR (mọi mô hình kể cả GR-S2S được chọn trên val chế độ OCR)."""
    return DIA if train_mode == DIA else OCR


def mode_langs(mode: str, langs: Sequence[str]) -> list[str]:
    return [lang for lang in langs if lang in MODE_LANGS[mode]]


def curve_info(specs: Sequence[str | Path] | None, examples: Sequence[Example] | None
               ) -> dict[str, Any] | None:
    if not specs:
        return None
    return {"files": data_files(specs), "records": len(examples or ()),
            "use": "loss curve only, never used for selection"}


def load_context(path: Path | None) -> dict[str, dict[str, Any]] | None:
    """File phụ ngữ cảnh ({id, prev, next}) của val, như data/v2/val_context.jsonl."""
    if path is None:
        return None
    refuse_selection_file(path)
    return {str(row["id"]): row for row in read_jsonl(path)}


def examples_fingerprint(examples: Sequence[Example]) -> str:
    digest = hashlib.sha256()
    for ex in examples:
        payload = [ex.id, ex.lang, ex.mode, ex.source, ex.target, ex.prev, ex.next]
        digest.update(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def fraction_subset(examples: Sequence[Example], fraction: float) -> list[Example]:
    """Tập con cố định theo id: giữ ví dụ khi SHA-256 của id rơi vào phần đầu `fraction` của khoảng
    băm. Không phụ thuộc seed hay thứ tự file, nên các nhánh so cặp (A1, A2) thấy cùng tập con."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction phải thuộc (0; 1]")
    limit = fraction * 2**32
    return [ex for ex in examples
            if int(hashlib.sha256(ex.id.encode("utf-8")).hexdigest()[:8], 16) < limit]


def id_rank(example: Example) -> str:
    return hashlib.sha256(example.id.encode("utf-8")).hexdigest()


def mode_quota(examples: Sequence[Example], share: Mapping[str, float],
               total: int) -> list[Example]:
    """Lấy đủ total ví dụ theo tỷ lệ chế độ, xếp bằng SHA-256 của id và lặp lại nhóm khi thiếu."""
    if not share or any(not 0 < value < 1 for value in share.values()) or sum(share.values()) >= 1:
        raise ValueError("tỷ lệ mỗi chế độ phải thuộc (0; 1) và tổng nhỏ hơn 1")
    quotas = {mode: round(total * value) for mode, value in share.items()}
    groups: dict[str | None, list[Example]] = defaultdict(list)
    for ex in examples:
        groups[ex.mode if ex.mode in share else None].append(ex)
    quotas[None] = total - sum(quotas.values())
    chosen: list[Example] = []
    for key, need in quotas.items():
        pool = sorted(groups.get(key, []), key=id_rank)
        if need and not pool:
            raise ValueError(f"không có ví dụ cho chế độ {key or 'còn lại'}")
        chosen += [pool[index % len(pool)] for index in range(need)]
    return chosen


def composition(examples: Sequence[Example]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for ex in examples:
        counts[f"{ex.mode}_{ex.lang}"] += 1
    return dict(sorted(counts.items()))


# Định dạng


def mode_prefix(mode: str, lang: str) -> str:
    """Tiền tố seq2seq, 8 byte: 'ocr vi: '. Runner dùng `--prefix "ocr {lang}: "` cho cùng chuỗi."""
    if mode not in MODES:
        raise ValueError(f"Chế độ không hợp lệ: {mode}")
    return f"{mode} {lang}: "


def runner_prefix(mode: str) -> str:
    return f"{mode} {{lang}}: "


def number_placeholders(source: str) -> dict[str, str]:
    """Ánh xạ giá trị số -> placeholder theo thứ tự xuất hiện trong nguồn; chỉ đọc nguồn."""
    mapping: dict[str, str] = {}
    for match in PLACEHOLDER_RE.finditer(source):
        value = match.group(0)
        if value not in mapping:
            mapping[value] = f"<N{len(mapping)}>"
    return mapping


def apply_placeholders(text: str, mapping: dict[str, str]) -> str:
    """Thay số có trong ánh xạ; số không có trong ánh xạ (chỉ xuất hiện ở đích) giữ nguyên."""
    return PLACEHOLDER_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def restore_placeholders(text: str, mapping: dict[str, str]) -> str:
    """Trả placeholder về giá trị; placeholder lạ (mô hình sinh thừa) giữ nguyên để guard và đánh giá
    thấy được."""
    reverse = {token: value for value, token in mapping.items()}
    return PLACEHOLDER_TOKEN_RE.sub(lambda m: reverse.get(m.group(0), m.group(0)), text)


def clip_bytes(text: str, limit: int, *, from_end: bool) -> str:
    """Giữ tối đa `limit` byte UTF-8 đầu (hoặc cuối) mà không cắt giữa một ký tự."""
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    piece = data[-limit:] if from_end else data[:limit]
    return piece.decode("utf-8", errors="ignore")


def line_with_context(line: str, prev: str | None, next_: str | None) -> str:
    prev_part = clip_bytes((prev or "").strip(), CONTEXT_BYTES, from_end=True)
    next_part = clip_bytes((next_ or "").strip(), CONTEXT_BYTES, from_end=False)
    return f"{line}\n{prev_part}\n{next_part}"


@dataclass(frozen=True)
class Formatted:
    source: str
    target: str
    placeholders: dict[str, str] = field(default_factory=dict)


def _model_line(example: Example) -> tuple[str, str, dict[str, str]]:
    line = example.source.strip()
    target = example.target.strip()
    mapping: dict[str, str] = {}
    if example.mode == GEC:
        mapping = number_placeholders(line)
        line = apply_placeholders(line, mapping)
        target = apply_placeholders(target, mapping)
    return line, target, mapping


def format_seq2seq(
    example: Example, *, context: bool = False, prefix: bool = True
) -> Formatted:
    """Đầu vào seq2seq: NFC(tiền tố + dòng), cùng chuỗi với format_input của run_seq2seq_vi."""
    line, target, mapping = _model_line(example)
    if context:
        line = line_with_context(line, example.prev, example.next)
    head = mode_prefix(example.mode, example.lang) if prefix else ""
    return Formatted(
        unicodedata.normalize("NFC", head + line), unicodedata.normalize("NFC", target), mapping
    )


def llm_template(mode: str, lang: str) -> str:
    """Prompt file cho run_llm: lệnh ngắn cố định có thẻ ngôn ngữ, rồi dòng nguồn."""
    return LLM_INSTRUCTIONS[mode].format(lang=lang) + "\n{source}"


def format_llm(example: Example, *, context: bool = False) -> tuple[str, Formatted]:
    """(template, nội dung thay vào {source}) cho run_llm.chat_training_example."""
    line, target, mapping = _model_line(example)
    if context:
        line = line_with_context(line, example.prev, example.next)
    return llm_template(example.mode, example.lang), Formatted(line, target, mapping)


def mbart_protect(text: str) -> str:
    """mBART-50 (SentencePiece, NFKC) đổi '…' thành '...' và gộp khoảng trắng kép; ánh xạ trước khi
    tách từ và đảo lại sau khi giải mã để khứ hồi không mất ký tự."""
    return text.replace("…", MBART_ELLIPSIS).replace("  ", f" {MBART_DOUBLE_SPACE} ")


def mbart_restore(text: str) -> str:
    text = re.sub(rf" ?{re.escape(MBART_DOUBLE_SPACE)} ?", "  ", text)
    return text.replace(MBART_ELLIPSIS, "…")


# Lô theo độ dài


def length_grouped_batches(
    lengths: Sequence[int], batch_size: int, rng: random.Random, megabatch: int = MEGABATCH_FACTOR
) -> list[list[int]]:
    """Như LengthGroupedSampler: xáo, chia khối batch_size × megabatch, sắp giảm dần theo độ dài
    trong khối rồi cắt lô; lô dài nhất đưa lên đầu để lỗi hết bộ nhớ xảy ra ngay."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    block = batch_size * megabatch
    batches = []
    for start in range(0, len(order), block):
        chunk = sorted(order[start : start + block], key=lambda i: -lengths[i])
        batches.extend(chunk[k : k + batch_size] for k in range(0, len(chunk), batch_size))
    if batches:
        longest = max(range(len(batches)), key=lambda b: max(lengths[i] for i in batches[b]))
        batches[0], batches[longest] = batches[longest], batches[0]
    return batches


class BatchStream:
    """Dòng micro-batch vô hạn qua các epoch; thứ tự chỉ phụ thuộc (seed, epoch), lưu và nạp được."""

    def __init__(
        self, lengths: Sequence[int], batch_size: int, seed: int, *, group_by_length: bool = True
    ) -> None:
        if not lengths:
            raise ValueError("Không có ví dụ huấn luyện")
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.group_by_length = group_by_length
        self.epoch = 0
        self.position = 0
        self.examples_seen = 0
        self._batches: list[list[int]] | None = None

    def _epoch_batches(self) -> list[list[int]]:
        if self._batches is None:
            rng = random.Random(self.seed * 1_000_003 + self.epoch)
            if self.group_by_length:
                self._batches = length_grouped_batches(self.lengths, self.batch_size, rng)
            else:
                order = list(range(len(self.lengths)))
                rng.shuffle(order)
                self._batches = [
                    order[k : k + self.batch_size] for k in range(0, len(order), self.batch_size)
                ]
        return self._batches

    def next(self) -> list[int]:
        batches = self._epoch_batches()
        if self.position >= len(batches):
            self.epoch += 1
            self.position = 0
            self._batches = None
            batches = self._epoch_batches()
        batch = batches[self.position]
        self.position += 1
        self.examples_seen += len(batch)
        return batch

    @property
    def epochs_completed(self) -> float:
        return self.examples_seen / len(self.lengths)

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "position": self.position, "examples_seen": self.examples_seen}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.epoch = int(state["epoch"])
        self.position = int(state["position"])
        self.examples_seen = int(state["examples_seen"])
        self._batches = None


def total_steps(
    n_examples: int,
    effective_batch: int,
    *,
    budget_examples: int | None = None,
    epochs: float | None = None,
    max_examples: int | None = None,
) -> tuple[int, int]:
    """(số bước, số ví dụ dự kiến). Ngân sách theo ví dụ (mục 5.8) hoặc theo epoch có trần (RQ3b)."""
    if (budget_examples is None) == (epochs is None):
        raise ValueError("Chọn đúng một trong budget_examples và epochs")
    examples = budget_examples if budget_examples is not None else math.ceil(epochs * n_examples)
    if max_examples is not None:
        examples = min(examples, max_examples)
    if examples < 1:
        raise ValueError("Ngân sách phải ≥ 1 ví dụ")
    return math.ceil(examples / effective_batch), examples


# Lịch, bộ tối ưu, độ chính xác


def lr_multiplier(step: int, steps: int, warmup_fraction: float = WARMUP_FRACTION,
                  final_fraction: float = FINAL_LR_FRACTION) -> float:
    """Hệ số learning rate cho bước thứ `step` (đếm từ 0): warmup tuyến tính rồi giảm tuyến tính về
    final_fraction ở bước cuối."""
    warmup = max(1, round(warmup_fraction * steps))
    if step < warmup:
        return (step + 1) / warmup
    span = max(1, steps - warmup - 1)
    progress = min(1.0, (step - warmup) / span)
    return 1.0 - (1.0 - final_fraction) * progress


def make_scheduler(optimizer: Any, steps: int):
    from torch.optim.lr_scheduler import LambdaLR

    return LambdaLR(optimizer, lambda step: lr_multiplier(step, steps))


def is_no_decay(name: str, param: Any, exempt: set[int]) -> bool:
    lowered = name.lower()
    return (
        id(param) in exempt or param.dim() < 2 or "norm" in lowered or lowered.endswith(".bias")
    )


def make_optimizer(
    named_params: Iterable[tuple[str, Any]],
    name: str,
    lr: float,
    weight_decay: float,
    no_decay_params: Iterable[Any] = (),
):
    """AdamW (weight decay trừ bias, norm và kernel tích chập S) hoặc Adafactor của nhánh A với
    scale_parameter=False, relative_step=False, warmup_init=False (mục 5.5)."""
    import torch

    params = [(n, p) for n, p in named_params if p.requires_grad]
    if not params:
        raise ValueError("Không có tham số nào được huấn luyện")
    if name == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(
            [p for _, p in params], lr=lr, scale_parameter=False, relative_step=False,
            warmup_init=False, weight_decay=weight_decay,
        )
    if name != "adamw":
        raise ValueError(f"Bộ tối ưu không hỗ trợ: {name}")
    exempt = {id(p) for p in no_decay_params}
    decay = [p for n, p in params if not is_no_decay(n, p, exempt)]
    rest = [p for n, p in params if is_no_decay(n, p, exempt)]
    groups = [g for g in (
        {"params": decay, "weight_decay": weight_decay},
        {"params": rest, "weight_decay": 0.0},
    ) if g["params"]]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def optimizer_state_dtypes(optimizer: Any) -> list[str]:
    """Kiểu số của mọi tensor số thực trong trạng thái bộ tối ưu (mục 9.3: fp32 kể cả khi bf16
    autocast); rỗng khi chưa có bước nào."""
    import torch

    found = {
        str(value.dtype).replace("torch.", "")
        for state in optimizer.state.values() for value in state.values()
        if torch.is_tensor(value) and value.is_floating_point()
    }
    return sorted(found)


def resolve_precision(precision: str) -> str:
    """Chọn bf16 khi GPU hỗ trợ, còn lại dùng fp32 để tránh NaN của họ T5 ở fp16."""
    import torch

    if precision in ("bf16", "fp32"):
        if precision == "bf16" and torch.cuda.is_available() and not bf16_supported():
            raise ValueError("GPU này không hỗ trợ bf16; dùng --precision fp32")
        return precision
    if precision != "auto":
        raise ValueError(f"Độ chính xác không hỗ trợ: {precision}")
    return "bf16" if torch.cuda.is_available() and bf16_supported() else "fp32"


def resolve_device_precision(precision: str, device: Any) -> str:
    """Như resolve_precision cho CUDA; trên CPU 'auto' là fp32 và bf16 chỉ khi yêu cầu tường minh."""
    import torch

    if torch.device(device).type != "cuda":
        if precision not in ("auto", "bf16", "fp32"):
            raise ValueError(f"Độ chính xác không hỗ trợ: {precision}")
        return "fp32" if precision == "auto" else precision
    return resolve_precision(precision)


def bf16_supported() -> bool:
    import torch

    return (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability()[0] >= 8
    )


def autocast_context(precision: str, device: Any):
    import torch

    if precision == "bf16":
        return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16)
    return nullcontext()


def plan_lr_grid(key: str) -> tuple[float, ...]:
    return LR_GRIDS.get(key, ())


# Seed và RNG


def set_seed(seed: int, deterministic: bool = True) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def prepare_determinism() -> None:
    """Phải gọi trước khi CUDA khởi tạo để cuBLAS cho kết quả lặp lại được."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def rng_state() -> dict[str, Any]:
    import numpy as np
    import torch

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# Đường dẫn và ghi file


def check_output_dir(path: Path) -> Path:
    """Đầu ra huấn luyện chỉ nằm dưới results/v2 hoặc ngoài repo."""
    resolved = Path(path).resolve()
    assert_v2_path(resolved)
    inside_repo = resolved == ROOT or ROOT in resolved.parents
    if inside_repo and not (resolved == RESULTS_V2 or RESULTS_V2 in resolved.parents):
        raise ValueError(f"{path}: trong repo chỉ được ghi dưới results/v2")
    return resolved


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    os.replace(temporary, path)


def replace_dir(source: Path, destination: Path) -> None:
    """Đổi tên source thành destination; bản cũ được đổi sang .old trước rồi mới xóa."""
    old = destination.with_name(destination.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if destination.exists():
        os.replace(destination, old)
    os.replace(source, destination)
    if old.exists():
        shutil.rmtree(old)


def fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


# Trọng số và DSC


def _wrapper_renames(model: Any) -> list[tuple[str, str]]:
    """Tiền tố tham số của module đã bọc bởi DSC -> tiền tố gốc (bỏ .linear / .dense)."""
    import dsc

    renames = []
    for name, module in model.named_modules():
        prefix = f"{name}." if name else ""
        if isinstance(module, dsc.ConvProjection):
            renames.append((f"{prefix}linear.", prefix))
        elif isinstance(module, dsc.ExtraFeedForward):
            renames.append((f"{prefix}dense.", prefix))
    return renames


def split_dsc_state(model: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """(trọng số gốc với tên như mô hình chưa gắn, trọng số DSC). Mô hình không gắn DSC trả về
    (state_dict, {})."""
    import dsc

    state = model.state_dict()
    own = dsc.dsc_state_dict(model)
    renames = _wrapper_renames(model)
    base = {}
    for key, value in state.items():
        if key in own:
            continue
        for wrapped, original in renames:
            if key.startswith(wrapped):
                key = original + key[len(wrapped):]
                break
        base[key] = value
    return base, own


def cast_state(state: dict[str, Any], dtype: Any) -> dict[str, Any]:
    return {
        key: value.detach().to(dtype) if value.is_floating_point() else value.detach()
        for key, value in state.items()
    }


def save_dsc(model: Any, directory: Path, state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Ghi dsc_config.json (nhánh, W, R, seed) và dsc.safetensors (fp32) vào directory."""
    import dsc
    from safetensors.torch import save_file

    info = dsc.attachment(model)
    if info is None:
        raise ValueError("Mô hình chưa gắn DSC")
    own = dsc.dsc_state_dict(model) if state is None else state
    if own:
        save_file(
            {k: v.detach().float().contiguous().cpu() for k, v in own.items()},
            str(Path(directory) / DSC_WEIGHTS),
        )
    config = dsc.describe(model)
    write_json(Path(directory) / DSC_CONFIG, config)
    return config


def read_dsc_config(path: str | Path | None) -> dict[str, Any] | None:
    if path is None or not Path(path).is_dir():
        return None
    config = Path(path) / DSC_CONFIG
    return json.loads(config.read_text(encoding="utf-8")) if config.is_file() else None


def attach_saved_dsc(model: Any, checkpoint: str | Path | None) -> dict[str, Any] | None:
    """Gắn lại nhánh DSC đã lưu cạnh checkpoint (A0–A2, A1-mlp, B2) và nạp trọng số của nó."""
    config = read_dsc_config(checkpoint)
    if config is None:
        return None
    import dsc
    from safetensors.torch import load_file

    arm = config["arm"]
    options = {"rank": int(config["rank"]), "seed": int(config["seed"])}
    if arm in dsc.BYT5_ARMS:
        options["window"] = int(config["window"])
    dsc.attach(model, arm, **options)
    weights = Path(checkpoint) / DSC_WEIGHTS
    expected = dsc.dsc_state_dict(model)
    if expected:
        if not weights.is_file():
            raise FileNotFoundError(f"Thiếu {weights}")
        dsc.load_dsc_state_dict(model, load_file(str(weights)))
    if dsc.added_parameters(model) != int(config["added_parameters"]):
        raise ValueError("Số tham số DSC sau khi nạp khác số đã ghi lúc huấn luyện")
    return dsc.describe(model)


def load_extra_weights(model: Any, checkpoint: str | Path) -> list[str]:
    """Nạp kernel tích chập đã huấn luyện (B1, B3, trained_extra.safetensors) vào mô hình nền trước
    khi gắn LoRA; trả về tên tham số đã nạp, rỗng khi checkpoint không có file đó."""
    import torch
    from safetensors.torch import load_file

    path = Path(checkpoint) / EXTRA_WEIGHTS
    if not path.is_file():
        return []
    state = load_file(str(path))
    params = dict(model.named_parameters())
    missing = sorted(set(state) - set(params))
    if missing:
        raise KeyError(f"Tham số không có trong mô hình: {missing[:3]}")
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value.to(params[name].dtype))
    return sorted(state)


# Vòng huấn luyện


@dataclass
class LoopConfig:
    steps: int
    grad_accum: int = 1
    eval_every: int = EVAL_EVERY
    state_every: int = 0
    log_every: int = 50
    max_grad_norm: float = MAX_GRAD_NORM
    early_stopping_patience: int = 0
    stop_after: int | None = None
    run_key: str = ""


@dataclass
class WorkDirs:
    root: Path

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def best(self) -> Path:
        return self.root / "best"

    @property
    def pending(self) -> Path:
        return self.root / "best.pending"


@dataclass
class LoopResult:
    step: int
    completed: bool
    best_step: int | None
    best_metric: float | None
    history: list[dict[str, Any]]
    log: list[dict[str, Any]]
    examples_seen: int
    epochs: float
    train_seconds: float
    eval_seconds: float
    stopped_early: bool
    resumed_from: int | None


def _sync(device: Any) -> None:
    import torch

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def trainable_named(model: Any) -> list[tuple[str, Any]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def save_state(
    work: WorkDirs, model: Any, optimizer: Any, scheduler: Any, stream: BatchStream,
    status: dict[str, Any],
) -> None:
    import torch

    temporary = fresh_dir(work.root / "state.tmp")
    torch.save({
        "trainable": {n: p.detach().cpu() for n, p in trainable_named(model)},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "stream": stream.state_dict(),
        "rng": rng_state(),
        "status": status,
    }, temporary / STATE_FILE)
    replace_dir(temporary, work.state)


def load_state(work: WorkDirs) -> dict[str, Any] | None:
    import torch

    for candidate in (work.state, work.state.with_name("state.old")):
        path = candidate / STATE_FILE
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=False)
    return None


def _promote_best(work: WorkDirs) -> None:
    if work.pending.exists():
        replace_dir(work.pending, work.best)


def _reconcile_best(work: WorkDirs, best_step: int | None) -> None:
    """Sau khi nạp trạng thái: giữ best.pending chỉ khi nó đúng là checkpoint tốt nhất đã ghi."""
    if not work.pending.exists():
        return
    info_path = work.pending / BEST_INFO
    pending_step = None
    if info_path.is_file():
        pending_step = json.loads(info_path.read_text(encoding="utf-8")).get("step")
    if best_step is not None and pending_step == best_step:
        replace_dir(work.pending, work.best)
    else:
        shutil.rmtree(work.pending)


def train_loop(
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    stream: BatchStream,
    collate: Callable[[list[int]], dict[str, Any]],
    loss_fn: Callable[[Any, dict[str, Any]], Any],
    count_targets: Callable[[dict[str, Any]], int],
    evaluate: Callable[[Any], dict[str, Any]],
    save_weights: Callable[[Any, Path], None],
    config: LoopConfig,
    work: WorkDirs,
    precision: str,
    device: Any,
    resume: bool = False,
    printer: Callable[[str], None] = print,
) -> LoopResult:
    """Vòng huấn luyện chung. loss_fn trả về tổng loss (không chia) của một micro-batch;
    evaluate trả về dict có khóa 'metric' (càng thấp càng tốt, ở đây là CER val)."""
    import torch

    if config.state_every and config.eval_every % config.state_every:
        raise ValueError("eval_every phải là bội của state_every để checkpoint tốt nhất khớp trạng thái")
    work.root.mkdir(parents=True, exist_ok=True)
    trainable = [p for _, p in trainable_named(model)]
    step = 0
    history: list[dict[str, Any]] = []
    log: list[dict[str, Any]] = []
    best_metric: float | None = None
    best_step: int | None = None
    stale_evals = 0
    train_seconds = eval_seconds = 0.0
    resumed_from = None

    state = load_state(work) if resume else None
    if state is not None:
        saved_key = state["status"].get("run_key")
        if saved_key != config.run_key:
            raise ValueError("Trạng thái đã lưu thuộc một cấu hình chạy khác; dùng thư mục tạm mới")
        named = dict(trainable_named(model))
        missing = set(named) ^ set(state["trainable"])
        if missing:
            raise ValueError(f"Trạng thái không khớp tham số được huấn luyện: {sorted(missing)[:3]}")
        with torch.no_grad():
            for name, value in state["trainable"].items():
                named[name].copy_(value)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        stream.load_state_dict(state["stream"])
        status = state["status"]
        step = int(status["step"])
        history = list(status["history"])
        log = list(status["log"])
        best_metric = status["best_metric"]
        best_step = status["best_step"]
        stale_evals = int(status["stale_evals"])
        train_seconds = float(status["train_seconds"])
        eval_seconds = float(status["eval_seconds"])
        set_rng_state(state["rng"])
        resumed_from = step
        _reconcile_best(work, best_step)
        printer(json.dumps({"event": "resume", "step": step}))
    else:
        if resume:
            printer(json.dumps({"event": "resume", "step": 0, "note": "no saved state"}))
        for stale in (work.state, work.pending, work.best):
            if stale.exists():
                shutil.rmtree(stale)

    def status_dict() -> dict[str, Any]:
        return {
            "step": step, "history": history, "log": log, "best_metric": best_metric,
            "best_step": best_step, "stale_evals": stale_evals,
            "train_seconds": train_seconds, "eval_seconds": eval_seconds,
            "run_key": config.run_key,
        }

    # Trạng thái lưu ở lần đánh giá kích hoạt dừng sớm: tiếp tục thì kết thúc luôn, không huấn luyện thêm.
    stopped_early = bool(config.early_stopping_patience
                         and stale_evals >= config.early_stopping_patience)
    window_loss = 0.0
    window_tokens = 0
    model.train()
    while step < config.steps and not stopped_early:
        _sync(device)
        started = time.perf_counter()
        micro = [collate(stream.next()) for _ in range(config.grad_accum)]
        tokens = sum(count_targets(batch) for batch in micro)
        if tokens == 0:
            raise RuntimeError("Lô không có token nhãn nào")
        step_loss = 0.0
        for batch in micro:
            with autocast_context(precision, device):
                loss_sum = loss_fn(model, batch)
            (loss_sum / tokens).backward()
            step_loss += float(loss_sum.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        _sync(device)
        train_seconds += time.perf_counter() - started
        if not math.isfinite(step_loss):
            raise FloatingPointError(f"Loss không hữu hạn ở bước {step}")
        window_loss += step_loss
        window_tokens += tokens
        if step % config.log_every == 0 or step == config.steps:
            entry = {
                "step": step, "loss": window_loss / max(1, window_tokens),
                "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm),
                "examples_seen": stream.examples_seen, "train_seconds": round(train_seconds, 3),
            }
            log.append(entry)
            printer(json.dumps({"event": "train", **entry}))
            window_loss, window_tokens = 0.0, 0
        evaluated = False
        if step % config.eval_every == 0 or step == config.steps:
            model.eval()
            started = time.perf_counter()
            # Giải mã val cùng autocast với huấn luyện để gần với suy luận bf16 chính thức.
            with autocast_context(precision, device):
                result = evaluate(model)
            _sync(device)
            eval_seconds += time.perf_counter() - started
            model.train()
            metric = float(result["metric"])
            entry = {"step": step, "examples_seen": stream.examples_seen, **result}
            history.append(entry)
            printer(json.dumps({"event": "eval", **{k: v for k, v in entry.items()
                                                    if not isinstance(v, (dict, list))}}))
            if best_metric is None or metric < best_metric:
                best_metric, best_step, stale_evals = metric, step, 0
                temporary = fresh_dir(work.root / "best.tmp")
                save_weights(model, temporary)
                write_json(temporary / BEST_INFO, {"step": step, "metric": metric})
                replace_dir(temporary, work.pending)
            else:
                stale_evals += 1
            evaluated = True
            if config.early_stopping_patience and stale_evals >= config.early_stopping_patience:
                stopped_early = True
        if config.state_every and (step % config.state_every == 0 or step == config.steps
                                   or stopped_early):
            save_state(work, model, optimizer, scheduler, stream, status_dict())
        if evaluated:
            _promote_best(work)
        if stopped_early:
            break
        if config.stop_after is not None and step >= config.stop_after:
            return LoopResult(step, False, best_step, best_metric, history, log,
                              stream.examples_seen, stream.epochs_completed, train_seconds,
                              eval_seconds, False, resumed_from)
    _promote_best(work)
    return LoopResult(step, True, best_step, best_metric, history, log, stream.examples_seen,
                      stream.epochs_completed, train_seconds, eval_seconds, stopped_early,
                      resumed_from)


# Đánh giá


def cer_summary(
    examples: Sequence[Example], predictions: Sequence[str]
) -> dict[str, Any]:
    """CER gộp trên mọi bản ghi val (chỉ số chọn checkpoint) và CER theo ô ngôn ngữ × nhiễu."""
    from metrics import corpus_cer

    if len(examples) != len(predictions):
        raise ValueError("Số dự đoán khác số bản ghi val")
    targets = [ex.target for ex in examples]
    cells: dict[str, list[int]] = defaultdict(list)
    for index, ex in enumerate(examples):
        cells[f"{ex.lang}_{ex.noise or 'all'}"].append(index)
    per_cell = {
        cell: 100.0 * corpus_cer([predictions[i] for i in rows], [targets[i] for i in rows])
        for cell, rows in sorted(cells.items())
    }
    overall = 100.0 * corpus_cer(list(predictions), targets)
    return {
        "metric": overall,
        "cer": overall,
        "cer_cells": per_cell,
        "cer_cell_mean": sum(per_cell.values()) / len(per_cell) if per_cell else None,
        "val_records": len(examples),
        "unchanged": sum(p == ex.source.strip() for p, ex in zip(predictions, examples)),
    }


def padding_tolerance(precision: str) -> float:
    return 2e-2 if precision == "bf16" else 1e-3


def check_padding(
    model: Any,
    collate: Callable[[list[int]], dict[str, Any]],
    loss_fn: Callable[[Any, dict[str, Any]], Any],
    lengths: Sequence[int],
    precision: str,
    device: Any,
) -> dict[str, Any]:
    """So loss của lô với từng ví dụ chạy riêng và dừng nếu token đệm ảnh hưởng quá ngưỡng."""
    import torch

    if len(lengths) < 2:
        return {"checked": False, "reason": "fewer than two examples"}
    short = min(range(len(lengths)), key=lambda i: (lengths[i], i))
    long_ = max(range(len(lengths)), key=lambda i: (lengths[i], -i))
    if lengths[short] == lengths[long_]:
        return {"checked": False, "reason": "all examples have the same length"}
    # Kiểm tra ở dtype trọng số chủ vì SDPA dưới bf16 chọn kernel khác nhau theo cách đệm lô.
    if precision == "bf16" and all(p.dtype == torch.float32 for p in model.parameters()
                                   if p.is_floating_point()):
        precision = "fp32"
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), autocast_context(precision, device):
            alone = float(loss_fn(model, collate([short]))) + float(loss_fn(model, collate([long_])))
            batched = float(loss_fn(model, collate([short, long_])))
    finally:
        model.train(was_training)
    difference = abs(batched - alone) / max(abs(alone), 1e-8)
    tolerance = padding_tolerance(precision)
    result = {
        "checked": True, "rows": [short, long_], "lengths": [lengths[short], lengths[long_]],
        "loss_alone": alone, "loss_batched": batched, "relative_difference": difference,
        "tolerance": tolerance, "precision": precision,
    }
    if not math.isfinite(difference) or difference > tolerance:
        raise RuntimeError(f"Kiểm tra mặt nạ thất bại: {json.dumps(result)}")
    return result


def loss_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Lô cố định theo độ dài giảm dần cho loss theo dõi (không phụ thuộc seed)."""
    order = eval_order(lengths)
    return [order[k : k + batch_size] for k in range(0, len(order), batch_size)]


def mean_loss(
    model: Any,
    collate: Callable[[list[int]], dict[str, Any]],
    loss_fn: Callable[[Any, dict[str, Any]], Any],
    count_targets: Callable[[dict[str, Any]], int],
    batches: Sequence[list[int]],
) -> dict[str, Any]:
    """Loss trung bình theo token nhãn trên val-train; chỉ để vẽ đường loss, không dùng để chọn."""
    import torch

    total, tokens = 0.0, 0
    with torch.no_grad():
        for indices in batches:
            batch = collate(indices)
            tokens += count_targets(batch)
            total += float(loss_fn(model, batch))
    return {"val_train_loss": total / max(1, tokens), "val_train_tokens": tokens}


def run_key(**parts: Any) -> str:
    """Khóa của một lần chạy (dữ liệu, công thức, seed) để từ chối tiếp tục từ trạng thái của lần khác."""
    from provenance import fingerprint

    return fingerprint(parts)


def eval_order(lengths: Sequence[int]) -> list[int]:
    return sorted(range(len(lengths)), key=lambda i: -lengths[i])


# Manifest


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain", "--", *CODE_FILES)
    return {"code_commit": run("rev-parse", "HEAD"), "code_dirty": bool(status) if status is not None
            else None}


def code_hashes() -> dict[str, str]:
    from provenance import file_hash

    return {name: file_hash(ROOT / name) for name in CODE_FILES if (ROOT / name).is_file()}


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for package in VERSION_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def device_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {"platform": platform.platform(), "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["capability"] = list(torch.cuda.get_device_capability(0))
        info["bf16_supported"] = bf16_supported()
    else:
        info["gpu"] = None
    return info


def data_files(specs: Sequence[str | Path]) -> list[dict[str, Any]]:
    from provenance import stream_hash

    rows = []
    for spec in specs:
        path, mode = parse_data_spec(spec)
        rows.append({"path": path.resolve().as_posix(), "name": path.name, "mode": mode,
                     "sha256": stream_hash(path), "bytes": path.stat().st_size})
    return rows


def parameter_counts(model: Any) -> dict[str, int]:
    import dsc

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "dsc_added": dsc.added_parameters(model)}


def build_manifest(
    *,
    kind: str,
    args: dict[str, Any],
    base_model: dict[str, Any],
    train: dict[str, Any],
    val: dict[str, Any],
    recipe: dict[str, Any],
    result: LoopResult,
    model: Any,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from provenance import fingerprint, kernel_environment

    best = next((row for row in result.history if row["step"] == result.best_step), None)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": base_model,
        "train_data": train,
        "val_data": val,
        "recipe": recipe,
        "args": args,
        "selection": {
            "rule": "lowest greedy CER on all val records, evaluated every eval_every steps",
            "best_step": result.best_step,
            "best_val_cer": result.best_metric,
            "best_eval": best,
        },
        "training": {
            "steps": result.step,
            "completed": result.completed,
            "stopped_early": result.stopped_early,
            "resumed_from_step": result.resumed_from,
            "examples_seen": result.examples_seen,
            "epochs": round(result.epochs, 4),
            "gpu_busy_train_seconds": round(result.train_seconds, 3),
            "gpu_busy_eval_seconds": round(result.eval_seconds, 3),
            "eval_history": result.history,
            "train_log": result.log,
        },
        "parameters": parameter_counts(model),
        "versions": package_versions(),
        "device": device_info(),
        **kernel_environment(),
        **git_state(),
        "code_sha256_lf": code_hashes(),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        **(extra or {}),
    }
    manifest["config_fingerprint"] = fingerprint({
        "kind": kind, "base_model": base_model, "train": train, "recipe": recipe,
    })
    return manifest


def finalize_output(best_dir: Path, output_dir: Path, manifest: dict[str, Any]) -> None:
    """Chép trọng số tốt nhất sang output_dir (thay nội dung cũ) và ghi manifest cạnh nó."""
    if not best_dir.is_dir():
        raise FileNotFoundError(f"Chưa có checkpoint tốt nhất ở {best_dir}")
    temporary = output_dir.with_name(output_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(best_dir, temporary)
    info = temporary / BEST_INFO
    if info.exists():
        info.unlink()
    write_json(temporary / TRAINING_MANIFEST, manifest)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    replace_dir(temporary, output_dir)


def jsonable_args(args: Any) -> dict[str, Any]:
    data = vars(args) if not isinstance(args, dict) else args
    return {k: (str(v) if isinstance(v, Path) else
                [str(x) for x in v] if isinstance(v, (list, tuple)) else v)
            for k, v in sorted(data.items())}
