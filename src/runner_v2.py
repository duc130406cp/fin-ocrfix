"""Quản lý tập dữ liệu, quyền truy cập test, độ dài sinh, dtype và điểm giải mã cho các runner."""

from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import provenance
from v2paths import RESULTS_V2, assert_v2_path

ROOT = Path(__file__).resolve().parents[1]
V2_PREDICTIONS = RESULTS_V2 / "predictions"
V2_LOGS = RESULTS_V2 / "logs"
NON_TEST_TAGS = frozenset({"train", "val", "dev", "val-train"})
NON_TEST_SUFFIXES = ("-train", "-val", "-dev")
T5_MODEL_TYPES = frozenset({"t5", "mt5", "umt5", "longt5"})
NO_FP16_FAMILIES = frozenset({"byt5", "t5"})
FAMILIES = ("byt5", "t5", "mbart", "bart", "qwen")
BYT5_VOCAB_SIZE = 384
BYT5_MAX_SOURCE = 320
BYT5_MAX_NEW_TOKENS = 384
MBART_CODES = {"vi": "vi_VN", "en": "en_XX"}
POSTPROCESS = {
    "applied_by": "evaluator",
    "module": "src/postprocess.py",
    "function": "clean_output",
    "runner_output": "decoded output after format cleanup only (NFC, whitespace, first line)",
}
SCORE_DECIMALS = 6
BY_LANG = "by_lang"
CELL_RE = re.compile(r"[a-z0-9]+")


def dataset_tag(data_path: Path) -> str:
    """Tên tập lấy từ tên file, bỏ tiền tố ngôn ngữ: vi_val.jsonl -> val, en_test_b -> test-b."""
    stem = re.sub(r"^(vi|en)[_-]", "", Path(data_path).stem.lower())
    tag = re.sub(r"[^a-z0-9.+]+", "-", stem).strip("-")
    return tag or "data"


def is_test_tag(tag: str) -> bool:
    """Mọi tập không phải train/val/dev đều coi là test (mặc định đóng)."""
    return not (tag in NON_TEST_TAGS or tag.endswith(NON_TEST_SUFFIXES))


def requires_official_test(data_paths: Iterable[Path]) -> list[Path]:
    return [path for path in data_paths if is_test_tag(dataset_tag(path))]


def group_by_lang(
    records: Sequence[dict[str, Any]], default_lang: str, tag: str
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Gom theo ngôn ngữ; không đọc nhãn nhiễu hay bất kỳ trường nào tính từ đích (mục 4.6)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        lang = str(rec.get("lang") or default_lang).lower()
        grouped[(lang, tag)].append(rec)
    return dict(grouped)


def system_tag(system: str, tag: str) -> str:
    return f"{system}-{tag}"


def write_cell_views(
    rows: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]], out_dir: Path,
    system: str, lang: str,
) -> list[Path]:
    """Chép dự đoán đã sinh sang các file theo ô noise mà evaluate_v2 đọc."""
    cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    noise_of = {str(rec["id"]): rec.get("noise") for rec in records}
    for row in rows:
        noise = noise_of.get(str(row["id"]))
        if noise is None:
            continue
        noise = str(noise).lower()
        if not CELL_RE.fullmatch(noise):
            raise ValueError(f"Nhãn noise không hợp lệ cho tên file: {noise!r}")
        cells[noise].append(row)
    paths = []
    for noise, cell_rows in sorted(cells.items()):
        path = out_dir / f"{system}_{lang}_{noise}.jsonl"
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cell_rows),
            encoding="utf-8", newline="\n",
        )
        paths.append(path)
    return paths


def gate_test_access(
    data_paths: Sequence[Path], official_test: bool, runner: str, details: dict[str, Any]
) -> dict[str, str] | None:
    """Từ chối tập test khi thiếu --official_test; có cờ thì kiểm tra giao thức, ghi nhật ký."""
    tests = requires_official_test(data_paths)
    if tests and not official_test:
        names = ", ".join(str(path) for path in tests)
        raise PermissionError(
            f"{names} là tập test; chỉ chạy với --official_test (giao thức v2, mục 12)."
        )
    if not official_test:
        return None
    protocol = provenance.verify_protocol()
    provenance.log_test_access({
        "tool": runner,
        "event": "start",
        "data_files": {display_path(path): provenance.file_hash(Path(path)) for path in data_paths},
        **protocol,
        **details,
    })
    return protocol


def log_test_outputs(
    protocol: dict[str, str] | None, runner: str, outputs: Sequence[Path]
) -> None:
    if protocol is None:
        return
    provenance.log_test_access({
        "tool": runner,
        "event": "done",
        "protocol_sha256": protocol["protocol_sha256"],
        "output_files": {
            display_path(path): provenance.file_hash(Path(path))
            for path in outputs if Path(path).is_file()
        },
    })


def display_path(path: Path) -> str:
    """Đường dẫn tương đối với repo dạng POSIX, để meta v2 giống nhau trên mọi máy."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_v2_dirs(out_dir: Path | None, log_dir: Path | None) -> tuple[Path, Path]:
    out_dir = out_dir or V2_PREDICTIONS
    log_dir = log_dir or V2_LOGS
    assert_v2_path(out_dir)
    assert_v2_path(log_dir)
    return out_dir, log_dir


def detect_family(config: Any) -> str:
    model_type = getattr(config, "model_type", None) or ""
    tokenizer_class = str(getattr(config, "tokenizer_class", None) or "").lower()
    if model_type in T5_MODEL_TYPES:
        vocab_size = getattr(config, "vocab_size", None)
        return "byt5" if "byt5" in tokenizer_class or vocab_size == BYT5_VOCAB_SIZE else "t5"
    if model_type == "mbart":
        # BARTpho (vn-spell-correction-small) dùng lớp MBart nhưng không có mã ngôn ngữ mBART-50.
        return "bart" if "bartpho" in tokenizer_class else "mbart"
    if model_type.startswith("qwen"):
        return "qwen"
    return "bart"


def family_dtype(family: str, dtype_arg: str):
    """bf16 trên GPU hỗ trợ bf16, còn lại fp32; không bao giờ tự chọn fp16, họ T5 cấm fp16."""
    import torch

    if dtype_arg == "fp16" and family in NO_FP16_FAMILIES:
        raise ValueError(f"Không chạy họ {family} ở float16; dùng --dtype auto, bf16 hoặc fp32.")
    explicit = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    if dtype_arg in explicit:
        return explicit[dtype_arg]
    if (
        torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
        and torch.cuda.get_device_capability()[0] >= 8
    ):
        return torch.bfloat16
    return torch.float32


def byt5_budget(line: str) -> int:
    return min(BYT5_MAX_NEW_TOKENS, math.ceil(1.25 * len(line.encode("utf-8"))) + 32)


def token_budget(n_tokens: int) -> int:
    return 2 * n_tokens + 16


def row_budgets(family: str, tokenizer, lines: Sequence[str]) -> list[int]:
    """max_new_tokens riêng cho từng dòng (tính trên dòng nguồn, không gồm tiền tố)."""
    if family == "byt5":
        return [byt5_budget(line) for line in lines]
    return [
        token_budget(len(tokenizer(line, add_special_tokens=False)["input_ids"])) for line in lines
    ]


def family_max_source(family: str, requested: int | None, fallback: int) -> int:
    if requested is not None:
        return requested
    return BYT5_MAX_SOURCE if family == "byt5" else fallback


CONTEXT_SUFFIX = "_context"
SET_AFFIX_RE = re.compile(r"^(?:vi|en)[_-]|[_-](?:vi|en)$")


def context_set_name(path: Path) -> str:
    """Tên tập của file dữ liệu hoặc file phụ ngữ cảnh: vi_val, val_vi, val_context -> val."""
    stem = Path(path).stem.lower().removesuffix(CONTEXT_SUFFIX)
    return SET_AFFIX_RE.sub("", stem)


def context_max_source(family: str) -> int | None:
    """Giới hạn nguồn khi có ngữ cảnh, như lúc huấn luyện (ByT5: 640 byte)."""
    from train_common import CONTEXT_SOURCE_LIMIT

    return CONTEXT_SOURCE_LIMIT.get(family)


def read_context(
    path: Path | None, records: Sequence[dict[str, Any]]
) -> dict[str, dict[str, Any]] | None:
    """File phụ ngữ cảnh {id, prev, next}, hoặc None khi bản ghi tự mang prev/next. Mọi bản ghi phải
    có ngữ cảnh (có thể rỗng): thiếu thì báo lỗi thay vì chạy như không có ngữ cảnh."""
    if path is None:
        missing = [str(rec["id"]) for rec in records if "prev" not in rec and "next" not in rec]
        context = None
        hint = "bản ghi không có prev/next; truyền --context_file"
    else:
        with Path(path).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        context = {str(row["id"]): row for row in rows}
        missing = [str(rec["id"]) for rec in records if str(rec["id"]) not in context]
        hint = f"{path} thiếu ngữ cảnh"
    if missing:
        raise ValueError(f"{hint}: {len(missing)} bản ghi, vd {missing[:3]}")
    return context


def context_pair(
    record: dict[str, Any], context: dict[str, dict[str, Any]] | None
) -> tuple[str | None, str | None]:
    from train_common import context_text

    extra = record if context is None else context[str(record["id"])]
    return context_text(extra.get("prev")), context_text(extra.get("next"))


def context_config(path: Path | None) -> dict[str, Any]:
    from provenance import file_hash
    from train_common import CONTEXT_BYTES

    return {
        "context": True, "context_bytes": CONTEXT_BYTES,
        "context_file": Path(path).name if path else None,
        "context_file_sha256": file_hash(path) if path else None,
    }


def resolve_prefix(prefix: str, lang: str) -> str:
    return prefix.replace("{lang}", lang)


def uses_mbart_mapping(manifest: dict[str, Any] | None) -> bool:
    """Chọn ánh xạ dấu ba chấm và khoảng trắng cho checkpoint mBART-50 đã huấn luyện."""
    if not manifest or manifest.get("kind") != "seq2seq":
        return False
    return (manifest.get("runner") or {}).get("family") == "mbart"


def mbart_generation_kwargs(tokenizer, lang: str) -> dict[str, int]:
    """mBART-50: src_lang = tgt_lang theo ngôn ngữ của dòng, ép token đầu ra là mã ngôn ngữ."""
    code = MBART_CODES[lang]
    token_id = tokenizer.convert_tokens_to_ids(code)
    if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
        raise ValueError(
            f"Tokenizer không có mã ngôn ngữ {code}: không phải mBART-50, kiểm tra --family."
        )
    tokenizer.src_lang = code
    tokenizer.tgt_lang = code
    return {"forced_bos_token_id": token_id}


def row_budget_criteria(budgets: Sequence[int], start: int):
    """Dừng từng dòng khi số token sinh thêm đạt ngân sách của dòng đó."""
    import torch
    from transformers import StoppingCriteria

    limits = list(budgets)

    class StopAtRowBudget(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            generated = input_ids.shape[1] - start
            return torch.tensor(
                [generated >= limit for limit in limits], dtype=torch.bool, device=input_ids.device
            )

    return StopAtRowBudget()


def score_recorder():
    """Ghi log-xác suất token được chọn sau các processor khác mà không đổi điểm số."""
    import torch
    from transformers import LogitsProcessor

    class ChosenTokenLogprob(LogitsProcessor):
        def __init__(self) -> None:
            self.steps: list[torch.Tensor] = []

        def __call__(self, input_ids, scores):
            self.steps.append(torch.log_softmax(scores.float(), dim=-1).max(dim=-1).values)
            return scores

        def matrix(self) -> list[list[float]]:
            if not self.steps:
                return []
            return torch.stack(self.steps, dim=1).cpu().tolist()

    return ChosenTokenLogprob()


def generation_extras(
    row_budgets: Sequence[int] | None, start: int, score_rows: list | None
) -> tuple[dict[str, Any], Any]:
    """Tham số generate cho ngân sách theo dòng và ghi điểm; trả về (kwargs, recorder)."""
    from transformers import LogitsProcessorList, StoppingCriteriaList

    kwargs: dict[str, Any] = {}
    if row_budgets:
        kwargs["max_new_tokens"] = max(row_budgets)
        kwargs["stopping_criteria"] = StoppingCriteriaList(
            [row_budget_criteria(row_budgets, start)]
        )
    recorder = score_recorder() if score_rows is not None else None
    if recorder is not None:
        kwargs["logits_processor"] = LogitsProcessorList([recorder])
    return kwargs, recorder


def stop_token_ids(model, tokenizer) -> set[int]:
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = tokenizer.eos_token_id
    return {token for token in (eos if isinstance(eos, list) else [eos]) if token is not None}


def valid_length(token_ids: Sequence[int], eos_ids: set[int], budget: int | None = None) -> int:
    """Số token thật của một dòng: đến hết EOS đầu tiên và không quá ngân sách của dòng."""
    length = len(token_ids)
    for index, token in enumerate(token_ids):
        if token in eos_ids:
            length = index + 1
            break
    return min(length, budget) if budget is not None else length


def line_stop_length(tokenizer, token_ids: Sequence[int], line_complete) -> int:
    """Vị trí dừng của tiêu chí dừng ở xuống dòng (token đầu tiên làm dòng đầu hoàn chỉnh)."""
    for index in range(len(token_ids)):
        if line_complete(tokenizer.decode(list(token_ids[: index + 1]), skip_special_tokens=True)):
            return index + 1
    return len(token_ids)


def char_ends(tokenizer, token_ids: Sequence[int], text: str) -> list[int]:
    """Vị trí ký tự kết thúc của từng token trong văn bản đã giải mã."""
    ends = []
    for index in range(len(token_ids)):
        prefix = tokenizer.decode(list(token_ids[: index + 1]), skip_special_tokens=True)
        ends.append(len(os.path.commonprefix([prefix, text])))
    return ends


def score_row(
    tokenizer, token_ids: Sequence[int], logprobs: Sequence[float], text: str
) -> dict[str, Any]:
    """Điểm của một dòng; char_end chỉ vị trí trong `text`, tức đầu ra giải mã trước khi runner
    làm sạch định dạng, để module rà soát gióng về dự đoán rồi gộp theo chỉnh sửa."""
    values = [round(float(value), SCORE_DECIMALS) for value in logprobs]
    total = sum(values)
    return {
        "text": text,
        "token_ids": list(token_ids),
        "logprobs": values,
        "char_end": char_ends(tokenizer, token_ids, text),
        "num_tokens": len(values),
        "sum_logprob": round(total, SCORE_DECIMALS),
        "mean_logprob": round(total / len(values), SCORE_DECIMALS) if values else None,
        "min_logprob": min(values) if values else None,
    }


def empty_score_row(reason: str) -> dict[str, Any]:
    return {
        "text": "", "token_ids": [], "logprobs": [], "char_end": [], "num_tokens": 0,
        "sum_logprob": 0.0, "mean_logprob": None, "min_logprob": None, "skipped": reason,
    }


def collect_scores(
    tokenizer, new_tokens: list[list[int]], logprobs: list[list[float]], texts: Sequence[str],
    eos_ids: set[int], budgets: Sequence[int] | None = None, line_complete=None,
) -> list[dict[str, Any]]:
    rows = []
    for index, (tokens, values, text) in enumerate(zip(new_tokens, logprobs, texts)):
        length = valid_length(tokens, eos_ids, budgets[index] if budgets else None)
        if line_complete is not None:
            length = line_stop_length(tokenizer, tokens[:length], line_complete)
        rows.append(score_row(tokenizer, tokens[:length], values[:length], text))
    return rows


def reorder_jsonl(path: Path, ids: Sequence[str]) -> None:
    """Sắp lại file JSONL theo thứ tự input; dòng ghi sau cùng của một ID được giữ (resume)."""
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows[str(json.loads(line)["id"])] = line
    missing = [rid for rid in ids if rid not in rows]
    if missing:
        raise RuntimeError(f"{path} thiếu {len(missing)} ID, vd {missing[:3]}")
    path.write_text("".join(rows[rid] + "\n" for rid in ids), encoding="utf-8", newline="\n")


def gec_source(source: str) -> tuple[str, dict[str, str]]:
    """Nguồn của chế độ ngữ pháp đúng như lúc huấn luyện (train_common._model_line): bỏ khoảng trắng
    hai đầu, thay số bằng placeholder <N0>, <N1>, …; trả về chuỗi và ánh xạ để trả số về sau khi sinh."""
    from train_common import apply_placeholders, number_placeholders

    line = source.strip()
    mapping = number_placeholders(line)
    return apply_placeholders(line, mapping), mapping


def restore_placeholders(prediction: str, mapping: dict[str, str]) -> str:
    from train_common import restore_placeholders as restore

    return restore(prediction, mapping) if mapping else prediction


def add_mode_argument(parser: Any) -> None:
    parser.add_argument(
        "--mode", choices=("ocr", "gec"), default="ocr",
        help="gec: chế độ ngữ pháp, số trong nguồn được thay bằng placeholder như lúc huấn luyện "
        "rồi trả lại sau khi sinh (chỉ với --v2, không cùng --context).",
    )


def check_v2_options(args: Any) -> None:
    """Ràng buộc chung giữa các cờ v2."""
    if getattr(args, "official_test", False) and not args.v2:
        raise ValueError("--official_test chỉ dùng cùng --v2.")
    if getattr(args, "mode", "ocr") == "gec" and (not args.v2 or getattr(args, "context", False)):
        raise ValueError("--mode gec chỉ dùng cùng --v2 và không cùng --context.")
    if args.save_scores and args.num_beams != 1:
        raise ValueError("--save_scores chỉ hỗ trợ giải mã tham lam (--num_beams 1).")
    if args.v2 and getattr(args, "noise", "all") != "all":
        raise ValueError("Ở --v2 runner không đọc nhãn nhiễu; bỏ --noise.")
