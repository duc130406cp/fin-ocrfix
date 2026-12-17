"""Selective Flash LLM layer: OpenAI-compatible client, temperature 0, SHA-256 disk cache.

The LLM never does arithmetic. It returns JSON (formula trees, prose-to-cell links, explanations)
and every number is checked in Python.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("FIN_LLM_CACHE", ROOT / "results/v3/cache/llm"))


def load_env(path: Path = ROOT / ".env") -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMClient:
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    cache_dir: Path = CACHE_DIR
    offline: bool = False
    usage: dict = field(default_factory=lambda: {"calls": 0, "cache_hits": 0, "prompt_tokens": 0,
                                                 "completion_tokens": 0, "seconds": 0.0})

    def __post_init__(self) -> None:
        load_env()
        self.model = self.model or os.environ.get("FIN_LLM_MODEL", "gpt-4.1-mini")
        self.base_url = self.base_url or os.environ.get("FIN_LLM_BASE_URL", "https://api.openai.com/v1")
        self.api_key = self.api_key or os.environ.get("FIN_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        self.offline = self.offline or os.environ.get("FIN_LLM_OFFLINE") == "1"

    def key(self, payload: dict) -> str:
        blob = json.dumps({"model": self.model, **payload}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def complete_json(self, system: str, user: str, schema: dict, name: str) -> dict:
        payload = {"system": system, "user": user, "schema": schema, "temperature": 0}
        digest = self.key(payload)
        path = self.cache_dir / digest[:2] / f"{digest}.json"
        if path.is_file():
            cached = json.loads(path.read_text(encoding="utf-8"))
            self.usage["cache_hits"] += 1
            self.usage["cached_prompt_tokens"] = (self.usage.get("cached_prompt_tokens", 0)
                                                  + (cached.get("prompt_tokens") or 0))
            self.usage["cached_completion_tokens"] = (self.usage.get("cached_completion_tokens", 0)
                                                      + (cached.get("completion_tokens") or 0))
            return cached["output"]
        if self.offline or not self.api_key:
            raise LLMUnavailable("LLM chưa cấu hình hoặc đang chạy offline và chưa có cache cho yêu cầu này.")
        import openai

        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=60, max_retries=1)
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=self.model, temperature=0,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema",
                                 "json_schema": {"name": name, "schema": schema, "strict": True}})
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            raise LLMUnavailable(f"LLM không phản hồi: {type(exc).__name__}") from exc
        seconds = time.perf_counter() - started
        output = json.loads(response.choices[0].message.content)
        usage = response.usage
        record = {"model": self.model, "request": payload, "output": output, "seconds": round(seconds, 3),
                  "prompt_tokens": usage.prompt_tokens if usage else None,
                  "completion_tokens": usage.completion_tokens if usage else None}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        self.usage["calls"] += 1
        self.usage["seconds"] = round(self.usage["seconds"] + seconds, 3)
        self.usage["prompt_tokens"] += record["prompt_tokens"] or 0
        self.usage["completion_tokens"] += record["completion_tokens"] or 0
        return output


FORMULA_SYSTEM = (
    "Bạn là kế toán viên kiểm toán BCTC Việt Nam. Cho một bảng (thường là bảng thuyết minh), hãy chỉ ra "
    "các dòng tổng và các dòng thành phần cộng/trừ thành dòng tổng. Chỉ dựa vào nhãn và cấu trúc, KHÔNG tính "
    "toán số liệu. Chỉ trả quan hệ chắc chắn (thường có dòng 'Tổng', 'Cộng', 'Total'). Bảng không có quan hệ "
    "cộng (thời gian khấu hao, tỷ lệ %, danh sách) thì trả formulas rỗng."
)
FORMULA_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["formulas"],
    "properties": {"formulas": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["total_row", "terms", "reason"],
        "properties": {
            "total_row": {"type": "integer"},
            "terms": {"type": "array", "items": {
                "type": "object", "additionalProperties": False, "required": ["row", "sign"],
                "properties": {"row": {"type": "integer"}, "sign": {"type": "integer", "enum": [1, -1]}}}},
            "reason": {"type": "string"}}}}},
}

CROSS_SYSTEM = (
    "Bạn đối chiếu đoạn văn thuyết minh với bảng số liệu BCTC. Với mỗi con số trong đoạn văn mô tả cùng chỉ "
    "tiêu với một ô trong bảng, trả về liên kết (prose_id, đoạn trích số nguyên văn, cell_id, hệ số đơn vị của "
    "số trong đoạn văn so với đơn vị bảng). KHÔNG so sánh hay tính toán; Python sẽ kiểm tra."
)
CROSS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["links"],
    "properties": {"links": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["prose_id", "quoted_number", "cell_id", "scale_to_table"],
        "properties": {"prose_id": {"type": "string"}, "quoted_number": {"type": "string"},
                       "cell_id": {"type": "string"}, "scale_to_table": {"type": "number"}}}}},
}

EXPLAIN_SYSTEM = (
    "Bạn viết giải thích kiểm toán ngắn gọn bằng tiếng Việt cho người dùng không chuyên. Chỉ dùng số liệu được "
    "cung cấp, không tự tính thêm. Mỗi nhóm lỗi 1-2 câu; kết thúc bằng một câu đánh giá mức sẵn sàng kiểm toán."
)
EXPLAIN_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["summary", "items"],
    "properties": {
        "summary": {"type": "string"},
        "items": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["equation_id", "explanation"],
            "properties": {"equation_id": {"type": "string"}, "explanation": {"type": "string"}}}}},
}


def table_prompt(table) -> str:
    lines = [f"table_id={table.table_id} section={table.section} unit={table.unit} x{table.unit_scale}",
             "row | code | label | values"]
    for row in table.rows:
        values = [c.corrected_text for c in row.cells if c.col_index >= 3]
        lines.append(f"{row.row_index} | {row.code or ''} | {row.label} | {' ; '.join(values)}")
    return "\n".join(lines)


def induce_formulas(client: LLMClient, table) -> list[dict]:
    rows = {row.row_index for row in table.rows}
    out = client.complete_json(FORMULA_SYSTEM, table_prompt(table), FORMULA_SCHEMA, "formulas")["formulas"]
    return [f for f in out if f["total_row"] in rows and f["terms"]
            and all(t["row"] in rows and t["row"] != f["total_row"] for t in f["terms"])]


def link_prose(client: LLMClient, prose_lines, tables) -> list[dict]:
    cells = {c.cell_id for t in tables for r in t.rows for c in r.cells if c.numeric_value is not None}
    ids = {p.id for p in prose_lines}
    user = "PROSE:\n" + "\n".join(f"{p.id}: {p.corrected_text}" for p in prose_lines)
    user += "\n\nTABLES (cell_id = <table_id>-r<row>-c<col>):\n" + "\n\n".join(table_prompt(t) for t in tables)
    links = client.complete_json(CROSS_SYSTEM, user, CROSS_SCHEMA, "links")["links"]
    return [link for link in links if link["prose_id"] in ids and link["cell_id"] in cells]


def explain(client: LLMClient, audit_result) -> dict:
    bad = [e for e in audit_result.equations if e.status != "pass"]
    facts = {"score": audit_result.audit_score.model_dump(),
             "issues": [{"equation_id": e.id, "formula": e.formula, "delta": e.delta, "status": e.status,
                         "trace": e.reasoning_trace} for e in bad[:40]],
             "findings": audit_result.findings[:20]}
    return client.complete_json(EXPLAIN_SYSTEM, json.dumps(facts, ensure_ascii=False), EXPLAIN_SCHEMA, "explain")
