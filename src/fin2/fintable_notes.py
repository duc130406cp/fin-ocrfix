"""Bộ kiểm tra bảng thuyết minh B09 và so sánh chi phí, độ chính xác."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fin2 import llm  # noqa: E402
from fin2.contracts import Cell, Table  # noqa: E402
from fin2.engine import audit, build_ledger, formula_instances, variants  # noqa: E402
from fin2.fintable import LOW_CONF, SEED, apply_case  # noqa: E402
from fin2.normalize import fold  # noqa: E402

OUT = ROOT / "data/v3/fintable_notes"
LLM_SYSTEMS = ("cascade", "cascade_verified", "cascade_numeric", "cascade_hybrid", "cascade_veto",
               "api_only")
SYSTEMS = ("rule_only", "rule_total_heuristic", "rule_sum_search", *LLM_SYSTEMS)
MODES = ("without_confidence", "oracle_confidence")
INPUT_USD_PER_MILLION = 0.40
OUTPUT_USD_PER_MILLION = 1.60
VERSION = 2

REPAIR_SYSTEM = (
    "Bạn kiểm tra bảng thuyết minh BCTC. Hãy tìm các ô số liệu sai và đề xuất giá trị số nguyên "
    "đúng dựa trên cấu trúc và số liệu của bảng. Chỉ trả các ô cần thay đổi; bảng sạch trả changes "
    "rỗng. Dùng đúng cell_id được cung cấp, không thay đổi nhãn hoặc đơn vị."
)
REPAIR_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["changes"],
    "properties": {"changes": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["cell_id", "corrected_value"],
        "properties": {"cell_id": {"type": "string"},
                       "corrected_value": {"type": "integer"}}}}},
}


NOTE_FORMULA_SYSTEM = (
    "Bạn là kế toán viên kiểm toán BCTC Việt Nam. Cho một bảng thuyết minh, hãy chỉ ra mọi dòng tổng hoặc "
    "tổng con và các dòng thành phần cộng/trừ thành nó, kể cả tổng con không ghi chữ 'Cộng' hay 'Tổng'. "
    "Dùng cả nhãn, thứ tự dòng và số liệu. Số liệu là kết quả OCR nên có thể có một vài ô bị đọc sai: "
    "quan hệ khớp ở các cột khác hoặc gần khớp vẫn được trả về. Không trả quan hệ cho bảng không cộng dồn "
    "(tỷ lệ %, thời gian, danh sách)."
)


def note_table_prompt(table: Table) -> str:
    numeric = numeric_cells(table)
    lines = [f"table_id={table.table_id} unit={table.unit}", "row | label | values"]
    for row in table.rows:
        values = [c.corrected_text for c in sorted(row.cells, key=lambda c: c.col_index)
                  if c.cell_id in numeric]
        lines.append(f"{row.row_index} | {row.label} | {' ; '.join(values)}")
    return "\n".join(lines)


def induce_note_formulas(client, table: Table) -> list[dict]:
    rows = {row.row_index for row in table.rows}
    out = client.complete_json(NOTE_FORMULA_SYSTEM, note_table_prompt(table), llm.FORMULA_SCHEMA,
                               "formulas")["formulas"]
    return [f for f in out if f["total_row"] in rows and f["terms"]
            and all(t["row"] in rows and t["row"] != f["total_row"] for t in f["terms"])]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def numeric_cells(table: Table) -> dict[str, Cell]:
    meta = {i for i, role in enumerate(table.column_roles) if role in ("label", "code", "note")}
    return {c.cell_id: c for r in table.rows for c in r.cells
            if c.numeric_value is not None and c.col_index not in meta}


def _match(total: dict, block: list[dict]) -> tuple[int, int] | None:
    """Columns that match exactly and columns compared; None when the rows do not line up."""
    if len(block) < 2 or not all(block) or not any(total.values()):
        return None
    if not any(v for row in block for v in row.values()):
        return None
    columns = [col for col in total if all(col in row for row in block)]
    if len(columns) < len(total) or any(set(row) - set(total) for row in block):
        return None
    return sum(total[col] == sum(row[col] for row in block) for col in columns), len(columns)


def scan_sums(table: Table, partial: bool) -> list[dict]:
    """Contiguous sums and sums of the subtotals found before them.

    A relation that holds in every column closes the region above it. With partial=True a block
    that matches in at least half of two or more columns is also returned, as a candidate whose
    other columns may hold a misread cell; it does not close the region.
    """
    cells = numeric_cells(table)
    values = [{c.col_index: c.numeric_value for c in r.cells if c.cell_id in cells} for r in table.rows]
    found, boundary, subtotals = [], 0, []

    def add(end: int, rows: list[int], reason: str) -> None:
        found.append({"total_row": table.rows[end].row_index,
                      "terms": [{"row": table.rows[i].row_index, "sign": 1} for i in rows],
                      "reason": reason})

    for end, total in enumerate(values):
        if not total:
            continue
        candidate = None
        for start in range(end - 2, boundary - 1, -1):
            result = _match(total, values[start:end])
            if result is None:
                continue
            hits, compared = result
            if hits == compared:
                candidate = ("full", list(range(start, end)))
                break
            if partial and compared > 1 and hits * 2 >= compared and candidate is None:
                candidate = ("partial", list(range(start, end)))
        if candidate is None and len(subtotals) >= 2:
            result = _match(total, [values[i] for i in subtotals])
            if result and result[0] == result[1]:
                candidate = ("full", list(subtotals))
        if candidate is None:
            continue
        kind, rows = candidate
        add(end, rows, "Tổng khớp ở mọi cột" if kind == "full"
            else "Tổng khớp ở phần lớn các cột, cột còn lại có thể có ô đọc sai")
        if kind == "full":
            subtotals = [end] if rows == subtotals else [*subtotals, end]
            boundary = end + 1
    return found


def discover_relations(table: Table) -> list[dict]:
    """Ground truth on the clean text layer: exact sums in every column, zero-only blocks excluded."""
    return scan_sums(table, partial=False)


def sum_search_formulas(table: Table) -> list[dict]:
    """Rule baseline on the observed table: exact sums plus partial-match candidates."""
    return scan_sums(table, partial=True)


def hybrid_formulas(table: Table, page: int, llm_formulas: list[dict]) -> list[dict]:
    """Rule candidates that hold in every column, plus partial matches the LLM also proposes."""
    proposed = {formula_key(f) for f in llm_formulas}
    ledger = build_ledger([(page, table)])
    kept = []
    for formula in sum_search_formulas(table):
        insts = formula_instances(ledger, [(page, table)], {table.table_id: [formula]})
        if all(i.evaluate(ledger.values)[2] == 0 for i in insts) or formula_key(formula) in proposed:
            kept.append(formula)
    return kept + verified_formulas(table, page, llm_formulas)


def veto_formulas(table: Table, page: int, llm_formulas: list[dict]) -> list[dict]:
    """Rule formulas; partial-match candidates are dropped when the LLM sees no additive structure."""
    rules = sum_search_formulas(table)
    if llm_formulas:
        return rules
    ledger = build_ledger([(page, table)])
    return [f for f in rules
            if all(i.evaluate(ledger.values)[2] == 0
                   for i in formula_instances(ledger, [(page, table)], {table.table_id: [f]}))]


def heuristic_formulas(table: Table) -> list[dict]:
    start = 0
    formulas = []
    for end, row in enumerate(table.rows):
        if fold(row.label).strip().startswith(("cong", "tong cong", "tong", "total")):
            if end - start >= 2:
                formulas.append({"total_row": row.row_index,
                                 "terms": [{"row": r.row_index, "sign": 1}
                                           for r in table.rows[start:end]],
                                 "reason": "Nhãn tổng và các dòng liên tiếp phía trên"})
            start = end + 1
    return formulas


def verified_formulas(table: Table, page: int, formulas: list[dict]) -> list[dict]:
    """Keep formulas that hold exactly in at least one value column of a multi-column table.

    A single OCR error breaks one column only, so a relation that fails everywhere is more likely
    a wrong formula than a misread cell.
    """
    unique = list({formula_key(f): f for f in formulas}.values())
    ledger = build_ledger([(page, table)])
    kept = []
    for formula in unique:
        insts = formula_instances(ledger, [(page, table)], {table.table_id: [formula]})
        if not insts:
            continue
        if len(insts) == 1 or any(i.evaluate(ledger.values)[2] == 0 for i in insts):
            kept.append(formula)
    return kept


def extract_document(pdf: Path) -> list[tuple[int, Table]]:
    import pymupdf

    from fin2.pipeline import parse_words, pdf_words
    from fin2.triage import classify_pdf_page

    tables = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            kind, section = classify_pdf_page(page)
            if kind != "digital" or section != "B09":
                continue
            scale = 2.0
            parsed = parse_words(pdf.stem, page.number + 1, pdf_words(page, scale),
                                 width=int(page.rect.width * scale),
                                 height=int(page.rect.height * scale), kind=kind,
                                 engine="pdf-text", builder="digital", page_text=page.get_text())
            tables.extend((page.number + 1, t) for t in parsed.tables if t.section == "B09")
    return tables


def command_build(args: argparse.Namespace) -> int:
    out = Path(args.data_dir)
    with Path(args.sources).open(encoding="utf-8-sig", newline="") as handle:
        sources = {r["doc_id"]: r for r in csv.DictReader(handle)}
    rng = random.Random(SEED)
    candidates, plain, documents = [], [], []
    for pdf in sorted(Path(args.pdf_dir).glob("*.pdf")):
        split = sources.get(pdf.stem, {}).get("split")
        if split not in args.splits.split(","):
            continue
        kept, unrelated = [], []
        tables = extract_document(pdf)
        for page, table in tables:
            cells = numeric_cells(table)
            n_rows = sum(any(c.cell_id in cells for c in r.cells) for r in table.rows)
            if n_rows < 4:
                continue
            relations = discover_relations(table)
            item = {"table_id": f"{pdf.stem}-{table.table_id}", "doc_id": pdf.stem,
                    "split": split, "page": page, "table": table.model_dump(),
                    "ground_truth": relations, "numeric_rows": n_rows}
            (kept if relations else unrelated).append(item)
        documents.append({"doc_id": pdf.stem, "split": split, "b09_tables": len(tables),
                          "eligible_tables": len(kept), "tables_without_sums": len(unrelated)})
        rng.shuffle(kept)
        rng.shuffle(unrelated)
        if kept or unrelated:
            digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
            candidates.extend({**item, "pdf_sha256": digest} for item in kept[:3])
            plain.extend({**item, "pdf_sha256": digest} for item in unrelated[:1])
    rng.shuffle(candidates)
    rng.shuffle(plain)
    selected = []
    for split in args.splits.split(","):
        selected += [item for item in candidates if item["split"] == split][:args.per_split]
        selected += [item for item in plain if item["split"] == split][:args.per_split // 3]
    selected.sort(key=lambda item: item["table_id"])
    (out / "tables").mkdir(parents=True, exist_ok=True)
    for old in (out / "tables").glob("*.json"):
        old.unlink()
    for item in selected:
        write_json(out / "tables" / f"{item['table_id']}.json", item)
    report = {"version": VERSION, "seed": SEED, "tables": len(selected),
              "by_split": dict(Counter(item["split"] for item in selected)),
              "documents": documents,
              "protocol": "train là tập dev để chọn hệ thống; heldout và test chỉ chấm hệ thống đã chọn, một lần",
              "relation_policy": ("Tổng liên tiếp hoặc tổng của các tổng con, khớp chính xác ở mọi "
                                  "cột; bỏ khối toàn số không; ô thiếu không coi là số không"),
              "plain_tables": "Bảng không có tổng chỉ tạo ca sạch, dùng để đo báo nhầm"}
    write_json(out / "build_report.json", report)
    print(json.dumps({k: report[k] for k in ("tables", "by_split")}, ensure_ascii=False))
    return 0


def make_cases(payloads: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    cases = []
    for payload in sorted(payloads, key=lambda p: p["table_id"]):
        if not payload["ground_truth"]:
            cases.append({"case_id": f"{payload['table_id']}-plain-0", "table_id": payload["table_id"],
                          "doc_id": payload["doc_id"], "split": payload["split"], "kind": "plain",
                          "injections": []})
            continue
        table = Table.model_validate(payload["table"])
        rows = {f["total_row"] for f in payload["ground_truth"]}
        rows.update(t["row"] for f in payload["ground_truth"] for t in f["terms"])
        cells = numeric_cells(table)
        eligible = sorted(c.cell_id for r in table.rows if r.row_index in rows for c in r.cells
                          if c.cell_id in cells and variants(c, c.numeric_value))
        if len(eligible) < 2:
            raise ValueError("Không đủ ô để tạo ca hai lỗi")
        for index, kind in enumerate(("clean", "single", "single", "double")):
            picked = rng.sample(eligible, {"clean": 0, "single": 1, "double": 2}[kind])
            injections = []
            for cid in picked:
                cell = cells[cid]
                value, rule = rng.choice(sorted(variants(cell, cell.numeric_value)))
                injections.append({"cell_id": cid, "original": cell.numeric_value,
                                   "corrupted": value, "rule": rule, "ocr_conf": LOW_CONF})
            cases.append({"case_id": f"{payload['table_id']}-{kind}-{index}",
                          "table_id": payload["table_id"], "doc_id": payload["doc_id"],
                          "split": payload["split"], "kind": kind, "injections": injections})
    return cases


def load_payloads(directory: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((directory / "tables").glob("*.json"))}


def command_inject(args: argparse.Namespace) -> int:
    out = Path(args.data_dir)
    cases = make_cases(list(load_payloads(out).values()))
    with (out / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"cases": len(cases), "by_split": dict(Counter(c["split"] for c in cases))}))
    return 0


class BudgetReached(RuntimeError):
    pass


def estimated_cost(usage: dict) -> float:
    """Cost of the requests this run actually sent."""
    return (usage.get("prompt_tokens", 0) * INPUT_USD_PER_MILLION
            + usage.get("completion_tokens", 0) * OUTPUT_USD_PER_MILLION) / 1_000_000


def deployment_cost(usage: dict) -> float:
    """Cost of the same requests without a cache, for comparing systems."""
    return estimated_cost({
        "prompt_tokens": usage.get("prompt_tokens", 0) + usage.get("cached_prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0) + usage.get("cached_completion_tokens", 0)})


class BudgetClient:
    """Stop new requests at the run budget; cached responses remain available."""

    def __init__(self, client, budget_usd: float):
        self.client = client
        self.budget_usd = budget_usd
        self.initial_cost = estimated_cost(client.usage)
        self.stopped = False

    @property
    def usage(self) -> dict:
        return self.client.usage

    @property
    def spent(self) -> float:
        return estimated_cost(self.usage) - self.initial_cost

    def complete_json(self, system: str, user: str, schema: dict, name: str) -> dict:
        cached = False
        if isinstance(self.client, llm.LLMClient):
            digest = self.client.key({"system": system, "user": user,
                                      "schema": schema, "temperature": 0})
            cached = (self.client.cache_dir / digest[:2] / f"{digest}.json").is_file()
        if not cached and self.spent >= self.budget_usd:
            self.stopped = True
            raise BudgetReached("Đã đạt ngân sách cho lượt chạy")
        return self.client.complete_json(system, user, schema, name)


def repair_prompt(table: Table) -> str:
    numeric = numeric_cells(table)
    cells = [{"cell_id": c.cell_id, "row": r.row_index, "column": c.col_index,
              "value": c.numeric_value, "text": c.corrected_text}
             for r in table.rows for c in r.cells if c.cell_id in numeric]
    return llm.table_prompt(table) + "\nÔ số liệu:\n" + json.dumps(cells, ensure_ascii=False)


def formula_key(formula: dict) -> tuple:
    return formula["total_row"], tuple(sorted((t["row"], t["sign"]) for t in formula["terms"]))


def measure_case(case: dict, table: Table, truth: list[dict], formulas: list[dict] | None,
                 flagged: set[str], proposals: set[tuple[str, int]], ambiguous: bool) -> dict:
    original = {i["cell_id"]: i["original"] for i in case["injections"]}
    current = {cid: c.numeric_value for cid, c in numeric_cells(table).items()}
    proposals = {(cid, value) for cid, value in proposals if current.get(cid) != value}
    correct = {(cid, value) for cid, value in proposals if cid in original and original[cid] == value}
    wrong = len(proposals - correct)
    expected = set(original.items())
    truth_keys = {formula_key(f) for f in truth}
    keys = {formula_key(f) for f in formulas or []}
    return {"tp": len(flagged & original.keys()), "fp": len(flagged - original.keys()),
            "fn": len(original.keys() - flagged), "clean": int(not original),
            "clean_flagged": int(not original and bool(flagged or proposals)),
            "corrupted": int(bool(original)),
            "repaired_cases": int(bool(original) and proposals == expected),
            "ambiguous_cases": int(bool(original) and ambiguous),
            "suggestions": len(proposals), "correct_suggestions": len(correct),
            "hallucinated_changes": wrong, "ground_truth_relations": len(truth_keys),
            "recovered_relations": len(keys & truth_keys)}


def ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def summarize(records: list[dict], system: str, mode: str) -> dict:
    counts = Counter()
    usage = Counter()
    seconds = 0.0
    for record in records:
        counts.update(record[mode])
        usage.update(record["usage"])
        seconds += record["inference_seconds"] + record["audit_seconds"][mode]
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {"cases": len(records), "documents": len({r["doc_id"] for r in records}),
            "formula_coverage": None if system == "api_only" else
            ratio(counts["recovered_relations"], counts["ground_truth_relations"]),
            "error_detection": {"precision": precision, "recall": recall,
                                "f1": ratio(2 * tp, 2 * tp + fp + fn)},
            "false_positive_rate": ratio(counts["clean_flagged"], counts["clean"]),
            "unique_repair_accuracy": ratio(counts["repaired_cases"], counts["corrupted"]),
            "ambiguity_rate": ratio(counts["ambiguous_cases"], counts["corrupted"]),
            "suggestion_precision": ratio(counts["correct_suggestions"], counts["suggestions"]),
            "hallucination_rate": ratio(counts["hallucinated_changes"], counts["suggestions"]),
            "hallucinated_changes": counts["hallucinated_changes"],
            "llm_calls": usage["calls"], "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"], "cache_hits": usage["cache_hits"],
            "incurred_cost_usd": estimated_cost(usage),
            "estimated_cost_usd": deployment_cost(usage),
            "estimated_cost_usd_per_document": ratio(deployment_cost(usage),
                                                     len({r["doc_id"] for r in records})),
            "wall_seconds": seconds, "wall_seconds_per_case": ratio(seconds, len(records)),
            "counts": dict(counts)}


def evaluate_cases(cases: list[dict], payloads: dict[str, dict], systems: list[str],
                   client=None, budget_usd: float = 1.0, existing: dict | None = None) -> dict:
    """Score cases offline or through a supplied client, sharing inference across confidence modes."""
    budget = client if isinstance(client, BudgetClient) else (
        BudgetClient(client, budget_usd) if client is not None else None)
    previous = (existing or {}).get("systems", {})
    report = {"version": VERSION, "seed": SEED, "systems": dict(previous),
              "confidence_policy": ("oracle_confidence gán độ tin cậy thấp đúng các ô bị tiêm lỗi: "
                                    "đây là cận trên, không phải độ tin cậy OCR thật"),
              "cost_policy": ("incurred_cost_usd là chi phí lượt chạy đã trả; estimated_cost_usd là chi "
                              "phí triển khai không dùng cache"),
              "budget_policy": "Dừng yêu cầu mới khi đạt ngân sách; có thể vượt bởi yêu cầu cuối",
              "prices_usd_per_million": {"input": INPUT_USD_PER_MILLION,
                                         "output": OUTPUT_USD_PER_MILLION},
              "budget_usd": budget_usd, "skipped": [], "run_cases_scored": 0}
    records = {s: list(previous.get(s, {}).get("per_case", [])) for s in systems}
    done = {s: {r["case_id"] for r in records[s]} for s in systems}
    scored = set()
    start_cost = budget.spent if budget else 0.0
    for case in cases:
        payload = payloads[case["table_id"]]
        clean = Table.model_validate(payload["table"])
        page = payload["page"]
        corrupted = apply_case([(page, clean)], case, None)[0][1]
        for system in systems:
            if case["case_id"] in done[system]:
                continue
            before = dict(budget.usage) if budget else {}
            started = time.perf_counter()
            formulas, api_changes = [], set()
            try:
                if system == "rule_total_heuristic":
                    formulas = heuristic_formulas(corrupted)
                elif system == "rule_sum_search":
                    formulas = sum_search_formulas(corrupted)
                elif system in LLM_SYSTEMS:
                    if budget is None:
                        raise llm.LLMUnavailable("Cần client hoặc cache offline")
                    if system == "cascade":
                        formulas = llm.induce_formulas(budget, corrupted)
                    elif system == "cascade_numeric":
                        formulas = verified_formulas(corrupted, page,
                                                     induce_note_formulas(budget, corrupted))
                    elif system == "cascade_veto":
                        formulas = veto_formulas(corrupted, page, induce_note_formulas(budget, corrupted))
                    elif system == "cascade_hybrid":
                        formulas = hybrid_formulas(corrupted, page,
                                                   induce_note_formulas(budget, corrupted))
                    elif system == "cascade_verified":
                        formulas = verified_formulas(
                            corrupted, page,
                            llm.induce_formulas(budget, corrupted) + heuristic_formulas(corrupted))
                    else:
                        answer = budget.complete_json(REPAIR_SYSTEM, repair_prompt(corrupted),
                                                      REPAIR_SCHEMA, "note_repairs")
                        api_changes = {(c["cell_id"], c["corrected_value"]) for c in answer["changes"]}
            except (BudgetReached, llm.LLMUnavailable) as exc:
                report["skipped"].append({"case_id": case["case_id"], "system": system,
                                          "reason": str(exc)})
                continue
            inference_seconds = time.perf_counter() - started
            after = budget.usage if budget else {}
            record = {"case_id": case["case_id"], "doc_id": case["doc_id"], "kind": case["kind"],
                      "usage": {k: after.get(k, 0) - before.get(k, 0)
                                for k in ("calls", "cache_hits", "prompt_tokens", "completion_tokens",
                                          "cached_prompt_tokens", "cached_completion_tokens")},
                      "inference_seconds": inference_seconds, "audit_seconds": {}}
            for mode in MODES:
                started = time.perf_counter()
                table = apply_case([(page, clean)], case, 95.0 if mode == "oracle_confidence" else None)[0][1]
                if mode == "without_confidence":
                    for row in table.rows:
                        for cell in row.cells:
                            cell.ocr_conf = None
                if system == "api_only":
                    current = {cid: c.numeric_value for cid, c in numeric_cells(table).items()}
                    proposals = {(cid, value) for cid, value in api_changes if current.get(cid) != value}
                    flagged = {cid for cid, _ in proposals}
                    ambiguous, effective = False, None
                else:
                    result = audit(case["case_id"], [(page, table)],
                                   formulas={table.table_id: formulas} if formulas else None)
                    bad = [e for e in result.equations if e.status in ("fail", "ambiguous")]
                    flagged = {cid for e in bad for cid in e.involved_cells}
                    proposals = {(e.suggestion.cell_id, e.suggestion.proposed_value)
                                 for e in bad if e.suggestion}
                    ambiguous = any(e.status == "ambiguous" for e in bad)
                    effective = list({formula_key(f): f for f in formulas}.values())
                record[mode] = measure_case(case, table, payload["ground_truth"], effective,
                                            flagged, proposals, ambiguous)
                record["audit_seconds"][mode] = time.perf_counter() - started
            records[system].append(record)
            done[system].add(case["case_id"])
            scored.add(case["case_id"])
    for system in systems:
        report["systems"][system] = {mode: summarize(records[system], system, mode) for mode in MODES}
        report["systems"][system]["per_case"] = records[system]
    report["run_cases_scored"] = len(scored)
    report["cases_scored"] = len({r["case_id"] for s in report["systems"].values() for r in s["per_case"]})
    report["run_estimated_cost_usd"] = budget.spent - start_cost if budget else 0.0
    report["budget_reached"] = budget.stopped if budget else False
    return report


def command_evaluate(args: argparse.Namespace) -> int:
    systems = list(dict.fromkeys(args.systems.replace(",", " ").split()))
    if not systems or set(systems) - set(SYSTEMS):
        raise ValueError("Hệ thống không hợp lệ: " + args.systems)
    if args.budget_usd < 0 or (args.max_cases is not None and args.max_cases < 0):
        raise ValueError("Ngân sách và số ca tối đa phải không âm")
    directory = Path(args.data_dir)
    payloads = load_payloads(directory)
    cases_path = directory / "cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fingerprint = hashlib.sha256(cases_path.read_bytes())
    for text in (NOTE_FORMULA_SYSTEM, REPAIR_SYSTEM, llm.FORMULA_SYSTEM, str(VERSION)):
        fingerprint.update(text.encode("utf-8"))
    for p in sorted((directory / "tables").glob("*.json")):
        fingerprint.update(p.read_bytes())
    digest = fingerprint.hexdigest()
    budget = None
    if set(systems) & set(LLM_SYSTEMS):
        budget = BudgetClient(llm.LLMClient(model="gpt-4.1-mini", offline=args.offline), args.budget_usd)
    for split in (("heldout", "test") if args.split == "all" else (args.split,)):
        path = Path(args.results_dir) / f"fintable_notes_{split}.json"
        existing = None
        if path.is_file():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing.get("dataset_sha256") != digest or existing.get("version") != VERSION:
                raise ValueError("Tập test hoặc cấu hình đã thay đổi; giữ nguyên kết quả đã chấm")
        selected = [c for c in cases if c["split"] == split]
        if args.max_cases is not None:
            selected = selected[:args.max_cases]
        report = evaluate_cases(selected, payloads, systems, budget, args.budget_usd, existing)
        report.update({"split": split, "dataset_sha256": digest,
                       "available_cases": sum(c["split"] == split for c in cases)})
        write_json(path, report)
        print(json.dumps({"split": split, "cases_scored": report["cases_scored"],
                          "run_cases_scored": report["run_cases_scored"],
                          "skipped": len(report["skipped"]),
                          "cost_usd": report["run_estimated_cost_usd"]}, ensure_ascii=False))
        if report["skipped"]:
            print(f"Còn {len(report['skipped'])} ca bị bỏ qua ở {split}; chạy lại để chấm nốt trước khi "
                  "dùng kết quả", file=sys.stderr)
            return 2
    return 0


def combine_pareto(statements: dict, notes: dict, mode: str, selection: dict) -> dict:
    statement_key = "symbolic_engine_conf" if mode == "oracle_confidence" else "symbolic_engine"
    local = statements["systems"][statement_key]
    systems = notes["systems"]
    chosen = selection["systems"]
    names = {"local_only": ("Chỉ cục bộ", chosen["local_only"]),
             "api_only": ("Chỉ API", chosen["api_only"]), "cascade": ("Kết hợp", chosen["cascade"])}
    sets = [{r["case_id"] for r in systems[s]["per_case"]}
            for _, s in names.values() if s in systems]
    common = set.intersection(*sets) if sets else set()
    points = []
    for name, (label, source) in names.items():
        available = source in systems
        records = [r for r in systems.get(source, {}).get("per_case", []) if r["case_id"] in common]
        metrics = summarize(records, source, mode)
        points.append({"system": name, "label": label, "source_system": source,
                       "status": "scored" if available and records else "not_scored",
                       "notes": metrics if available and records else None})
    return {"version": VERSION, "split": notes.get("split"), "confidence": mode,
            "points": points, "common_note_cases": len(common),
            "all_systems_scored": all(p["status"] == "scored" for p in points),
            "statements_local": local,
            "statements_note": "B01–B03 là kết quả riêng của bộ kiểm báo cáo chính (heldout và test gộp, "
                               "chấm theo tài liệu); không gộp với B09 vì khác split và đơn vị chấm.",
            "selection": selection.get("selected_on"),
            "protocol": "Các điểm dùng cùng ca B09 đã chấm. B01–B03 chạy cục bộ cho cục bộ và kết hợp. "
                        "Hệ thống của mỗi điểm được chọn trên tập dev dựng từ train.",
            "limitations": [
                "Chưa có kết quả API thuần trên B01–B03; không suy diễn điểm gộp cho hệ thống này.",
                "F1 B01–B03 có sẵn tính theo ca, F1 B09 tính theo ô; không gộp hai loại F1.",
                "Chi phí mỗi tài liệu tính trên các ca lỗi giả lập của B09, không phải chi phí triển khai đo thật.",
                "Chi phí và độ trễ đo lại từ cache không phải chi phí và độ trễ gọi API lần đầu.",
                "Chi phí mỗi tài liệu là tổng chi phí các ca đã chấm chia số tài liệu nguồn.",
            ]}


def command_pareto(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    directory = Path(args.results_dir)
    statements = json.loads(Path(args.statements).read_text(encoding="utf-8"))
    notes = json.loads((directory / f"fintable_notes_{args.split}.json").read_text(encoding="utf-8"))
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    report = combine_pareto(statements, notes, args.confidence, selection)
    write_json(directory / "pareto.json", report)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    styles = {"local_only": ("o", "#237a57"), "api_only": ("s", "#c26a24"),
              "cascade": ("D", "#355caa")}
    missing = []
    for point in report["points"]:
        metrics = point["notes"]
        if metrics is None or metrics["unique_repair_accuracy"] is None:
            missing.append(point["label"])
            continue
        x = metrics["estimated_cost_usd_per_document"]
        y = metrics["unique_repair_accuracy"]
        marker, color = styles[point["system"]]
        ax.scatter([x], [y], marker=marker, color=color, s=75, label=point["label"])
        ax.annotate(point["label"], (x, y), xytext=(7, 9), textcoords="offset points")
    ax.set_xlabel("Chi phí ước tính mỗi tài liệu (USD)")
    ax.set_ylabel("Tỷ lệ sửa đúng duy nhất")
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlim(left=-0.00001)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4f}".replace(".", ",")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.grid(alpha=0.2)
    if ax.collections:
        ax.legend(loc="upper left")
    if missing:
        fig.text(0.5, 0.01, "Chưa chấm: " + ", ".join(missing), ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    figure = directory / "figures/pareto.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    print(json.dumps({"points": sum(p["status"] == "scored" for p in report["points"]),
                      "common_note_cases": report["common_note_cases"]}))
    return 0


TOTAL_LABEL = re.compile(r"^\s*(cộng|tổng|total|số dư cuối|closing balance)", re.IGNORECASE)


def table_stratum(table: dict) -> str:
    """Bảng không quan hệ tổng, bảng có mọi dòng tổng mang nhãn tổng, hoặc còn lại."""
    relations = table["ground_truth"]
    if not relations:
        return "no_relation"
    labels = {row["row_index"]: row.get("label") or "" for row in table["table"]["rows"]}
    labelled = all(TOTAL_LABEL.match(labels.get(r["total_row"], "")) for r in relations)
    return "total_label" if labelled else "mixed_or_unlabelled"


def command_strata(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    strata = {}
    for path in (data_dir / "tables").glob("*.json"):
        table = json.loads(path.read_text(encoding="utf-8"))
        strata[table["table_id"]] = table_stratum(table)
    lines = (data_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    cases = {c["case_id"]: c for c in map(json.loads, filter(str.strip, lines))}
    report = {"version": VERSION, "strata": {
        "no_relation": "bảng không có quan hệ tổng (chỉ ca sạch)",
        "total_label": "tập con lọc theo nhãn: mọi dòng tổng (đã chọn bằng phép dò số) có nhãn Cộng, Tổng, "
                       "Total hoặc Số dư cuối; nhãn không kiểm các dòng thành phần",
        "mixed_or_unlabelled": "có ít nhất một quan hệ mà dòng tổng không mang nhãn tổng"}, "splits": {}}
    for split in ("heldout", "test"):
        results = json.loads((Path(args.results_dir) / f"fintable_notes_{split}.json").read_text(encoding="utf-8"))
        per_split = {}
        for system, data in results["systems"].items():
            groups: dict[str, list] = defaultdict(list)
            for record in data["per_case"]:
                groups[strata[cases[record["case_id"]]["table_id"]]].append(record)
            per_split[system] = {
                name: {mode: summarize(records, system, mode) for mode in MODES}
                for name, records in sorted(groups.items())}
        per_split["tables"] = dict(Counter(strata[t] for t in {c["table_id"] for c in cases.values()
                                                               if c["split"] == split}))
        report["splits"][split] = per_split
    write_json(Path(args.results_dir) / "fintable_notes_strata.json", report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Trích bảng sạch có quan hệ tổng đã xác minh")
    build.add_argument("--pdf_dir", default=str(ROOT / "data/v3/pdf"))
    build.add_argument("--sources", default=str(ROOT / "data/v3/sources_v3.csv"))
    build.add_argument("--data_dir", default=str(OUT))
    build.add_argument("--per_split", type=int, default=30)
    build.add_argument("--splits", default="heldout,test",
                       help="train dựng tập dev để chọn hệ thống, tách khỏi heldout và test")
    inject = sub.add_parser("inject", help="Tạo ca sạch, một lỗi và hai lỗi")
    inject.add_argument("--data_dir", default=str(OUT))
    evaluate = sub.add_parser("evaluate", help="Chấm riêng heldout và test")
    evaluate.add_argument("--data_dir", default=str(OUT))
    evaluate.add_argument("--results_dir", default=str(ROOT / "results/v3"))
    evaluate.add_argument("--split", choices=("train", "heldout", "test", "all"), default="all")
    evaluate.add_argument("--systems", default=",".join(SYSTEMS))
    evaluate.add_argument("--max_cases", type=int)
    evaluate.add_argument("--budget_usd", type=float, default=1.0)
    evaluate.add_argument("--offline", action="store_true", help="Chỉ dùng cache, không gọi API")
    pareto = sub.add_parser("pareto", help="Vẽ so sánh chi phí và độ chính xác")
    pareto.add_argument("--statements", default=str(ROOT / "results/v3/fintable_check_A.json"))
    pareto.add_argument("--results_dir", default=str(ROOT / "results/v3"))
    pareto.add_argument("--split", choices=("heldout", "test"), default="test")
    pareto.add_argument("--confidence", choices=MODES, default="without_confidence")
    pareto.add_argument("--selection", default=str(ROOT / "results/v3/fintable_notes_selection.json"))
    strata = sub.add_parser("strata", help="Tách kết quả theo loại bảng")
    strata.add_argument("--data_dir", default=str(OUT))
    strata.add_argument("--results_dir", default=str(ROOT / "results/v3"))
    args = parser.parse_args(argv)
    return {"build": command_build, "inject": command_inject, "evaluate": command_evaluate,
            "pareto": command_pareto, "strata": command_strata}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
