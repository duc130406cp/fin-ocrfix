# Symbolic Accounting Engine and Constraint Solver

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .contracts import (AuditResult, AuditScore, Cell, Equation, Highlight, Suggestion, Table)
from .normalize import detect_separator, format_number, parse_number
from .rules import CROSS, FREE_SIGN, RULES

CONFUSABLE = {
    "0": "869", "8": "06935", "6": "0895", "9": "086", "1": "74", "7": "1", "4": "1",
    "3": "85", "5": "386", "2": "7",
}
LOW_CONF = 60.0
DASH = "dấu gạch ngang (số 0) đọc thành chữ số"
YEAR = re.compile(r"(?<!\d)([1-9]\d{3})(?!\d)")


@dataclass
class Term:
    sign: int
    cell_id: str | None
    signed: bool = False
    free: bool = False


@dataclass
class Instance:
    id: str
    formula: str
    total: str
    terms: list[Term]
    page: int | None
    table_id: str | None
    column: str
    tolerance: int
    note: str = ""

    def cells(self) -> list[str]:
        return [self.total] + [t.cell_id for t in self.terms if t.cell_id]

    def evaluate(self, values: dict[str, int]) -> tuple[int, int, int]:
        lhs = values[self.total]
        rhs, free = 0, 0
        for term in self.terms:
            if term.cell_id is None:
                continue
            value = values[term.cell_id]
            if term.free:
                free += value
            else:
                rhs += value if term.signed else term.sign * value
        if free:
            rhs = min(rhs + free, rhs - free, key=lambda r: abs(lhs - r))
        return lhs, rhs, lhs - rhs

    def passes(self, values: dict[str, int]) -> bool:
        return abs(self.evaluate(values)[2]) <= self.tolerance


@dataclass
class Ledger:
    # Numeric cells indexed by (section, code, column role)

    values: dict[str, int] = field(default_factory=dict)
    cells: dict[str, Cell] = field(default_factory=dict)
    pages: dict[str, int] = field(default_factory=dict)
    index: dict[tuple[str, str, str], list[str]] = field(default_factory=dict)
    tables: dict[str, Table] = field(default_factory=dict)


def value_columns(table: Table) -> dict[int, str]:
    # Map column index -> 'current'/'prior' using header roles, else numeric column order
    roles = {i: r for i, r in enumerate(table.column_roles) if r in ("current", "prior")}
    numeric: Counter[int] = Counter()
    for row in table.rows:
        for cell in row.cells:
            if cell.numeric_value is not None and cell.col_index not in _meta_columns(table):
                numeric[cell.col_index] += 1
    ordered = sorted(i for i, n in numeric.items() if n >= 2)[:2]
    if len(roles) == 1 and len(ordered) == 2:
        # One header unreadable (OCR): the other value column takes the complementary role.
        (known, role), = roles.items()
        other = next((i for i in ordered if i != known), None)
        if other is not None:
            roles[other] = "prior" if role == "current" else "current"
    if roles:
        return roles
    return {i: ("current" if k == 0 else "prior") for k, i in enumerate(ordered)}


def _meta_columns(table: Table) -> set[int]:
    return {i for i, r in enumerate(table.column_roles) if r in ("code", "note", "label")}


def build_ledger(tables: list[tuple[int, Table]]) -> Ledger:
    ledger = Ledger()
    for page, table in tables:
        ledger.tables[table.table_id] = table
        if table.section not in RULES:
            continue
        columns = value_columns(table)
        for row in table.rows:
            if not row.code:
                continue
            code = row.code.lower()
            for cell in row.cells:
                role = columns.get(cell.col_index)
                if role is None or cell.numeric_value is None:
                    continue
                key = (table.section, code, role)
                claimed = ledger.index.get(key)
                if claimed and not claimed[0].startswith(table.table_id + "-"):
                    continue
                ledger.index.setdefault(key, []).append(cell.cell_id)
                ledger.values[cell.cell_id] = cell.numeric_value
                ledger.cells[cell.cell_id] = cell
                ledger.pages[cell.cell_id] = page
    return ledger


def _tolerance(ledger: Ledger, cell_id: str, n_terms: int) -> int:
    table_id = cell_id.rsplit("-r", 1)[0]
    table = ledger.tables.get(table_id)
    return 1 if table is None or table.unit_scale == 1 else max(1, (n_terms + 1) // 2)


def instances(ledger: Ledger, b02_signed: dict[str, bool] | None = None) -> list[Instance]:
    # Equation instances; duplicated codes (sub-lines sharing a code) are summed as separate terms
    out = []
    b02_signed = b02_signed or {}
    for section, rules in RULES.items():
        for role in ("current", "prior"):
            for rule in rules:
                totals = ledger.index.get((section, rule.total, role))
                if not totals:
                    continue
                total = totals[0]
                present = {code: ledger.index.get((section, code, role), []) for _, code in rule.terms}
                if any(not present.get(code) for code in rule.required if code != rule.total):
                    continue
                if not any(present.values()):
                    continue
                signed = section == "B02" and b02_signed.get(role, False)
                terms = [Term(sign, cid, signed and sign < 0, (section, code) in FREE_SIGN)
                         for sign, code in rule.terms for cid in present[code]]
                n_terms = len(terms)
                out.append(Instance(
                    f"eq-{rule.id.lower()}-{role}", rule.formula(), total, terms,
                    ledger.pages.get(total), total.rsplit("-r", 1)[0], role,
                    _tolerance(ledger, total, n_terms)))
    for cid, (s1, c1, r1), (s2, c2, r2), note in CROSS:
        lefts, rights = ledger.index.get((s1, c1, r1)), ledger.index.get((s2, c2, r2))
        if lefts and rights:
            left, right = lefts[0], rights[0]
            out.append(Instance(f"eq-{cid.lower()}", f"{s1}.{c1} == {s2}.{c2}", left,
                                [Term(1, right)], ledger.pages.get(left), None, r1,
                                max(_tolerance(ledger, left, 1), _tolerance(ledger, right, 1)), note))
    return out


def formula_instances(ledger: Ledger, tables: list[tuple[int, Table]],
                      formulas: dict[str, list[dict]]) -> list[Instance]:
    # Instances from LLM-induced formulas ({table_id: [{total_row, terms: [{row, sign}]}]})
    out = []
    for page, table in tables:
        columns = value_columns(table)
        by_row = {row.row_index: row for row in table.rows}
        for formula in formulas.get(table.table_id, []):
            for col, role in columns.items():
                def cell_at(index: int) -> str | None:
                    for cell in by_row[index].cells:
                        if cell.col_index == col and cell.numeric_value is not None:
                            ledger.values.setdefault(cell.cell_id, cell.numeric_value)
                            ledger.cells.setdefault(cell.cell_id, cell)
                            ledger.pages.setdefault(cell.cell_id, page)
                            return cell.cell_id
                    return None

                total = cell_at(formula["total_row"])
                terms = [Term(t["sign"], cell_at(t["row"])) for t in formula["terms"]]
                if total is None or not any(t.cell_id for t in terms):
                    continue
                label = by_row[formula["total_row"]].label[:60]
                rhs = " ".join(("+" if t["sign"] > 0 else "-") + f" r{t['row']}" for t in formula["terms"])
                out.append(Instance(f"eq-llm-{table.table_id}-r{formula['total_row']}-{role}",
                                    f"r{formula['total_row']} == {rhs.lstrip('+ ')}", total, terms, page,
                                    table.table_id, role, _tolerance(ledger, total, len(terms)),
                                    f"công thức do LLM đề xuất, Python kiểm: {label}"))
    return out


def prose_findings(links: list[dict], prose_lines: list, tables: list[tuple[int, Table]]) -> list[dict]:
    # Check LLM prose->cell links with exact arithmetic; report mismatches only
    cells = {c.cell_id: (page, c) for page, t in tables for r in t.rows for c in r.cells}
    prose = {p.id: p for p in prose_lines}
    findings = []
    for link in links:
        page, cell = cells[link["cell_id"]]
        raw = link["quoted_number"]
        parsed = parse_number(raw, detect_separator([raw]))
        if parsed is None or cell.numeric_value is None:
            continue
        scale = link["scale_to_table"]
        quoted = parsed.value * scale
        step = 0.5 * scale * (10 ** -parsed.decimals if parsed.decimals else 1)
        if abs(abs(quoted) - abs(cell.numeric_value)) > max(step, 1):
            approx = f"{quoted:,.0f}".replace(",", ".")
            findings.append({"type": "prose_table_mismatch", "severity": "warning", "page": page,
                             "target_id": link["prose_id"], "cell_id": cell.cell_id, "text": raw,
                             "message": f"Cần xem: đoạn văn ghi {raw} (≈{approx} theo đơn vị bảng), "
                                        f"ô {cell.cell_id} được nối tới là {cell.corrected_text}",
                             "prose": prose[link["prose_id"]].corrected_text if link["prose_id"] in prose else ""})
    return findings


def choose_b02_convention(ledger: Ledger) -> dict[str, bool]:
    # Per column: True if deductions are printed negative (in parentheses) and must be added
    choice = {}
    for role in ("current", "prior"):
        def score(flag: bool) -> int:
            return sum(inst.passes(ledger.values) for inst in instances(ledger, {role: flag})
                       if inst.id.startswith("eq-b02") and inst.column == role)
        choice[role] = score(True) > score(False)
    return choice


def signed(value: int) -> str:
    return ("+" if value >= 0 else "-") + f"{abs(value):,}".replace(",", ".")


def variants(cell: Cell, value: int) -> list[tuple[int, str]]:
    # Plausible OCR misreads of a number: confusable digit, lost parentheses, 000 shift
    out: dict[int, str] = {}
    if 0 < abs(value) < 100:
        out[0] = DASH
    digits = str(abs(value))
    sign = -1 if value < 0 else 1
    for i, digit in enumerate(digits):
        for repl in CONFUSABLE.get(digit, ""):
            candidate = digits[:i] + repl + digits[i + 1:]
            if candidate[0] == "0" and len(candidate) > 1:
                continue
            out.setdefault(sign * int(candidate), f"chữ số thứ {i + 1} đọc nhầm {repl}->{digit}")
    if value != 0:
        out.setdefault(-value, "mất hoặc thừa dấu ngoặc số âm")
        out.setdefault(value * 1000, "mất một nhóm 000")
        if value % 1000 == 0:
            out.setdefault(value // 1000, "thừa một nhóm 000")
    out.pop(value, None)
    return list(out.items())


def solve(insts: list[Instance], ledger: Ledger, failing: Instance) -> list[tuple[str, int, str]]:
    # Single-cell repairs that make `failing` pass without breaking any other equation
    by_cell: dict[str, list[Instance]] = defaultdict(list)
    for inst in insts:
        for cid in inst.cells():
            by_cell[cid].append(inst)
    before = {inst.id: inst.passes(ledger.values) for inst in insts}
    found = []
    for cid in dict.fromkeys(failing.cells()):
        cell = ledger.cells[cid]
        for value, rule in variants(cell, ledger.values[cid]):
            trial = {**ledger.values, cid: value}
            if not failing.passes(trial):
                continue
            if all(inst.passes(trial) or not before[inst.id] for inst in by_cell[cid]):
                found.append((cid, value, rule))
    return found


def blank_codes(inst: Instance, ledger: Ledger, tables: list[tuple[int, Table]]) -> list[str]:
    # Codes of the equation whose row is in the table but has no number in the equation's column
    codes = []
    for section, rules in RULES.items():
        rule = next((r for r in rules if f"eq-{r.id.lower()}-{inst.column}" == inst.id), None)
        for _, code in rule.terms if rule else []:
            listed = any(row.code and row.code.lower() == code for _, t in tables if t.section == section for row in t.rows)
            if listed and not ledger.index.get((section, code, inst.column)):
                codes.append(code)
    return codes


def year_findings(texts: list[tuple[str, int | None, str]], report_year: int | None) -> list[dict]:
    years = Counter()
    for text, _, _ in texts:
        years.update(int(y) for y in YEAR.findall(text) if 1990 <= int(y) <= 2100)
    if report_year is None and years:
        report_year = years.most_common(1)[0][0]
    if report_year is None:
        return []
    findings = []
    for text, page, target in texts:
        for raw in YEAR.findall(text):
            year = int(raw)
            if not 1990 <= year <= 2100 and re.search(rf"(?:năm|year|31/12/|ngày)\s*{raw}", text, re.I):
                findings.append({"type": "implausible_year", "page": page, "target_id": target,
                                 "text": raw, "expected": report_year,
                                 "message": f"Năm {raw} không hợp lệ trong báo cáo năm {report_year}"})
    return findings


def unit_findings(tables: list[tuple[int, Table]]) -> list[dict]:
    scales = {t.section: (t.unit, t.unit_scale) for _, t in tables if t.section in RULES and t.unit}
    if len({s for _, s in scales.values()}) > 1:
        return [{"type": "unit_mismatch", "message": "Đơn vị tính khác nhau giữa các bảng: " +
                 ", ".join(f"{k}={u} x{s}" for k, (u, s) in sorted(scales.items()))}]
    return []


def audit(document_id: str, tables: list[tuple[int, Table]], *, mode: str = "local",
          prose: list[tuple[str, int | None, str]] | None = None,
          report_year: int | None = None, formulas: dict[str, list[dict]] | None = None,
          extra_findings: list[dict] | None = None) -> AuditResult:
    ledger = build_ledger(tables)
    convention = choose_b02_convention(ledger)
    induced = formula_instances(ledger, tables, formulas or {})
    # Multi-column induced formulas must hold in one column; single-column ones stay so errors surface
    groups: dict[str, list[Instance]] = defaultdict(list)
    for inst in induced:
        groups[inst.id.rsplit("-", 1)[0]].append(inst)
    kept = [i for group in groups.values()
            if len(group) == 1 or any(g.passes(ledger.values) for g in group) for i in group]
    insts = instances(ledger, convention) + kept
    equations: list[Equation] = []
    status_by_cell: dict[str, set[str]] = defaultdict(set)
    eq_by_cell: dict[str, list[str]] = defaultdict(list)
    failing = [inst for inst in insts if not inst.passes(ledger.values)]
    # Coverage of each single-cell repair: how many failing equations it fixes at once.
    coverage: dict[tuple[str, int], set[str]] = {}
    rules: dict[tuple[str, int], str] = {}
    for inst in failing:
        for cid, value, rule in solve(insts, ledger, inst):
            trial = {**ledger.values, cid: value}
            coverage[(cid, value)] = {f.id for f in failing if f.passes(trial)}
            rules[(cid, value)] = rule
    for inst in insts:
        lhs, rhs, delta = inst.evaluate(ledger.values)
        ok = abs(delta) <= inst.tolerance
        status, suggestion, trace, n_candidates = "pass", None, "", 0
        if not ok:
            mine = [key for key, fixed in coverage.items() if inst.id in fixed]
            best = max((len(coverage[key]) for key in mine), default=0)
            top = [key for key in mine if len(coverage[key]) == best]
            low = [key for key in top
                   if (conf := ledger.cells[key[0]].ocr_conf) is not None and conf < LOW_CONF]
            if len(top) > 1 and len(low) == 1:
                top = low
            # A one- or two-digit amount beside a total a thousand times larger is a misread dash
            size = abs(ledger.values.get(inst.total, 0))
            dash = [key for key in top if rules[key] == DASH and abs(ledger.values[key[0]]) * 1000 < size]
            if len(top) > 1 and len(dash) == 1:
                top = dash
            n_candidates = len(top)
            candidates = [(cid, value, rules[(cid, value)]) for cid, value in top]
            if n_candidates == 1:
                cid, value, rule = candidates[0]
                cell = ledger.cells[cid]
                table = ledger.tables.get(cid.rsplit("-r", 1)[0])
                sep = table.thousands if table else "."
                suggestion = Suggestion(cell_id=cid, current_text=cell.corrected_text,
                                        proposed_value=value, proposed_text=format_number(value, sep),
                                        rule=rule, unique=True)
                status = "fail"
                conf = f" (độ tin cậy OCR {cell.ocr_conf:.0f}%)" if cell.ocr_conf is not None else ""
                trace = (f"{inst.formula} lệch {signed(delta)}. Ô {cid}{conf}: {rule}; đổi "
                         f"{cell.corrected_text} -> {suggestion.proposed_text} khôi phục mọi phương "
                         f"trình liên quan và là cách sửa một ô duy nhất trong các kiểu lỗi đã xét.")
            elif n_candidates > 1:
                status = "ambiguous"
                trace = (f"{inst.formula} lệch {signed(delta)}; có {n_candidates} cách sửa một ô cùng "
                         f"khôi phục cân đối, không tự đề xuất.")
            else:
                status = "fail"
                trace = (f"{inst.formula} lệch {signed(delta)}; không có cách sửa một ô nào hợp lệ "
                         f"(có thể từ hai lỗi trở lên hoặc thiếu dòng).")
                if blanks := blank_codes(inst, ledger, tables):
                    trace += (f"\nÔ đang trống: mã {', '.join(blanks)}. Nếu trên giấy có số, bấm đúp vào ô trống "
                              f"ở tab Bảng số liệu để nhập.")
        for cid in inst.cells():
            status_by_cell[cid].add(status)
            eq_by_cell[cid].append(inst.id)
        equations.append(Equation(
            id=inst.id, page=inst.page, table_id=inst.table_id, column=inst.column,
            formula=inst.formula + (f"  [{inst.note}]" if inst.note else ""), lhs=lhs, rhs=rhs,
            delta=delta, status=status, involved_cells=inst.cells(), suggestion=suggestion,
            candidates=n_candidates, reasoning_trace=trace))

    highlights = []
    for page, table in tables:
        for row in table.rows:
            for cell in row.cells:
                statuses = status_by_cell.get(cell.cell_id, set())
                if statuses & {"fail", "ambiguous"}:
                    level = "error_red"
                elif cell.ocr_conf is not None and cell.ocr_conf < LOW_CONF or \
                        cell.corrected_text != cell.text:
                    level = "warn_yellow"
                elif "pass" in statuses:
                    level = "ok_green"
                else:
                    continue
                highlights.append(Highlight(target_id=cell.cell_id, page=page, level=level,
                                            bbox=cell.bbox, equation_ids=eq_by_cell.get(cell.cell_id, [])))

    texts = list(prose or [])
    for page, table in tables:
        texts += [(" ".join(table.columns), page, table.table_id)]
    findings = year_findings(texts, report_year) + unit_findings(tables) + list(extra_findings or [])
    passed = sum(e.status == "pass" for e in equations)
    return AuditResult(
        document_id=document_id, mode=mode,
        audit_score=AuditScore(passed=passed, total=len(equations),
                               pass_rate=round(passed / len(equations), 4) if equations else None,
                               ambiguous_count=sum(e.status == "ambiguous" for e in equations),
                               fail_count=sum(e.status == "fail" for e in equations)),
        equations=equations, highlights=highlights, findings=findings,
        llm_usage={"induced_formulas": len({i.id.rsplit("-", 1)[0] for i in induced}),
                   "kept_formulas": len({i.id.rsplit("-", 1)[0] for i in kept})} if formulas else None)
