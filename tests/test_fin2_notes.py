import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fin2.contracts import Cell, Row, Table  # noqa: E402
from fin2 import fintable_notes as notes  # noqa: E402
from fin2.fintable_notes import (  # noqa: E402
    BudgetClient,
    BudgetReached,
    discover_relations,
    formula_key,
    heuristic_formulas,
    note_table_prompt,
    sum_search_formulas,
    verified_formulas,
)


def make_table(rows: list[tuple[str, list[int | None]]]) -> Table:
    out = []
    for r, (label, values) in enumerate(rows):
        cells = [Cell(cell_id=f"t-r{r}-c0", col_index=0, text=label, corrected_text=label,
                      source_engine="pdf-text")]
        for c, value in enumerate(values, start=1):
            text = "" if value is None else str(value)
            cells.append(Cell(cell_id=f"t-r{r}-c{c}", col_index=c, text=text, corrected_text=text,
                              numeric_value=value, source_engine="pdf-text"))
        out.append(Row(row_index=r, label=label, cells=cells))
    width = max(len(v) for _, v in rows)
    return Table(table_id="t", section="B09", columns=["label"] + [f"c{i}" for i in range(width)],
                 column_roles=["label"] + ["current", "prior"][:width], rows=out)


NOTE = [("Tiền mặt", [10, 7]), ("Tiền gửi ngân hàng", [20, 5]), ("Cộng", [30, 12]),
        ("Phải thu khách hàng", [4, 4]), ("Trả trước", [6, 1]), ("Cộng", [10, 5])]


def test_discover_and_heuristic_find_the_two_sums():
    table = make_table(NOTE)
    keys = {formula_key(f) for f in discover_relations(table)}
    assert keys == {(2, ((0, 1), (1, 1))), (5, ((3, 1), (4, 1)))}
    assert {formula_key(f) for f in heuristic_formulas(table)} == keys


def test_sum_search_keeps_a_block_broken_in_one_column():
    rows = [list(r) for r in NOTE]
    rows[1] = ("Tiền gửi ngân hàng", [28, 5])
    table = make_table([tuple(r) for r in rows])
    keys = {formula_key(f) for f in sum_search_formulas(table)}
    assert (2, ((0, 1), (1, 1))) in keys


def test_verified_formulas_drop_relations_that_fail_everywhere():
    table = make_table(NOTE)
    wrong = {"total_row": 5, "terms": [{"row": 0, "sign": 1}, {"row": 1, "sign": 1}]}
    right = {"total_row": 2, "terms": [{"row": 0, "sign": 1}, {"row": 1, "sign": 1}]}
    kept = verified_formulas(table, 1, [wrong, right, right])
    assert [formula_key(f) for f in kept] == [formula_key(right)]


def test_note_prompt_lists_every_value_column():
    prompt = note_table_prompt(make_table(NOTE))
    assert "0 | Tiền mặt | 10 ; 7" in prompt


class FakeClient:
    def __init__(self):
        self.usage = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def complete_json(self, system, user, schema, name):
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += 2_000_000
        return {"formulas": []}


def test_budget_client_stops_new_calls_at_the_cap():
    client = BudgetClient(FakeClient(), budget_usd=0.5)
    client.complete_json("s", "u", {}, "n")
    try:
        client.complete_json("s", "u", {}, "n")
    except BudgetReached:
        assert client.stopped
    else:
        raise AssertionError("budget not enforced")


def test_discover_finds_hierarchical_totals_and_skips_zero_blocks():
    table = make_table([("a", [10]), ("b", [20]), ("Cộng", [30]), ("c", [5]), ("d", [7]),
                        ("Cộng", [12]), ("Tổng cộng", [42]), ("x", [0]), ("y", [0]), ("z", [0])])
    keys = {formula_key(f) for f in discover_relations(table)}
    assert keys == {(2, ((0, 1), (1, 1))), (5, ((3, 1), (4, 1))), (6, ((2, 1), (5, 1)))}


def test_partial_match_does_not_hide_the_real_total():
    table = make_table([("p", [100, 200]), ("q", [10, 3]), ("r", [20, 4]), ("s", [30, 8]),
                        ("Cộng", [160, 215])])
    keys = {formula_key(f) for f in sum_search_formulas(table)}
    assert (4, ((0, 1), (1, 1), (2, 1), (3, 1))) in keys


def test_single_column_formula_still_flags_its_error():
    from fin2.engine import audit

    table = make_table([("a", [10]), ("b", [25]), ("Cộng", [30])])
    formula = {"total_row": 2, "terms": [{"row": 0, "sign": 1}, {"row": 1, "sign": 1}]}
    result = audit("doc", [(1, table)], formulas={"t": [formula]})
    assert any(e.status in ("fail", "ambiguous") for e in result.equations)


def test_table_stratum_uses_row_labels_not_numbers():
    rows = [{"row_index": 0, "label": "Tiền mặt"}, {"row_index": 1, "label": "Tiền gửi"},
            {"row_index": 2, "label": "Cộng"}, {"row_index": 3, "label": "Khác"}]
    relation = {"total_row": 2, "terms": [{"row": 0, "sign": 1}, {"row": 1, "sign": 1}]}
    table = {"ground_truth": [relation], "table": {"rows": rows}}
    assert notes.table_stratum(table) == "total_label"
    table["ground_truth"] = [{**relation, "total_row": 3}]
    assert notes.table_stratum(table) == "mixed_or_unlabelled"
    table["ground_truth"] = []
    assert notes.table_stratum(table) == "no_relation"
