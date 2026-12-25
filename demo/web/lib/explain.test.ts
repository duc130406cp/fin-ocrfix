import { describe, expect, it } from "vitest"

import { explain } from "./explain"
import type { AuditResult, Cell, PageParseResult } from "./fin2"

const cell = (id: string, text: string, more: Partial<Cell> = {}): Cell => ({
  cell_id: id, col_index: 3, text, corrected_text: text, numeric_value: 1, bbox: null, ocr_conf: 99,
  source_engine: "x", before_edit: null, edited_by: null, ...more,
})
const parse = {
  tables: [{ rows: [{ code: "02", label: "", row_index: 0, cells: [
    cell("name", "(?TSCĐ?)", { corrected_text: "(“TSCĐ”)", numeric_value: null, col_index: 0 }),
    cell("good", "5"), cell("bad", "6"), cell("edited", "03", { corrected_text: "0", before_edit: "03", edited_by: "suggestion" }),
    cell("free", "4.944"), cell("unsure", "7", { ocr_conf: 41.6 }),
  ] }] }],
  prose_lines: [{ id: "line", text: "Người lập", corrected_text: "Người lập", bbox: null, ocr_conf: null, before_edit: null },
    { id: "typed", text: "Ngưòi", corrected_text: "Người", bbox: null, ocr_conf: 80, before_edit: "Ngưòi", edited_by: "manual" }],
} as unknown as PageParseResult
const audit = {
  equations: [
    { formula: "10 == 01 - 02", status: "pass", involved_cells: ["good", "edited"] },
    { formula: "30 == 21 + 22", status: "fail", involved_cells: ["bad"] },
  ],
  highlights: [{ target_id: "unsure", level: "warn_yellow" }],
} as unknown as AuditResult

describe("explain", () => {
  it.each([
    ["name", "model", "OCR đọc “(?TSCĐ?)” → sửa thành “(“TSCĐ”)”"],
    ["good", "ok", "10 == 01 - 02"],
    ["bad", "error", "30 == 21 + 22"],
    ["edited", "warn", "theo đề xuất, “03” → “0”"],
    ["free", "plain", "không kiểm tra được"],
    ["unsure", "warn", "tin cậy 42%"],
    ["typed", "warn", "đã sửa tay, “Ngưòi” → “Người”"],
    ["line", "plain", "mô hình không sửa chỗ này"],
  ])("says why %s is marked", (id, tone, text) => {
    const note = explain(id, parse, audit)
    expect(note?.tone).toBe(tone)
    expect(note?.text).toContain(text)
  })
  it("knows nothing about an unknown place", () => expect(explain("none", parse, audit)).toBeNull())
})
