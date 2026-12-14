import { describe, expect, it } from "vitest"

import fixture from "../../fixtures/review-replay.json"
import type { ReviewEdit } from "./api"
import { bulkDecisions, decisionOf, editLine, exportDecisions, filterEdits, isProtected, rebuildPreview } from "./review"

const edit = (overrides: Partial<ReviewEdit> = {}): ReviewEdit => ({ ...fixture.review_edits[0] as ReviewEdit, ...overrides })

describe("review decisions", () => {
  it("matches the backend contract fixture without applying pending edits", () => {
    const edits = fixture.review_edits as ReviewEdit[]
    expect(rebuildPreview(fixture.source, edits, {})).toBe(fixture.source)
    expect(rebuildPreview(fixture.source, edits, fixture.decisions as Record<string, "accept">)).toBe(fixture.text)
    expect(rebuildPreview(fixture.source, edits, { [edits[0].id]: "reject" })).toBe(fixture.source)
  })

  it("applies automatic defaults and lets explicit choices override them", () => {
    const row = edit({ decision: "auto_apply" })
    expect(decisionOf(row, {})).toBe("accept")
    expect(rebuildPreview(fixture.source, [row], {})).toBe(fixture.text)
    expect(rebuildPreview(fixture.source, [row], { [row.id]: "reject" })).toBe(fixture.source)
    expect(decisionOf(edit({ decision: "auto_reject" }), {})).toBe("reject")
    expect(decisionOf(edit({ decision: "auto_reject" }), { [row.id]: "accept" })).toBe("accept")
  })

  it("never bulk accepts numbers, units, abbreviations, grammar, rejected edits or explicit rejections", () => {
    const rows = [edit({ id: "safe" }), edit({ id: "number", touches_number: true }), edit({ id: "unit", touches_unit: true }),
      edit({ id: "abbreviation", touches_abbreviation: true }), edit({ id: "grammar", type: "Ngữ pháp" }),
      edit({ id: "auto-reject", decision: "auto_reject" }), edit({ id: "manual-reject" }), edit({ id: "auto", decision: "auto_apply" })]
    const initial = { "manual-reject": "reject" as const }
    expect(bulkDecisions(rows, initial, "safe")).toEqual({ safe: "accept", "manual-reject": "reject" })
    expect(initial).toEqual({ "manual-reject": "reject" })
    expect(rows.filter(isProtected).map((row) => row.id)).toEqual(["number", "unit", "abbreviation", "grammar"])
    expect(Object.values(bulkDecisions(rows, { safe: "accept" }, "reject"))).toEqual(rows.map(() => "reject"))
  })

  it("exports automatic decisions explicitly and leaves undecided numbers for server validation", () => {
    const rows = [edit({ id: "auto", decision: "auto_apply" }), edit({ id: "blocked", decision: "auto_reject" }),
      edit({ id: "number", touches_number: true })]
    expect(exportDecisions(rows, {})).toEqual({ auto: "accept", blocked: "reject" })
    expect(exportDecisions(rows, { number: "reject" })).toEqual({ auto: "accept", blocked: "reject", number: "reject" })
  })

  it("combines pending and type filters", () => {
    const rows = [edit({ id: "accent" }), edit({ id: "number", type: "Số" }), edit({ id: "done", decision: "auto_apply" })]
    expect(filterEdits(rows, {}, "Dấu", true).map((row) => row.id)).toEqual(["accent"])
    expect(filterEdits(rows, { accent: "reject" }, "all", true).map((row) => row.id)).toEqual(["number"])
  })
})

describe("preview splice rule from src/review.py", () => {
  it("sorts edits by source span, preserves whitespace and handles insertions and deletions", () => {
    const rows = [edit({ id: "delete", span: { start: 5, end: 7 }, replacement: "" }),
      edit({ id: "insert", span: { start: 2, end: 2 }, replacement: "xy" }),
      edit({ id: "replace", span: { start: 3, end: 4 }, replacement: "B" })]
    expect(rebuildPreview(" a b\ncc ", rows, Object.fromEntries(rows.map((row) => [row.id, "accept"])))).toBe(" axy B\n ")
  })

  it("uses Python Unicode code point offsets and keeps decomposed accents untouched", () => {
    const row = edit({ span: { start: 2, end: 3 }, replacement: "Y", decision: "auto_apply" })
    expect(rebuildPreview("𝄞 a e\u0301", [row], {})).toBe("𝄞 Y e\u0301")
  })

  it("rejects overlapping accepted edits", () => {
    expect(() => rebuildPreview("abc", [edit({ id: "one", span: { start: 0, end: 2 }, decision: "auto_apply" }),
      edit({ id: "two", span: { start: 1, end: 3 }, decision: "auto_apply" })], {})).toThrow("chồng nhau")
  })

  it("rejects unknown edit IDs like the server", () => {
    expect(() => rebuildPreview(fixture.source, [edit()], { unknown: "accept" })).toThrow("không hợp lệ")
  })

  it("maps source spans to document lines within a batch", () => {
    expect(editLine({ index: 1, line_start: 20, source: "a\nb", prediction: "a\nc", review_edits: [] }, edit({ span: { start: 2, end: 3 } }))).toBe(21)
  })
})
