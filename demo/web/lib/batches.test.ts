import { describe, expect, it } from "vitest"

import type { CorrectResponse } from "./api"
import { combineBatches, createBatches } from "./batches"

const response: CorrectResponse = { lang: "vi", lines: ["a"], targets: null, warnings: [],
  results: [{ model: "catalog-model", name: "Mô hình", predictions: ["b"], stats: null, seconds: 1,
    error: null, source: "a", prediction: "b", review_edits: [] }] }

describe("whole-page batches", () => {
  it("splits into at most 20 lines and preserves order", () => {
    const lines = Array.from({ length: 45 }, (_, i) => String(i))
    const batches = createBatches(lines)
    expect(batches.map((batch) => batch.lines.length)).toEqual([20, 20, 5])
    expect(batches.flatMap((batch) => batch.lines)).toEqual(lines)
  })

  it("retains completed batches when a later request fails", () => {
    const batches = createBatches(["a", "c", "d"], 1)
    batches[0] = { ...batches[0], status: "done", response }
    batches[1] = { ...batches[1], status: "error", error: "Hết thời gian" }
    let combined = combineBatches(batches, "vi", [])
    expect(combined.complete).toBe(false)
    expect(combined.results[0].predictions).toEqual(["b", "c", "d"])
    expect(combined.results[0].review_batches?.[0].source).toBe("a")
    expect(combined.results[0].batch_errors).toEqual(["Lô 2: Hết thời gian"])
    batches[2] = { ...batches[2], status: "done", response }
    combined = combineBatches(batches, "vi", [])
    expect(combined.complete).toBe(true)
    expect(combined.results[0].review_batches?.map((batch) => batch.index)).toEqual([0, 2])
  })

  it("keeps per-model batch failures without discarding successful model outputs", () => {
    const batches = createBatches(["a"], 1)
    batches[0] = { ...batches[0], status: "error", response: { ...response, results: [...response.results,
      { model: "failed", name: "Lỗi", error: "Không đủ bộ nhớ", predictions: null, stats: null, seconds: 0 }] } }
    const combined = combineBatches(batches, "vi", [])
    expect(combined.results[0].review_batches).toHaveLength(1)
    expect(combined.results[0].batch_errors).toEqual([])
    expect(combined.results[1].batch_errors).toEqual(["Lô 1: Không đủ bộ nhớ"])
  })

  it("keeps conservative decisions and load times aligned across batches", () => {
    const batches = createBatches(["a", "a"], 1)
    for (const batch of batches) batch.status = "done"
    batches[0].response = { ...response, results: [{ ...response.results[0], policy: "guard", accepted: [true], abstention_reasons: [[]], load_seconds: 2 }] }
    batches[1].response = { ...response, results: [{ ...response.results[0], policy: "guard", accepted: [false], abstention_reasons: [["number"]], load_seconds: 1 }] }
    const model = combineBatches(batches, "vi", []).results[0]
    expect(model.accepted).toEqual([true, false])
    expect(model.abstention_reasons).toEqual([[], ["number"]])
    expect(model.load_seconds).toBe(3)
    expect(model.seconds).toBe(2)
  })
})
