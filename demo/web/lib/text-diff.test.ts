import { describe, expect, it } from "vitest"
import { diffChars, textChanged } from "./text-diff"

describe("diffChars", () => {
  it("marks only the changed characters", () => {
    const parts = diffChars("NGUỒN VÓN", "NGUỒN VỐN")
    expect(parts.filter((p) => p.kind === "del").map((p) => p.text).join("")).toBe("Ó")
    expect(parts.filter((p) => p.kind === "add").map((p) => p.text).join("")).toBe("Ố")
  })
  it("ignores whitespace differences", () => {
    expect(textChanged("Mẫu số  B 01 ", "Mẫu số B 01")).toBe(false)
    expect(textChanged("a", "")).toBe(false)
  })
})
