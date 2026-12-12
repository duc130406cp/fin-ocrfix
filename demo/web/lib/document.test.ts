import { describe, expect, it } from "vitest"

import { boxStyle, regionFromPoints, relativePoint } from "./document"

describe("document coordinates", () => {
  it("maps pointer coordinates relative to the displayed page and clamps outside it", () => {
    const rect = { left: 100, top: 40, width: 500, height: 1000 }
    expect(relativePoint(350, 540, rect)).toEqual({ x: .5, y: .5 })
    expect(relativePoint(0, 2000, rect)).toEqual({ x: 0, y: 1 })
  })
  it("supports dragging a region in either direction", () => {
    const expected = { x: .25, y: .25, width: .5, height: .5 }
    expect(regionFromPoints({ x: .25, y: .25 }, { x: .75, y: .75 })).toEqual(expected)
    expect(regionFromPoints({ x: .75, y: .75 }, { x: .25, y: .25 })).toEqual(expected)
    expect(regionFromPoints({ x: .5, y: .5 }, { x: .5, y: .5 })).toBeNull()
  })
  it("positions pixel boxes on the same image at any zoom", () => {
    expect(boxStyle({ x: 100, y: 200, width: 300, height: 40 }, 1000, 2000))
      .toEqual({ left: "10%", top: "10%", width: "30%", height: "2%" })
  })
})
