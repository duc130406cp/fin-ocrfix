import { describe, expect, it } from "vitest"

import {
  coalesceChanges,
  countInvisible,
  diffSegments,
  extractNumbers,
  splitConfusables,
  splitDisplay,
  stripInvisible,
  visibleText,
} from "./diff"

describe("splitConfusables", () => {
  const flagged = (t: string) =>
    splitConfusables(t)
      .filter((p) => p.confusable)
      .map((p) => p.text)
  it("bắt chữ cái nằm sát chữ số", () => {
    expect(flagged("NĂM 2O24")).toEqual(["O"])
    expect(flagged("tăng l5%")).toEqual(["l"])
    expect(flagged("nô 20Z& của")).toEqual(["Z"])
  })
  it("không bắt chữ cái bình thường hay số đúng", () => {
    expect(flagged("QUẢN TRỊ CÔNG TY NĂM 2024")).toEqual([])
    expect(flagged("Board of Directors")).toEqual([])
  })
  it("ghép lại đúng văn bản gốc", () => {
    const t = "1.25O.000 và l5% SO"
    expect(splitConfusables(t).map((p) => p.text).join("")).toBe(t)
  })
})

const kinds = (segs: ReturnType<typeof diffSegments>) => new Set(segs.map((s) => s.kind))

describe("extractNumbers", () => {
  it("khớp NUMBER_RE của metrics.py", () => {
    expect(extractNumbers("Doanh thu 1.250.000 triệu, tăng 15% so với 2024.")).toEqual([
      "1.250.000",
      "15%",
      "2024",
    ])
    expect(extractNumbers("1.25O.000")).toEqual(["1.25", "000"])
  })
})

describe("diffSegments", () => {
  it("sửa đúng thì tô fix, không có bad", () => {
    const segs = diffSegments("NĂM 2O24", "NĂM 2024", "NĂM 2024")
    expect(segs).toContainEqual({ text: "0", kind: "fix" })
    expect(kinds(segs).has("bad")).toBe(false)
    expect(visibleText(segs)).toBe("NĂM 2024")
  })

  it("đổi 1.250 thành 1.205 trên dòng đúng: cả con số là num, không chữ số nào là fix", () => {
    const segs = diffSegments("Doanh thu 1.250 tỷ", "Doanh thu 1.205 tỷ", "Doanh thu 1.250 tỷ")
    expect(
      segs
        .filter((s) => s.kind === "num")
        .map((s) => s.text)
        .join(""),
    ).toBe("1.205")
    expect(kinds(segs).has("fix")).toBe(false)
    expect(kinds(segs).has("del-bad")).toBe(true)
  })

  it("mô hình chỉ XOÁ ký tự làm hỏng số (2O24 -> 224) vẫn bị khoanh", () => {
    const segs = diffSegments("QUẦN TRỊ CÔNG TY NĂM 2O24", "QUẦN TRỊ CÔNG TY NĂM 224.", "QUẢN TRỊ CÔNG TY NĂM 2024")
    expect(
      segs
        .filter((s) => s.kind === "num")
        .map((s) => s.text)
        .join(""),
    ).toBe("224")
    // "2", "O" bị xoá và "24" cùng thuộc một vòng khoanh.
    const ringed = segs.filter((s) => s.ring !== undefined)
    expect(new Set(ringed.map((s) => s.ring)).size).toBe(1)
    expect(ringed.map((s) => s.text).join("")).toBe("2O24")
  })

  it("sửa đúng số (2O24 -> 2024) không bị khoanh", () => {
    const segs = diffSegments("NĂM 2O24", "NĂM 2024", "NĂM 2024")
    expect(kinds(segs).has("num")).toBe(false)
  })

  it("số sai giữ nguyên từ OCR là lỗi còn sót, không khoanh", () => {
    const segs = diffSegments("tăng l5% và 1.25O", "tăng l5% và 1.25O", "tăng 15% và 1.250")
    expect(kinds(segs).has("num")).toBe(false)
    expect(kinds(segs).has("miss")).toBe(true)
  })

  it("không có đáp án: đổi chữ là edit, đổi số là num", () => {
    const segs = diffSegments("chỉ phí 500", "chi phí 505")
    const k = kinds(segs)
    expect(k.has("edit")).toBe(true)
    expect(k.has("num")).toBe(true)
    expect(k.has("fix")).toBe(false)
    expect(visibleText(segs)).toBe("chi phí 505")
  })

  it("lỗi còn sót là miss", () => {
    expect(kinds(diffSegments("thuan", "thuan", "thuần")).has("miss")).toBe(true)
  })

  it("dòng giữ nguyên và đúng: toàn bộ là same", () => {
    expect(diffSegments("chi phí thuê", "chi phí thuê", "chi phí thuê")).toEqual([
      { text: "chi phí thuê", kind: "same" },
    ])
  })

  it("chuẩn hoá NFC và khoảng trắng trước khi so", () => {
    const nfd = "thuần   1.250"
    expect(diffSegments(nfd, "thuần 1.250", "thuần 1.250")).toEqual([{ text: "thuần 1.250", kind: "same" }])
  })

  it("xoá đúng ký tự thừa là del-ok", () => {
    const segs = diffSegments("cho.các khoản", "cho các khoản", "cho các khoản")
    expect(kinds(segs).has("del-ok")).toBe(true)
    expect(visibleText(segs)).toBe("cho các khoản")
  })
})

describe("coalesceChanges", () => {
  it("gom thay đổi đan xen thành một vùng xoá rồi một vùng thêm", () => {
    const parts = coalesceChanges([
      { value: "đạt " },
      { value: "a", removed: true },
      { value: "b" },
      { value: "c", added: true },
      { value: " ", },
      { value: "d", removed: true },
      { value: " đồng" },
    ])
    expect(parts).toEqual([
      { value: "đạt " },
      { value: "ab d", removed: true },
      { value: "bc ", added: true },
      { value: " đồng" },
    ])
  })
  it("không gộp đoạn chữ số: 2O24 -> 224 vẫn chỉ xoá chữ O", () => {
    const segs = diffSegments("NĂM 2O24", "NĂM 224")
    expect(segs.filter((s) => s.kind.startsWith("del")).map((s) => s.text)).toEqual(["O"])
  })
  it("bản sửa viết lại cả cụm vẫn ghép lại đúng và ít mảnh hơn", () => {
    const src = "Doanh thu năm 2025 đạt 1200000 đồng"
    const pred = "Doanh thu năm 2025 đạt 12 Güng 22."
    const segs = diffSegments(src, pred)
    expect(visibleText(segs)).toBe(pred)
    expect(segs.filter((s) => s.kind.startsWith("del")).length).toBeLessThanOrEqual(2)
  })
})

describe("splitDisplay", () => {
  it("hiện ký tự vô hình thành mã Unicode", () => {
    expect(splitDisplay("đ\u200Bồng")).toEqual([
      { text: "đ", kind: "plain" },
      { text: "U+200B", kind: "invisible" },
      { text: "ồng", kind: "plain" },
    ])
  })
  it("dấu thanh đứng riêng được gắn lên vòng tròn chấm", () => {
    expect(splitDisplay("\u0300")[0].text).toBe("\u25CC\u0300")
  })
  it("vẫn tô chữ cái lẫn trong số", () => {
    expect(splitDisplay("2O24").find((p) => p.kind === "confusable")?.text).toBe("O")
  })
})

describe("ký tự vô hình trong ô nhập", () => {
  it("đếm và xoá", () => {
    const t = "đ\u200Bồng\u00AD 1.250\uFEFF"
    expect(countInvisible(t)).toBe(3)
    expect(stripInvisible(t)).toBe("đồng 1.250")
  })
})
