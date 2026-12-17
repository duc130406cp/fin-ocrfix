import { afterEach, describe, expect, it, vi } from "vitest"

import { GET } from "../app/api/[...path]/route"

afterEach(() => vi.unstubAllGlobals())

describe("document export proxy", () => {
  it.each([
    ["export.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", [80, 75, 3, 4, 0, 128, 255]],
    ["report.html", "text/html; charset=utf-8", [...new TextEncoder().encode("Tổng tài sản")]],
    ["report.pdf", "application/pdf", [37, 80, 68, 70, 0, 128, 255]],
  ])("preserves bytes and download headers for %s", async (file, type, bytes) => {
    const body = new Uint8Array(bytes)
    const disposition = `attachment; filename="doc_test-${file}"`
    const fetchMock = vi.fn().mockResolvedValue(new Response(body, {
      headers: { "content-type": type, "content-disposition": disposition, "cache-control": "no-store" },
    }))
    vi.stubGlobal("fetch", fetchMock)
    const response = await GET(new Request(`http://localhost/api/document/doc_test/${file}`), {
      params: Promise.resolve({ path: ["document", "doc_test", file] }),
    })
    expect(response.status).toBe(200)
    expect(response.headers.get("content-type")).toBe(type)
    expect(response.headers.get("content-disposition")).toBe(disposition)
    expect(response.headers.get("cache-control")).toBe("no-store")
    expect(new Uint8Array(await response.arrayBuffer())).toEqual(body)
    expect(fetchMock.mock.calls[0][0]).toMatch(new RegExp(`/api/document/doc_test/${file.replace(".", "\\.")}$`))
  })

  it("preserves session errors for download requests", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(Response.json({ detail: "Không tìm thấy phiên tài liệu." }, { status: 404 })))
    const response = await GET(new Request("http://localhost/api/document/doc_missing/report.pdf"), {
      params: Promise.resolve({ path: ["document", "doc_missing", "report.pdf"] }),
    })
    expect(response.status).toBe(404)
    expect(await response.json()).toEqual({ detail: "Không tìm thấy phiên tài liệu." })
  })
})
