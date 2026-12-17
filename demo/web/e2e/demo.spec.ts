import { expect, test, type Page } from "@playwright/test"
import fs from "node:fs"
import path from "node:path"
import type { CorrectResponse, ReviewEdit } from "../lib/api"
import replay from "../public/replay.json"

const mockOnly = process.env.DEMO_E2E_MOCK_ONLY === "1"
const reviewReplay = replay.cases[0].response as CorrectResponse
const numbersReplay = replay.cases[1].response as CorrectResponse

async function mockCatalog(page: Page) {
  await page.route("**/api/health", (route) => route.fulfill({ json: {
    status: "ok", device: "cpu", gpu: null, tesseract: "5.3.4", tesseract_languages: ["vie", "eng"],
    busy: false, loaded: [], limits: { max_lines: 2000, batch_lines: 20, max_chars_per_line: 600 },
  } }))
  await page.route("**/api/models", (route) => route.fulfill({ json: {
    defaults: { vi: ["catalog-model"], en: ["catalog-model"] },
    models: Object.fromEntries(["vi", "en"].map((lang) => [lang, [
      { id: "catalog-model", name: "Mô hình từ danh mục", family: "seq2seq", note: "Mẫu kiểm thử", downloaded: true, loaded: true, modes: ["ocr"] },
      { id: "grammar-model", name: "Mẫu ngữ pháp", family: "seq2seq", downloaded: true, loaded: true, modes: ["grammar"] },
    ]])),
  } }))
  await page.route("**/api/examples", (route) => route.fulfill({ json: { vi: [], en: [] } }))
}

test("review filters, safe bulk decisions, server 409 focus and authoritative export", async ({ page }) => {
  await mockCatalog(page)
  const result = structuredClone(numbersReplay)
  result.mode = "live"
  result.results[0].model = "catalog-model"
  result.results[0].name = "Mô hình từ danh mục"
  const edits = result.results[0].review_edits!
  const number = edits.find((edit) => edit.touches_number)!
  const accent = edits.find((edit) => !edit.touches_number)!
  await page.route("**/api/correct", (route) => route.fulfill({ json: result }))
  const payloads: { decisions: Record<string, string> }[] = []
  await page.route("**/api/export", (route) => {
    const payload = route.request().postDataJSON()
    payloads.push(payload)
    return route.fulfill(payload.decisions[number.id]
      ? { json: { text: "Nội dung được máy chủ dựng lại", decisions: payload.decisions } }
      : { status: 409, json: { detail: { pending_number_edits: [number] } } })
  })
  await page.goto("/?mode=lab")
  await page.getByText(/Chọn mô hình \(/).click()
  await expect(page.getByRole("checkbox", { name: /Mô hình từ danh mục/ })).toBeChecked()
  await expect(page.getByRole("checkbox", { name: /Mẫu ngữ pháp/ })).toHaveCount(0)
  await page.getByLabel("Văn bản OCR", { exact: true }).fill(result.lines.join("\n"))
  await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
  await expect(page.getByRole("table", { name: "Chỉnh sửa cần duyệt" }).locator("tbody tr")).toHaveCount(2)
  await page.getByRole("button", { name: "Chấp nhận tất cả an toàn", exact: true }).click()
  await expect(page.getByTestId("final-preview")).toHaveText(result.lines[0].replace("phi", "phí"))
  await page.getByLabel("Chỉ chờ duyệt", { exact: true }).check()
  await expect(page.getByRole("table", { name: "Chỉnh sửa cần duyệt" }).locator("tbody tr")).toHaveCount(1)
  await page.getByLabel("Loại chỉnh sửa").selectOption("Dấu")
  await expect(page.getByText("Không có chỉnh sửa phù hợp bộ lọc.")).toBeVisible()
  await page.getByRole("button", { name: "Xuất văn bản cuối", exact: true }).click()
  await expect(page.getByRole("alert").filter({ hasText: "đang chặn xuất" })).toBeVisible()
  await expect(page.locator(`tr[data-edit-id="${number.id}"]`)).toBeFocused()
  await expect(page.getByLabel("Loại chỉnh sửa")).toHaveValue("all")
  expect(payloads[0].decisions).toEqual({ [accent.id]: "accept" })
  await page.locator(`tr[data-edit-id="${number.id}"]`).getByRole("button", { name: /^Từ chối chỉnh sửa/ }).click()
  await expect(page.getByRole("alert").filter({ hasText: "đang chặn xuất" })).toHaveCount(0)
  const downloading = page.waitForEvent("download")
  await page.getByRole("button", { name: "Xuất văn bản cuối", exact: true }).click()
  const download = await downloading
  expect(fs.readFileSync((await download.path())!, "utf8")).toBe("Nội dung được máy chủ dựng lại")
  expect(payloads[1].decisions).toEqual({ [accent.id]: "accept", [number.id]: "reject" })
  await page.getByRole("button", { name: "Từ chối tất cả", exact: true }).click()
  await expect(page.getByTestId("final-preview")).toHaveText(result.lines[0])
})

test("whole-page correction retains reviewed batches when another batch fails", async ({ page }) => {
  await mockCatalog(page)
  let releaseSecond: () => void = () => {}
  const secondGate = new Promise<void>((resolve) => { releaseSecond = resolve })
  let requests = 0
  await page.route("**/api/correct", async (route) => {
    const payload = route.request().postDataJSON()
    const lines = payload.text.split("\n") as string[]
    expect(lines.length).toBeLessThanOrEqual(20)
    requests += 1
    if (requests === 2) {
      await secondGate
      return route.fulfill({ status: 500, json: { detail: "Lỗi riêng lô thứ hai" } })
    }
    const edits: ReviewEdit[] = requests === 1 ? structuredClone(reviewReplay.results[0].review_edits!) : []
    const predictions = [...lines]
    if (edits.length) predictions[0] = predictions[0].replace("phi", "phí")
    return route.fulfill({ json: { mode: "live", lang: "vi", lines, targets: null, warnings: [],
      results: [{ model: "catalog-model", name: "Mô hình từ danh mục", predictions, stats: null, error: null, seconds: 0,
        source: payload.text, prediction: predictions.join("\n"), review_edits: edits }] } })
  })
  await page.goto("/?mode=lab")
  const lines = Array.from({ length: 41 }, (_, index) => `${reviewReplay.lines[0]} ${index}`)
  await page.getByLabel("Văn bản OCR", { exact: true }).fill(lines.join("\n"))
  await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
  await expect(page.getByText("Đã xử lý 1/3 lô", { exact: true })).toBeVisible()
  await page.getByRole("button", { name: /^Chấp nhận chỉnh sửa/ }).click()
  await expect(page.getByTestId("final-preview")).toContainText("chi phí trong nam nay tang 0")
  releaseSecond()
  await expect(page.getByText("Đã xử lý 3/3 lô", { exact: true })).toBeVisible()
  await expect(page.getByRole("alert").filter({ hasText: "Lỗi riêng lô thứ hai" }).first()).toBeVisible()
  await expect(page.getByTestId("final-preview")).toContainText("chi phí trong nam nay tang 0")
  await expect(page.getByTestId("final-preview")).toContainText(lines[40])
  await expect(page.getByRole("button", { name: "Xuất văn bản cuối", exact: true })).toBeDisabled()
  expect(requests).toBe(3)
})

test("OCR shows word confidence, bypassed lines, engine version and selects the whole page", async ({ page }) => {
  await mockCatalog(page)
  await page.route("**/api/document", (route) => route.fulfill({ json: { name: "Mẫu", kind: "image", page: 1, page_count: 1,
    width: 100, height: 100, sha256: "fixture", image_url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jbuYAAAAASUVORK5CYII=" } }))
  await page.route("**/api/ocr", (route) => {
    const line_boxes = Array.from({ length: 24 }, (_, index) => ({ id: `line-${index}`, text: "100",
      bbox: { x: 0, y: index * 4, width: 40, height: 3 }, words: [{ text: "100", conf: 42 }],
      bypass: true, bypass_reasons: ["short_line", "number_only"], needs_review: true }))
    return route.fulfill({ json: { text: line_boxes.map((line) => line.text).join("\n"), lines: 24, line_boxes,
      page: 1, page_count: 1, width: 100, height: 100, lang: "vi", sha256: "fixture", region: null, tesseract_version: "5.3.4" } })
  })
  await page.route("**/api/correct", (route) => {
    const payload = route.request().postDataJSON()
    expect(payload.line_boxes).toHaveLength(payload.text.split("\n").length)
    expect(payload.line_boxes[0].words).toEqual([{ text: "100", conf: 42 }])
    return route.fulfill({ json: { mode: "live", lang: "vi", lines: payload.text.split("\n"), targets: null, results: [], warnings: [] } })
  })
  await page.goto("/?mode=lab")
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-vi.png"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  await expect(page.getByText("Phiên bản Tesseract: 5.3.4")).toBeVisible()
  await expect(page.getByLabel("Văn bản OCR").getByRole("checkbox", { checked: true })).toHaveCount(24)
  await expect(page.getByText(/Bỏ qua bộ sửa: dưới 5 từ, ô chỉ có số/)).toHaveCount(24)
  await expect(page.getByLabel("100, Độ tin cậy OCR: 42%", { exact: true })).toHaveCount(24)
  await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
  await expect(page.getByText("Đã xử lý 2/2 lô", { exact: true })).toBeVisible()
})

test("offline replay is labelled and supports accept and reject without an API", async ({ page }) => {
  await page.route("**/api/**", (route) => route.fulfill({
    status: 503, contentType: "application/json", body: JSON.stringify({ detail: "API đang tắt" }),
  }))
  await page.goto("/?mode=lab")
  await page.getByText("Ví dụ dev và phát lại kết quả", { exact: true }).click()
  await page.getByRole("button", { name: "Duyệt chỉnh sửa mẫu đã lưu" }).click()
  await expect(page.getByRole("status").filter({ hasText: "Phát lại kết quả đã lưu" })).toBeVisible()
  await expect(page.getByTestId("final-preview")).toHaveText(reviewReplay.lines[0])
  await page.getByRole("button", { name: /^Chấp nhận chỉnh sửa/ }).focus()
  await page.keyboard.press("Enter")
  await expect(page.getByTestId("final-preview")).toHaveText(reviewReplay.results[0].prediction!)
  await page.getByRole("button", { name: /^Từ chối chỉnh sửa/ }).click()
  await expect(page.getByTestId("final-preview")).toHaveText(reviewReplay.lines[0])
  await page.getByRole("button", { name: "Xuất văn bản cuối", exact: true }).click()
  await expect(page.getByRole("alert").filter({ hasText: "API đang tắt" })).toBeVisible()
  await page.screenshot({ path: "test-results/replay-desktop.png", fullPage: true })
})

test("replay works on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto("/?mode=lab")
  await page.getByText("Ví dụ dev và phát lại kết quả", { exact: true }).click()
  await page.getByRole("button", { name: "Duyệt số trong mẫu phát lại" }).click()
  await expect(page.getByRole("heading", { name: "Bản soát" })).toBeVisible()
  const widths = await page.evaluate(() => ({ body: document.documentElement.scrollWidth, viewport: innerWidth }))
  expect(widths.body).toBeLessThanOrEqual(widths.viewport + 2)
  await page.screenshot({ path: "test-results/replay-mobile.png", fullPage: true })
})

test("baseline request goes through the Next.js proxy", async ({ request }) => {
  test.skip(mockOnly, "Requires the Python API.")
  const response = await request.post("/api/correct", { data: {
    lang: "vi", text: "NĂM 2O24", target: "NĂM 2024", models: ["baseline"],
  } })
  expect(response.ok()).toBeTruthy()
  const data = await response.json()
  expect(data.mode).toBe("live")
  expect(data.results[0].stats[0].number_set_match).toBe(false)
  expect(data.results[0].stats[0].broken_valid_numbers).toBe(false)
})

test("mismatched answers are rejected before inference", async ({ request }) => {
  test.skip(mockOnly, "Requires the Python API.")
  const response = await request.post("/api/correct", { data: {
    lang: "en", text: "a b\nc d", target: "a b", models: ["baseline"],
  } })
  expect(response.status()).toBe(422)
})

test("actual Vietnamese model can be run from the browser", async ({ page }) => {
  test.skip(process.env.DEMO_LIVE_MODELS !== "1", "Enable when the checkpoint is installed.")
  await page.goto("/?mode=lab")
  await page.getByText(/Chọn mô hình \(/).click()
  await page.getByLabel("Văn bản OCR", { exact: true }).fill("Doanh thu thuan nam 2024 dat 100 ty dong.")
  await page.getByText("Đánh giá với đáp án chuẩn", { exact: true }).click()
  await page.getByLabel("Đáp án", { exact: false }).fill("Doanh thu thuần năm 2024 đạt 100 tỷ đồng.")
  const responsePromise = page.waitForResponse((response) => response.url().endsWith("/api/correct"))
  await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
  await expect(page.getByLabel("Văn bản OCR", { exact: true })).toBeDisabled()
  await expect(page.getByRole("status").filter({ hasText: "Kết quả chạy trực tiếp" })).toBeVisible({ timeout: 100000 })
  await expect(page.getByLabel("Văn bản OCR", { exact: true })).toBeEnabled()
  const result = await (await responsePromise).json()
  expect(result.results[0].error).toBeNull()
  expect(result.results[0].predictions).toHaveLength(1)
  await page.screenshot({ path: "test-results/live-model.png", fullPage: true })
})

for (const lang of ["en", "vi"]) {
  test(`image upload performs actual OCR (${lang})`, async ({ page }) => {
    test.skip(process.env.DEMO_LIVE_OCR !== "1", "Enable with Tesseract and language data installed.")
    await page.goto(`/?mode=lab&lang=${lang}`)
    await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve(`../fixtures/report-${lang}.png`))
    await expect(page.getByRole("img", { name: /Tài liệu gốc/ })).toBeVisible()
    await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
    await expect(page.getByText(/Đã đọc \d+ dòng từ trang/)).toBeVisible({ timeout: 30000 })
    await expect(page.getByLabel("Văn bản OCR", { exact: true })).toContainText(lang === "en" ? /Revenue/ : /Doanh thu/)
    await page.getByRole("button", { name: "Xem dòng 2 trên tài liệu", exact: true }).click()
    await expect(page.getByTestId("document-canvas").locator('button[aria-pressed="true"]')).toHaveAttribute("aria-label", "Vị trí dòng 2")
    if (lang === "vi" && process.env.DEMO_LIVE_MODELS === "1") {
      await page.getByText(/Chọn mô hình \(/).click()
      const response = page.waitForResponse((value) => value.url().endsWith("/api/correct"))
      await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
      const data = await (await response).json()
      expect(data.results.find((model: { model: string }) => model.model !== "baseline").error).toBeNull()
      await expect(page.getByRole("status").filter({ hasText: "Kết quả chạy trực tiếp" })).toBeVisible()
      await page.getByText(/Chọn mô hình \(/).click()
      await page.screenshot({ path: "test-results/live-document.png", fullPage: true })
    }
  })
}

test("OCR engine can be chosen per language", async ({ page }) => {
  test.skip(process.env.DEMO_LIVE_OCR !== "1", "Requires actual OCR.")
  await page.goto("/?mode=lab")
  const select = page.getByLabel("Bộ OCR")
  await expect(select).toHaveValue("rapidocr+vietocr")
  await expect(select.locator("option")).toHaveText(["RapidOCR + VietOCR (mặc định)", "RapidOCR", "Tesseract"])
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-vi.png"))
  await expect(page.getByRole("img", { name: /Tài liệu gốc/ })).toBeVisible()
  for (const engine of ["tesseract", "rapidocr+vietocr"]) {
    await select.selectOption(engine)
    const response = page.waitForResponse((value) => value.url().endsWith("/api/ocr"))
    await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
    expect((await (await response).json()).engine).toBe(engine)
    await expect(page.getByLabel("Văn bản OCR", { exact: true })).toContainText(/Doanh thu/)
  }
  await page.goto("/?mode=lab&lang=en")
  await expect(select).toHaveValue("rapidocr")
  await expect(select.locator("option")).toHaveCount(2)
})

test("PDF page navigation clears the previous region", async ({ page }) => {
  test.skip(mockOnly, "Requires the Python API.")
  await page.goto("/?mode=lab")
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-two-pages.pdf"))
  await expect(page.getByLabel("Trang tài liệu")).toHaveValue("1")
  const firstImage = await page.getByRole("img", { name: /Tài liệu gốc/ }).getAttribute("src")
  await page.getByRole("button", { name: "Khoanh vùng", exact: true }).click()
  const box = await page.getByTestId("document-canvas").boundingBox()
  expect(box).not.toBeNull()
  await page.mouse.move(box!.x + box!.width * .05, box!.y + box!.height * .01)
  await page.mouse.down()
  await page.mouse.move(box!.x + box!.width * .9, box!.y + box!.height * .12, { steps: 8 })
  await page.mouse.up()
  await expect(page.getByTestId("document-region")).toBeVisible()
  await page.getByRole("button", { name: "Trang sau", exact: true }).click()
  await expect(page.getByLabel("Trang tài liệu")).toHaveValue("2")
  await expect(page.getByTestId("document-region")).toHaveCount(0)
  await expect(page.getByRole("img", { name: /Tài liệu gốc/ })).not.toHaveAttribute("src", firstImage!)
  await expect(page.getByRole("button", { name: "Trang sau", exact: true })).toBeDisabled()
  await page.setViewportSize({ width: 390, height: 844 })
  const widths = await page.evaluate(() => ({ body: document.documentElement.scrollWidth, viewport: innerWidth }))
  expect(widths.body).toBeLessThanOrEqual(widths.viewport + 2)
})

test("long OCR pages remain visible and limit only the inference selection", async ({ page }) => {
  test.skip(mockOnly, "Requires document rendering from the Python API.")
  await page.route("**/api/health", (route) => route.fulfill({ json: {
    status: "ok", device: "cpu", gpu: null, tesseract: "test", tesseract_languages: ["eng", "vie"],
    loaded: [], busy: false, limits: { max_lines: 20, max_chars_per_line: 600 },
  } }))
  await page.route("**/api/ocr", (route) => {
    const line_boxes = Array.from({ length: 24 }, (_, i) => ({ id: `line-${i}`, text: `Revenue row ${i + 1}`,
      bbox: { x: 10, y: i * 6, width: 200, height: 5 } }))
    return route.fulfill({ json: { text: line_boxes.map((line) => line.text).join("\n"), lines: 24, line_boxes,
      page: 1, page_count: 1, width: 1100, height: 180, lang: "en", sha256: "test", region: null } })
  })
  await page.goto("/?mode=lab&lang=en")
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-en.png"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  await expect(page.getByLabel("Văn bản OCR").getByRole("checkbox")).toHaveCount(24)
  await expect(page.getByLabel("Dùng dòng 21 để sửa", { exact: true })).toBeDisabled()
  await page.getByLabel("Dùng dòng 1 để sửa", { exact: true }).uncheck()
  await expect(page.getByLabel("Dùng dòng 21 để sửa", { exact: true })).toBeEnabled()
  await page.getByLabel("Dùng dòng 21 để sửa", { exact: true }).check()
  await expect(page.getByLabel("Văn bản OCR").getByRole("checkbox", { checked: true })).toHaveCount(20)
})

test("PDF OCR and correction export keep the selected line linked to its original coordinates", async ({ page }) => {
  test.skip(process.env.DEMO_LIVE_OCR !== "1", "Requires actual OCR.")
  await page.goto("/?mode=lab&lang=en")
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-two-pages.pdf"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  await expect(page.getByText(/Đã đọc 2 dòng từ trang/)).toBeVisible()
  await page.getByLabel("Dùng dòng 1 để sửa", { exact: true }).uncheck()
  await page.getByText(/Chọn mô hình \(/).click()
  for (const checkbox of await page.getByRole("group", { name: "Mô hình so sánh", exact: true }).getByRole("checkbox").all()) await checkbox.uncheck()
  await page.getByRole("checkbox", { name: /Không sửa/ }).check()
  await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
  await expect(page.getByRole("status").filter({ hasText: "Kết quả chạy trực tiếp" })).toBeVisible()
  await page.getByRole("button", { name: "Đối chiếu dòng 2", exact: true }).click()
  await expect(page.getByTestId("document-canvas").locator('button[aria-pressed="true"]')).toHaveAttribute("aria-label", "Vị trí dòng 2")
  const downloadPromise = page.waitForEvent("download")
  await page.getByRole("button", { name: "Xuất văn bản cuối", exact: true }).click()
  const download = await downloadPromise
  const exported = fs.readFileSync((await download.path())!, "utf8")
  await expect(page.getByTestId("final-preview")).toHaveText(exported)
  fs.writeFileSync("test-results/document-result.txt", exported)
  await expect(page.getByText("Số đã đổi, cần kiểm tra", { exact: true })).toBeVisible()
  await expect(page.getByText("Con số bị đổi sai", { exact: true })).toHaveCount(0)
  await page.getByText(/Chọn mô hình \(/).click()
  await page.screenshot({ path: "test-results/document-workbench.png", fullPage: true })
})

test("cropped PDF OCR keeps page coordinates and digital pages still run through OCR", async ({ page }) => {
  test.skip(process.env.DEMO_LIVE_OCR !== "1", "Requires actual OCR.")
  await page.goto("/?mode=lab&lang=en")
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-two-pages.pdf"))
  await page.getByRole("button", { name: "Khoanh vùng", exact: true }).click()
  const box = (await page.getByTestId("document-canvas").boundingBox())!
  await page.mouse.move(box.x + box.width * .01, box.y + box.height * .01)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * .95, box.y + box.height * .12, { steps: 8 })
  await page.mouse.up()
  const response = page.waitForResponse((value) => value.url().endsWith("/api/ocr"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  const data = await (await response).json()
  expect(data.lines).toBe(2)
  expect(data.text).toContain("Revenue")
  expect(data.region.y).toBeGreaterThan(0)
  for (const line of data.line_boxes) {
    expect(line.bbox.x).toBeGreaterThanOrEqual(Math.floor(data.region.x * data.width))
    expect(line.bbox.y).toBeGreaterThanOrEqual(Math.floor(data.region.y * data.height))
  }
  await page.getByRole("button", { name: "Trang sau", exact: true }).click()
  await expect(page.getByLabel("Trang tài liệu")).toHaveValue("2")
  await expect(page.getByLabel("Văn bản OCR", { exact: true })).toHaveValue("")
  await expect(page.getByTestId("document-region")).toHaveCount(0)
  const secondResponse = page.waitForResponse((value) => value.url().endsWith("/api/ocr"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  await expect(page.getByLabel("Văn bản OCR", { exact: true })).toContainText("Cash flows in 2024")
  fs.writeFileSync("test-results/document-ocr.json", JSON.stringify({
    scope: "Synthetic PDF fixture; scanned page crop and digital page rendered through Tesseract, not a quality benchmark",
    cropped: data, digital: await (await secondResponse).json(),
  }, null, 2) + "\n")
})
