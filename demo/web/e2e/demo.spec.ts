import { expect, test } from "@playwright/test"
import fs from "node:fs"
import path from "node:path"

test("offline replay is labelled and can be exported", async ({ page }) => {
  await page.route("**/api/**", (route) => route.fulfill({
    status: 503, contentType: "application/json", body: JSON.stringify({ detail: "API đang tắt" }),
  }))
  await page.goto("/")
  await page.getByText("Ví dụ dev và phát lại kết quả", { exact: true }).click()
  await page.getByRole("button", { name: "VI · Khôi phục số nhưng còn lỗi dấu câu" }).click()
  await expect(page.getByRole("status").filter({ hasText: "Phát lại kết quả test đã lưu" })).toBeVisible()
  await expect(page.getByText("vi_8a5413b452e4c8ed_heavy", { exact: false })).toBeVisible()
  const downloadPromise = page.waitForEvent("download")
  await page.getByRole("button", { name: "Xuất kết quả JSON" }).click()
  const download = await downloadPromise
  const downloadedPath = await download.path()
  const data = JSON.parse(fs.readFileSync(downloadedPath!, "utf8"))
  expect(data.mode).toBe("replay")
  expect(data.sample_ids).toEqual(["vi_8a5413b452e4c8ed_heavy"])
  await page.screenshot({ path: "test-results/replay-desktop.png", fullPage: true })
})

test("replay works on a narrow screen", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto("/")
  await page.getByText("Ví dụ dev và phát lại kết quả", { exact: true }).click()
  await page.getByRole("button", { name: "EN · Khôi phục dòng OCR nhiễu nặng" }).click()
  await expect(page.getByRole("heading", { name: "Bản soát" })).toBeVisible()
  const widths = await page.evaluate(() => ({ body: document.documentElement.scrollWidth, viewport: innerWidth }))
  expect(widths.body).toBeLessThanOrEqual(widths.viewport + 2)
  await page.screenshot({ path: "test-results/replay-mobile.png", fullPage: true })
})

test("baseline request goes through the Next.js proxy", async ({ request }) => {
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
  const response = await request.post("/api/correct", { data: {
    lang: "en", text: "a b\nc d", target: "a b", models: ["baseline"],
  } })
  expect(response.status()).toBe(422)
})

test("actual Vietnamese model can be run from the browser", async ({ page }) => {
  test.skip(process.env.DEMO_LIVE_MODELS !== "1", "Enable when the checkpoint is installed.")
  await page.goto("/")
  await page.getByText(/Chọn mô hình \(/).click()
  await page.getByRole("checkbox", { name: /BARTpho · bmd1905/ }).uncheck()
  await page.getByRole("checkbox", { name: /Không sửa/ }).uncheck()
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
    await page.goto(`/?lang=${lang}`)
    await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve(`../fixtures/report-${lang}.png`))
    await expect(page.getByRole("img", { name: /Tài liệu gốc/ })).toBeVisible()
    await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
    await expect(page.getByText(/Đã đọc \d+ dòng từ trang/)).toBeVisible({ timeout: 30000 })
    await expect(page.getByLabel("Văn bản OCR", { exact: true })).toContainText(lang === "en" ? /Revenue/ : /Doanh thu/)
    await page.getByRole("button", { name: "Xem dòng 2 trên tài liệu", exact: true }).click()
    await expect(page.getByTestId("document-canvas").locator('button[aria-pressed="true"]')).toHaveAttribute("aria-label", "Vị trí dòng 2")
    if (lang === "vi" && process.env.DEMO_LIVE_MODELS === "1") {
      await page.getByText(/Chọn mô hình \(/).click()
      await page.getByRole("checkbox", { name: /BARTpho · bmd1905/ }).uncheck()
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

test("PDF page navigation clears the previous region", async ({ page }) => {
  await page.goto("/")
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
  await page.goto("/?lang=en")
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
  await page.goto("/?lang=en")
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-two-pages.pdf"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  await expect(page.getByText(/Đã đọc 2 dòng từ trang/)).toBeVisible()
  await page.getByLabel("Dùng dòng 1 để sửa", { exact: true }).uncheck()
  await page.getByText(/Chọn mô hình \(/).click()
  await page.getByRole("checkbox", { name: /CoEdIT large/ }).uncheck()
  await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
  await expect(page.getByRole("status").filter({ hasText: "Kết quả chạy trực tiếp" })).toBeVisible()
  await page.getByRole("button", { name: "Đối chiếu dòng 2", exact: true }).click()
  await expect(page.getByTestId("document-canvas").locator('button[aria-pressed="true"]')).toHaveAttribute("aria-label", "Vị trí dòng 2")
  const downloadPromise = page.waitForEvent("download")
  await page.getByRole("button", { name: "Xuất kết quả JSON" }).click()
  const download = await downloadPromise
  const exported = JSON.parse(fs.readFileSync((await download.path())!, "utf8"))
  expect(exported.document.page).toBe(1)
  expect(exported.document.kind).toBe("pdf")
  expect(exported.document.image_url).toBeUndefined()
  expect(exported.source_line_ids).toEqual([exported.ocr_lines[1].id])
  expect(exported.lines).toEqual([exported.ocr_lines[1].text])
  expect(exported.results[0].stats[0].cer_pred).toBeNull()
  fs.writeFileSync("test-results/document-result.json", JSON.stringify(exported, null, 2) + "\n")
  await expect(page.getByText("Số đã đổi, cần kiểm tra", { exact: true })).toBeVisible()
  await expect(page.getByText("Con số bị đổi sai", { exact: true })).toHaveCount(0)
  await page.getByText(/Chọn mô hình \(/).click()
  await page.screenshot({ path: "test-results/document-workbench.png", fullPage: true })
})

test("cropped PDF OCR keeps page coordinates and digital pages still run through OCR", async ({ page }) => {
  test.skip(process.env.DEMO_LIVE_OCR !== "1", "Requires actual OCR.")
  await page.goto("/?lang=en")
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
