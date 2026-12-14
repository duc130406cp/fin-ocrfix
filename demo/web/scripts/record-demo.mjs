import { chromium } from "@playwright/test"
import fs from "node:fs/promises"
import path from "node:path"

const artifacts = path.resolve("test-results/recordings")
await fs.mkdir(artifacts, { recursive: true })
const browser = await chromium.launch()
const context = await browser.newContext({
  viewport: { width: 1440, height: 1000 },
  recordVideo: { dir: artifacts, size: { width: 1440, height: 1000 } },
})
const page = await context.newPage()
const video = page.video()
const baseURL = process.env.DEMO_WEB_URL ?? "http://127.0.0.1:3017"
try {
  await page.goto(baseURL)
  await page.getByText("Ví dụ dev và phát lại kết quả", { exact: true }).click()
  await page.getByRole("button", { name: "Duyệt chỉnh sửa mẫu đã lưu" }).click()
  await page.getByRole("button", { name: /^Chấp nhận chỉnh sửa/ }).click()
  await page.waitForTimeout(2500)
  await page.screenshot({ path: path.join(artifacts, "replay.png"), fullPage: true })
  await page.getByRole("button", { name: "Duyệt số trong mẫu phát lại" }).click()
  await page.getByRole("button", { name: "Chấp nhận tất cả an toàn", exact: true }).click()
  await page.waitForTimeout(2500)
  await page.goto(`${baseURL}/?lang=en`)
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-two-pages.pdf"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  await page.getByRole("button", { name: "Xem dòng 2 trên tài liệu", exact: true }).waitFor()
  await page.getByRole("button", { name: "Xem dòng 2 trên tài liệu", exact: true }).click()
  await page.waitForTimeout(2500)
  await page.screenshot({ path: path.join(artifacts, "document.png"), fullPage: true })
  await page.getByRole("button", { name: "Trang sau", exact: true }).click()
  await page.getByLabel("Trang tài liệu").waitFor()
  await page.waitForTimeout(1500)
  await page.goto(`${baseURL}/?lang=vi`)
  await page.getByLabel("Tải ảnh hoặc PDF").setInputFiles(path.resolve("../fixtures/report-vi.png"))
  await page.getByRole("button", { name: "Chạy OCR", exact: true }).click()
  await page.getByRole("button", { name: "Xem dòng 1 trên tài liệu", exact: true }).waitFor()
  await page.getByRole("button", { name: "Chạy so sánh", exact: true }).click()
  await page.getByRole("status").filter({ hasText: "Kết quả chạy trực tiếp" }).waitFor({ timeout: 120000 })
  await page.waitForTimeout(3500)
  await page.screenshot({ path: path.join(artifacts, "live.png"), fullPage: true })
} finally {
  await context.close()
  if (video) {
    await video.saveAs(path.join(artifacts, "walkthrough.webm"))
    await video.delete()
  }
  await browser.close()
}
