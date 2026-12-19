import { expect, test } from "@playwright/test"
import path from "node:path"

test.skip(process.env.DEMO_E2E_MOCK_ONLY === "1", "needs the Python API")

const fixture = path.resolve(__dirname, "../../fixtures/bctc-mini.pdf")

test("upload once, audit, inline edit turns red, unique repair turns it green", async ({ page }) => {
  await page.goto("/")
  await page.getByTestId("upload-input").setInputFiles(fixture)
  await expect(page.getByPlaceholder("6-10, 12")).toHaveValue("1-2", { timeout: 30000 })
  await expect(page.getByText("2 trang")).toBeVisible()

  await page.getByRole("button", { name: "Phân tích BCTC" }).click()
  await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  await expect(page.getByText("Mọi phương trình kế toán đều khớp.")).toBeVisible({ timeout: 60000 })
  await expect(page.getByText("28/28")).toBeVisible()
  await expect(page.locator('[data-highlight="ok_green"]').first()).toBeVisible()

  await page.getByRole("tab", { name: "Bảng số liệu" }).click()
  await page.getByRole("button", { name: "1.820.000.000", exact: true }).dblclick()
  const editor = page.locator("input.w-36")
  await editor.fill("1.320.000.000")
  await editor.press("Enter")
  await expect(page.locator('[data-highlight="error_red"]').first()).toBeVisible()

  await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  const apply = page.getByRole("button", { name: "Áp dụng đề xuất: 1.320.000.000 → 1.820.000.000" }).first()
  await expect(apply).toBeVisible()
  await apply.click()
  await expect(page.getByText("Mọi phương trình kế toán đều khớp.")).toBeVisible()
  await expect(page.locator('[data-highlight="error_red"]')).toHaveCount(0)
})

test("one page: OCR engine and correction model are chosen in the sidebar", async ({ page }) => {
  await page.goto("/")
  await page.getByTestId("upload-input").setInputFiles(fixture)
  const engine = page.getByLabel("Bộ OCR")
  await expect(engine.locator("option")).toHaveText(["Tự động", "PP-OCRv5 + VietOCR", "RapidOCR + VietOCR", "Tesseract"])
  await page.getByLabel("Ngôn ngữ").selectOption("en")
  await expect(engine.locator("option")).toHaveText(["Tự động", "PP-OCRv5", "RapidOCR", "Tesseract"])
  await page.getByLabel("Ngôn ngữ").selectOption("vi")
  await page.getByLabel("Mô hình sửa chữ").selectOption("none")
  await expect(page.getByText("Lab Mode")).toHaveCount(0)
  const range = page.getByPlaceholder("6-10, 12")
  await range.fill("1")
  await page.getByRole("button", { name: "Tất cả" }).click()
  await expect(range).toHaveValue("1-2")

  await page.getByTestId("document-canvas").hover()
  await expect(page.getByAltText("Trang 1")).toBeVisible()
  for (let i = 0; i < 12 && !(await page.getByAltText("Trang 2").isVisible()); i++) {
    await page.mouse.wheel(0, 400)
    await page.waitForTimeout(150)
  }
  await expect(page.getByAltText("Trang 2")).toBeVisible()
  await expect(page.getByTestId("page-indicator")).toHaveText("Trang 2/2")
  await expect(page.getByText("100%")).toBeVisible()

  await page.getByRole("button", { name: "Phân tích BCTC" }).click()
  await page.getByRole("tab", { name: "Bảng số liệu" }).click()
  await expect(page.getByText("Đọc từ lớp chữ PDF, không cần OCR").first()).toBeVisible({ timeout: 60000 })
  await expect(page.getByText("đã xong")).toHaveCount(0)
  await expect(page.getByTestId("scan-progress")).toHaveCount(0)
})
