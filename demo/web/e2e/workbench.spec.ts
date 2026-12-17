import { expect, test } from "@playwright/test"
import path from "node:path"

test.skip(process.env.DEMO_E2E_MOCK_ONLY === "1", "needs the Python API")

const fixture = path.resolve(__dirname, "../../fixtures/bctc-mini.pdf")

test("upload once, audit, inline edit turns red, unique repair turns it green", async ({ page }) => {
  await page.goto("/")
  await page.getByTestId("upload-input").setInputFiles(fixture)
  await expect(page.getByPlaceholder("vd: 6-10, 12")).toHaveValue("1-2")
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
