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
  await expect(page.getByRole("region", { name: "Đã sửa" })).toHaveCount(0)
})

test("edited cells are listed and each one can be undone", async ({ page }) => {
  await page.goto("/", { waitUntil: "networkidle" })
  await page.getByTestId("upload-input").setInputFiles(fixture)
  await expect(page.getByPlaceholder("6-10, 12")).toHaveValue("1-2", { timeout: 30000 })
  await page.getByRole("button", { name: "Phân tích BCTC" }).click()
  await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  await expect(page.getByText("28/28")).toBeVisible({ timeout: 60000 })

  const change = async (shown: number, before: string, after: string) => {
    await page.getByLabel("Đến trang").fill(String(shown))
    await page.getByLabel("Đến trang").press("Enter")
    await page.getByRole("tab", { name: "Bảng số liệu" }).click()
    await page.getByRole("button", { name: before, exact: true }).first().dblclick()
    await page.locator("input.w-36").fill(after)
    await page.locator("input.w-36").press("Enter")
    await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  }
  await change(1, "1.820.000.000", "1.320.000.000")
  const list = page.getByRole("region", { name: "Đã sửa" })
  await expect(list.getByRole("listitem")).toHaveCount(1)
  await change(2, "100.000.000", "600.000.000")
  await expect(list.getByRole("listitem")).toHaveCount(2)
  await expect(list).toContainText("1.820.000.000 → 1.320.000.000")
  await expect(list).toContainText("Sửa tay")

  // A row opens the page of its cell; undoing one edit leaves the other
  await list.getByText("1.820.000.000 → 1.320.000.000").click()
  await expect(page.getByAltText("Trang 1", { exact: true })).toBeVisible()
  await expect(page.getByTestId("located-line")).toBeVisible()
  await list.getByRole("listitem").filter({ hasText: "600.000.000" }).getByRole("button", { name: "Hoàn tác" }).click()
  await expect(list.getByRole("listitem")).toHaveCount(1)

  // An applied suggestion that puts the first value back is no longer an edit
  await page.getByRole("button", { name: "Áp dụng đề xuất: 1.320.000.000 → 1.820.000.000" }).first().click()
  await expect(page.getByText("28/28")).toBeVisible()
  await expect(list).toHaveCount(0)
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
  const goTo = page.getByLabel("Đến trang")
  await expect(goTo).toHaveValue("2")
  await expect(page.getByTestId("page-indicator")).toContainText("/2")
  await expect(page.getByText("100%")).toBeVisible()

  // Typing a page number goes there; a number past the end goes to the last page, other text changes nothing
  for (const [typed, shown] of [["1", "1"], ["99", "2"], ["abc", "2"], ["0", "1"]]) {
    await goTo.fill(typed)
    await goTo.press("Enter")
    await expect(goTo).toHaveValue(shown)
    await expect(page.getByAltText(`Trang ${shown}`, { exact: true })).toBeVisible()
  }

  await page.getByRole("button", { name: "Phân tích BCTC" }).click()
  await page.getByRole("tab", { name: "Bảng số liệu" }).click()
  await expect(page.getByText("Đọc từ lớp chữ PDF, không cần OCR").first()).toBeVisible({ timeout: 60000 })
  await expect(page.getByText("đã xong")).toHaveCount(2)
  await expect(page.getByTestId("scan-progress")).toHaveCount(0)
})

test("a page is turned with its boxes, and turning it back restores the analysis", async ({ page }) => {
  await page.goto("/", { waitUntil: "networkidle" })
  await page.getByTestId("upload-input").setInputFiles(fixture)
  await expect(page.getByPlaceholder("6-10, 12")).toHaveValue("1-2", { timeout: 30000 })
  await page.getByRole("button", { name: "Phân tích BCTC" }).click()
  await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  await expect(page.getByText("28/28")).toBeVisible({ timeout: 60000 })

  const image = page.getByAltText("Trang 1", { exact: true })
  const turn = page.getByRole("button", { name: "Xoay trang" })
  const portrait = (await image.boundingBox())!
  expect(portrait.height).toBeGreaterThan(portrait.width)
  await turn.click()
  await expect(image).toHaveAttribute("src", /rotation=90$/)
  const landscape = (await image.boundingBox())!
  expect(landscape.width).toBeGreaterThan(landscape.height)
  await expect(page.locator("[data-highlight]")).toHaveCount(0)

  for (const rotation of [180, 270]) {
    await turn.click()
    await expect(image).toHaveAttribute("src", new RegExp(`rotation=${rotation}$`))
  }
  await turn.click()
  await expect(image).toHaveAttribute("src", /image$/)
  await page.getByRole("button", { name: "Phân tích BCTC" }).click()
  await expect(page.getByText("28/28")).toBeVisible({ timeout: 60000 })
  await expect(page.locator('[data-highlight="ok_green"]').first()).toBeVisible()
})

test("clicking the page opens the same place in the side panel", async ({ page }) => {
  await page.goto("/", { waitUntil: "networkidle" })
  await page.getByTestId("upload-input").setInputFiles(fixture)
  await expect(page.getByPlaceholder("6-10, 12")).toHaveValue("1-2", { timeout: 30000 })
  const [response] = await Promise.all([
    page.waitForResponse((r) => r.url().endsWith("/page/1/parse"), { timeout: 60000 }),
    page.getByRole("button", { name: "Phân tích BCTC" }).click(),
  ])
  const parse = await response.json()
  await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  await expect(page.getByText("28/28")).toBeVisible({ timeout: 60000 })

  const image = page.getByAltText("Trang 1", { exact: true })
  const click = async (b: { x: number; y: number; width: number; height: number }) => {
    const box = (await image.boundingBox())!
    await page.mouse.click(box.x + ((b.x + b.width / 2) / parse.width) * box.width, box.y + ((b.y + b.height / 2) / parse.height) * box.height)
  }
  const table = parse.tables[0]
  const row = table.rows.find((r: { code: string }) => r.code === "110")
  const cell = (column: number) => row.cells.find((c: { col_index: number }) => c.col_index === column)
  const shown = page.locator(`[data-row="${table.table_id}-r${row.row_index}"]`)

  // A checked number and a plain row label both open their table row
  for (const column of [3, 0]) {
    await page.getByRole("tab", { name: "Rà soát chữ" }).click()
    await click(cell(column).bbox)
    await expect(page.getByRole("tab", { name: "Bảng số liệu" })).toHaveAttribute("aria-selected", "true")
    await expect(shown).toBeInViewport()
    await expect(shown).toHaveClass(/bg-blue-pencil/)
    await expect(page.getByRole("status")).toContainText(column === 3 ? "Mã 110: khớp với phép tính" : "Mã 110: chữ đọc từ trang")
  }

  // A line outside the table opens the text tab, even when only corrected lines are listed
  await page.getByRole("tab", { name: "Rà soát chữ" }).click()
  await page.getByLabel("Chỉ dòng đã sửa").check()
  const line = parse.prose_lines[0]
  await click(line.bbox)
  await expect(page.locator(`[data-line="${line.id}"]`)).toBeInViewport()
  await expect(page.locator(`[data-line="${line.id}"]`)).toHaveClass(/border-blue-pencil/)
})

test("row names, lines of text and missing numbers can be typed in and undone", async ({ page }) => {
  let missing = ""
  // The table arrives without one number, as when OCR does not see it; the server still accepts that cell
  await page.route("**/page/1/parse", async (route) => {
    const response = await route.fetch()
    const body = await response.json()
    const row = body.tables[0].rows.find((r: { code: string }) => r.code === "111")
    if (!missing) {
      missing = row.cells.find((c: { col_index: number }) => c.col_index === 3).text
      row.cells = row.cells.filter((c: { col_index: number }) => c.col_index !== 3)
    }
    await route.fulfill({ response, json: body })
  })
  await page.goto("/", { waitUntil: "networkidle" })
  await page.getByTestId("upload-input").setInputFiles(fixture)
  await expect(page.getByPlaceholder("6-10, 12")).toHaveValue("1-2", { timeout: 30000 })
  await page.getByRole("button", { name: "Phân tích BCTC" }).click()
  await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  await expect(page.getByText("28/28")).toBeVisible({ timeout: 60000 })
  await page.getByRole("tab", { name: "Bảng số liệu" }).click()

  const row = page.locator("tr[data-row]").filter({ has: page.getByRole("cell", { name: "111", exact: true }) })
  await row.getByRole("button", { name: /Ô trống mã 111/ }).dblclick()
  await page.locator("input.w-36").fill("1.234")
  await page.locator("input.w-36").press("Enter")
  await expect(row).toContainText("1.234")

  const name = row.getByRole("cell").first()
  const before = (await name.innerText()).trim()
  await name.dblclick()
  await page.getByRole("textbox", { name: "Sửa chữ" }).fill("Tên gõ tay")
  await page.getByRole("textbox", { name: "Sửa chữ" }).press("Enter")
  await expect(name).toHaveText("Tên gõ tay")
  await name.dblclick()
  await page.getByRole("textbox", { name: "Sửa chữ" }).fill("bỏ đi")
  await page.getByRole("textbox", { name: "Sửa chữ" }).press("Escape")
  await expect(name).toHaveText("Tên gõ tay")

  await page.getByRole("tab", { name: "Rà soát chữ" }).click()
  const line = page.locator("[data-line]").first()
  await line.dblclick()
  await page.getByRole("textbox", { name: "Sửa chữ" }).fill("Dòng gõ tay")
  await page.getByRole("textbox", { name: "Sửa chữ" }).press("Enter")
  await expect(line.getByTestId("line-edited")).toHaveText("Dòng gõ tay")
  await line.getByRole("button", { name: "Hoàn tác" }).click()
  await expect(line.getByTestId("line-edited")).toHaveCount(0)

  await page.getByRole("tab", { name: "Kiểm tra & Reasoning" }).click()
  const list = page.getByRole("region", { name: "Đã sửa" })
  await expect(list.getByRole("listitem")).toHaveCount(2)
  await list.getByRole("listitem").filter({ hasText: "Tên gõ tay" }).getByRole("button", { name: "Hoàn tác" }).click()
  await list.getByRole("listitem").filter({ hasText: `${missing} → 1.234` }).getByRole("button", { name: "Hoàn tác" }).click()
  await expect(list).toHaveCount(0)
  await expect(page.getByText("28/28")).toBeVisible()
  await page.getByRole("tab", { name: "Bảng số liệu" }).click()
  await expect(name).toHaveText(before)
})
