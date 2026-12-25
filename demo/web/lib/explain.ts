import type { AuditResult, HighlightLevel, PageParseResult } from "./fin2"
import { textChanged } from "./text-diff"

export type NoteTone = "ok" | "warn" | "error" | "model" | "plain"
export interface Note { tone: NoteTone; text: string }

const LEVEL_TONE: Record<HighlightLevel, NoteTone> = { ok_green: "ok", warn_yellow: "warn", error_red: "error" }
const quote = (text: string) => `“${text || "trống"}”`

// Say in plain words why a table cell or line of text is marked, or that it is not
export function explain(id: string, parse: PageParseResult, audit: AuditResult | null): Note | null {
  const row = parse.tables.flatMap((t) => t.rows).find((r) => r.cells.some((c) => c.cell_id === id))
  const cell = row?.cells.find((c) => c.cell_id === id)
  const item = cell ?? parse.prose_lines.find((l) => l.id === id)
  if (!item) return null
  const confidence = item.ocr_conf === null ? "" : ` (tin cậy ${Math.round(item.ocr_conf)}%)`
  const level = audit?.highlights.find((h) => h.target_id === id)?.level
  const equations = audit?.equations.filter((e) => e.involved_cells.includes(id)) ?? []
  const failing = equations.filter((e) => e.status === "fail" || e.status === "ambiguous")
  const place = row?.code ? `Mã ${row.code}: ` : ""

  if (failing.length) {
    return { tone: "error", text: `${place}nằm trong phép tính bị lệch ${failing.map((e) => e.formula).join("; ")}. Chưa chắc ô này sai, xem tab Kiểm tra & Reasoning.` }
  }
  if (item.before_edit !== null) {
    const by = item.edited_by === "suggestion" ? "đã sửa theo đề xuất" : "đã sửa tay"
    return { tone: "warn", text: `${place}${by}, ${quote(item.before_edit)} → ${quote(item.corrected_text)}. Bỏ sửa ở mục Đã sửa.` }
  }
  if (textChanged(item.text, item.corrected_text)) {
    return { tone: "model", text: `${place}mô hình đã sửa chữ. OCR đọc ${quote(item.text)} → sửa thành ${quote(item.corrected_text)}` }
  }
  if (level === "warn_yellow") return { tone: "warn", text: `${place}OCR đọc không chắc${confidence}, nên so với bản gốc.` }
  if (equations.length) return { tone: "ok", text: `${place}khớp với phép tính ${equations.map((e) => e.formula).join("; ")}` }
  if (cell && cell.numeric_value !== null) {
    return { tone: level ? LEVEL_TONE[level] : "plain", text: `${place}số này không thuộc phép tính nào nên không kiểm tra được, chỉ là số OCR đọc ra.` }
  }
  return { tone: "plain", text: `${place}chữ đọc từ trang${confidence}, mô hình không sửa chỗ này.` }
}
