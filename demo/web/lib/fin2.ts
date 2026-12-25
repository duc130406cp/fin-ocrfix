import { ApiError } from "@/lib/api"

export interface BBox { x: number; y: number; width: number; height: number }
export type PageKind = "digital" | "scan" | "broken_font" | "image"
export type Section = "B01" | "B02" | "B03" | "B09" | "other"
export type Mode = "local" | "hybrid"

export interface PageInfo {
  page: number
  kind: PageKind
  detected_section: Section
  thumbnail_url: string
  image_url: string
  width: number
  height: number
  rotation: number
}

export interface DocumentSession {
  document_id: string
  name: string
  kind: "pdf" | "image"
  page_count: number
  size_bytes: number
  sha256: string
  pages: PageInfo[]
}

export type EditSource = "manual" | "suggestion"

export interface Cell {
  cell_id: string
  col_index: number
  text: string
  corrected_text: string
  numeric_value: number | null
  bbox: BBox | null
  ocr_conf: number | null
  source_engine: string
  before_edit: string | null
  edited_by: EditSource | null
}

export interface Row { row_index: number; code: string | null; label: string; cells: Cell[] }

export interface Table {
  table_id: string
  section: Section
  unit: string | null
  unit_scale: number
  thousands: "." | ","
  bbox: BBox | null
  columns: string[]
  column_roles: (string | null)[]
  rows: Row[]
  builder: string
}

export interface ProseLine {
  id: string
  text: string
  corrected_text: string
  bbox: BBox | null
  ocr_conf: number | null
  before_edit: string | null
  edited_by: EditSource | null
}

export interface PageParseResult {
  document_id: string
  page: number
  kind: PageKind
  section: Section
  width: number
  height: number
  engine: string
  rotation: number
  tables: Table[]
  prose_lines: ProseLine[]
  seconds: number
}

export interface Suggestion {
  cell_id: string
  current_text: string
  proposed_value: number
  proposed_text: string
  rule: string
  unique: boolean
}

export type EquationStatus = "pass" | "fail" | "ambiguous" | "skipped"

export interface Equation {
  id: string
  page: number | null
  table_id: string | null
  column: string | null
  formula: string
  lhs: number | null
  rhs: number | null
  delta: number | null
  status: EquationStatus
  involved_cells: string[]
  suggestion: Suggestion | null
  candidates: number
  reasoning_trace: string
}

export type HighlightLevel = "ok_green" | "warn_yellow" | "error_red"

export interface Highlight { target_id: string; page: number; level: HighlightLevel; bbox: BBox | null; equation_ids: string[] }

export interface AuditResult {
  document_id: string
  mode: Mode
  audit_score: { passed: number; total: number; pass_rate: number | null; ambiguous_count: number; fail_count: number }
  equations: Equation[]
  highlights: Highlight[]
  findings: { type: string; message: string; page?: number | null; target_id?: string }[]
  explanation: string | null
  llm_usage: Record<string, number | string> | null
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, { cache: "no-store", ...init })
  } catch {
    throw new ApiError("Không kết nối được máy chủ. Kiểm tra demo đang chạy.", 0)
  }
  const body = await response.json().catch(() => null)
  if (!response.ok) {
    const detail = body?.detail
    throw new ApiError(typeof detail === "string" ? detail : `Lỗi máy chủ (${response.status}).`, response.status)
  }
  return body as T
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
})

export interface OcrReady { paddle: boolean; vietocr: boolean }

export const fin2 = {
  ocrReady: () => request<{ ocr_ready?: OcrReady }>("/api/health").then((h) => h.ocr_ready ?? null),
  upload(file: File) {
    const form = new FormData()
    form.append("file", file)
    return request<DocumentSession>("/api/document/upload", { method: "POST", body: form })
  },
  session: (id: string) => request<DocumentSession>(`/api/document/${id}`),
  parse: (id: string, page: number, options: ParseOptions, force = false) =>
    request<PageParseResult>(`/api/document/${id}/page/${page}/parse`, json({ ...options, force })),
  rotate: (id: string, page: number, rotation: number) =>
    request<DocumentSession>(`/api/document/${id}/page/${page}/rotate`, json({ rotation })),
  audit: (id: string, mode: Mode, pages?: number[]) =>
    request<AuditResult>(`/api/document/${id}/audit`, json({ mode, pages: pages ?? null })),
  editCells: (id: string, edits: { cell_id: string; text: string; source?: EditSource }[], mode: Mode) =>
    request<AuditResult>(`/api/document/${id}/cells`, json({ edits, mode })),
}

export type Lang = "vi" | "en"
export type OcrEngine = "auto" | "pp-ocrv5+vietocr" | "pp-ocrv5" | "rapidocr+vietocr" | "rapidocr" | "tesseract"
export type CorrectionModel = "byt5-base-ocr" | "qwen-0.8b" | "rule" | "none"
export interface ParseOptions { lang: Lang; engine: OcrEngine; model: CorrectionModel }

// What the correction model made of a cell or line, whatever was typed over it since
export const modelText = (item: Cell | ProseLine) => item.before_edit ?? item.corrected_text

export const OCR_ENGINES: { id: OcrEngine; label: string; langs: Lang[] }[] = [
  { id: "auto", label: "Tự động", langs: ["vi", "en"] },
  { id: "pp-ocrv5+vietocr", label: "PP-OCRv5 + VietOCR", langs: ["vi"] },
  { id: "pp-ocrv5", label: "PP-OCRv5", langs: ["en"] },
  { id: "rapidocr+vietocr", label: "RapidOCR + VietOCR", langs: ["vi"] },
  { id: "rapidocr", label: "RapidOCR", langs: ["en"] },
  { id: "tesseract", label: "Tesseract", langs: ["vi", "en"] },
]

export const CORRECTION_MODELS: { id: CorrectionModel; label: string }[] = [
  { id: "byt5-base-ocr", label: "ByT5-base (fine-tune)" },
  { id: "qwen-0.8b", label: "Qwen3.5-0.8B (fine-tune)" },
  { id: "rule", label: "Luật" },
  { id: "none", label: "Không sửa" },
]

export const STATEMENT_SECTIONS: Section[] = ["B01", "B02", "B03", "B09"]

export function parsePageRange(text: string, max: number): number[] {
  const pages = new Set<number>()
  for (const part of text.split(",")) {
    const match = part.trim().match(/^(\d+)(?:\s*-\s*(\d+))?$/)
    if (!match) continue
    const start = Number(match[1])
    const end = Number(match[2] ?? match[1])
    for (let p = Math.max(1, Math.min(start, end)); p <= Math.min(max, Math.max(start, end)); p++) pages.add(p)
  }
  return [...pages].sort((a, b) => a - b)
}

export function formatAmount(value: number | null, thousands: "." | "," = "."): string {
  if (value === null) return ""
  const body = Math.abs(value).toString().replace(/\B(?=(\d{3})+(?!\d))/g, thousands)
  return value < 0 ? `(${body})` : body
}

// Dãy trang B01-B03 dài nhất, cho phép cách nhau tối đa hai trang
export function statementRange(session: DocumentSession): string {
  const pages = session.pages.filter((p) => ["B01", "B02", "B03"].includes(p.detected_section)).map((p) => p.page)
  const runs: number[][] = []
  for (const p of pages) {
    const last = runs.at(-1)
    if (last && p - last[last.length - 1] <= 2) last.push(p)
    else runs.push([p])
  }
  const best = runs.reduce<number[]>((a, b) => (b.length > a.length ? b : a), [])
  if (best.length) return `${best[0]}-${best[best.length - 1]}`
  return session.page_count <= 10 ? `1-${session.page_count}` : ""
}
