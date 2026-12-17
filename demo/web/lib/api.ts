export type Lang = "vi" | "en"

export interface ModelInfo {
  id: string
  name: string
  family: "baseline" | "seq2seq" | "llm"
  note: string
  downloaded: boolean
  loaded: boolean
  modes?: ("ocr" | "grammar")[]
}

export interface ModelsResponse {
  defaults: Record<Lang, string[]>
  models: Record<Lang, ModelInfo[]>
}

export interface Example {
  title: string
  source: string
  target: string
}

export type ExamplesResponse = Record<Lang, Example[]>

export interface BoundingBox {
  x: number
  y: number
  width: number
  height: number
}

export interface DocumentPage {
  name: string
  kind: "pdf" | "image"
  page: number
  page_count: number
  width: number
  height: number
  sha256: string
  image_url: string
}

export interface OcrLine {
  id: string
  text: string
  bbox: BoundingBox
  words?: OcrWord[]
  bypass?: boolean
  bypass_reasons?: string[]
  needs_review?: boolean
}

export interface OcrWord {
  text: string
  conf: number | null
  span?: { start: number; end: number }
}

export interface LineReview {
  bypass: boolean
  bypass_reasons: string[]
  needs_review: boolean
}

export type EditType = "Dấu" | "Ký tự" | "Số" | "Tách-gộp" | "Thiếu-thừa" | "Thuật ngữ" | "Ngữ pháp"
export type Decision = "accept" | "reject"
export interface ReviewEdit {
  id: string
  edit_id: string
  type: EditType
  span: { start: number; end: number }
  source: string
  replacement: string
  ocr_confidences: (number | null)[]
  ocr_confidence: { min: number | null; mean: number | null }
  model_confidence: number | null
  decision: "auto_apply" | "auto_reject" | "pending"
  reason: string
  touches_number: boolean
  touches_unit: boolean
  touches_abbreviation: boolean
}

export interface ReviewBatch {
  index: number
  line_start: number
  source: string
  prediction: string
  review_edits: ReviewEdit[]
}

export interface OcrResponse {
  text: string
  lines: number
  line_boxes: OcrLine[]
  page: number
  page_count: number
  width: number
  height: number
  lang: Lang
  sha256: string
  region: BoundingBox | null
  tesseract_version?: string | null
  engine?: "tesseract" | "rapidocr" | "rapidocr+vietocr"
  engine_version?: string | null
  engine_fallback?: string | null
}

export interface LineStats {
  changed: boolean
  numbers_changed: boolean
  numbers_fixed: boolean | null
  numbers_wrong: boolean | null
  number_set_match: boolean | null
  number_sequence_match: boolean | null
  numbers_restored: boolean | null
  numbers_remaining_wrong: boolean | null
  broken_valid_numbers: boolean | null
  new_number_values: boolean | null
  exact: boolean | null
  worse_than_ocr: boolean | null
  corrupted_clean: boolean | null
  cer_ocr: number | null
  cer_pred: number | null
}

export interface ModelResult {
  model: string
  name: string
  predictions: string[] | null
  stats: LineStats[] | null
  error: string | null
  seconds: number
  load_seconds?: number
  policy?: string
  accepted?: boolean[]
  abstention_reasons?: string[][]
  source?: string
  prediction?: string
  review_edits?: ReviewEdit[] | null
  review_text?: string | null
  review_mode?: "ocr" | "grammar"
  review_batches?: ReviewBatch[]
  batch_errors?: string[]
}

export interface CorrectResponse {
  mode?: "live" | "replay"
  sample_ids?: string[]
  lang: Lang
  lines: string[]
  targets: string[] | null
  results: ModelResult[]
  warnings: string[]
  source_line_ids?: string[]
  document?: Omit<DocumentPage, "image_url"> & { region: BoundingBox | null }
  ocr_lines?: OcrLine[]
  line_reviews?: LineReview[]
  complete?: boolean
}

export interface ReplayCase {
  id: string
  title: string
  split: "test" | "fixture"
  response: CorrectResponse
}

export type OcrEngine = "tesseract" | "rapidocr" | "rapidocr+vietocr"

export const OCR_ENGINE_LABELS: Record<OcrEngine, string> = {
  "rapidocr+vietocr": "RapidOCR + VietOCR",
  rapidocr: "RapidOCR",
  tesseract: "Tesseract",
}

export interface HealthResponse {
  status: string
  device: string
  gpu: string | null
  tesseract: string | null
  tesseract_languages: string[]
  ocr_engines?: { default: Record<Lang, OcrEngine>; options: Record<Lang, OcrEngine[]> }
  busy: boolean
  loaded: string[]
  limits: { max_lines: number; batch_lines?: number; max_chars_per_line: number; max_document_bytes?: number; max_image_bytes?: number }
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public detail?: { pending_number_edits?: ReviewEdit[] },
  ) {
    super(message)
  }
}

export async function downloadFile(path: string, fallbackName: string): Promise<void> {
  let response: Response
  try {
    response = await fetch(path, { cache: "no-store" })
  } catch {
    throw new ApiError("Không kết nối được máy chủ để tải tệp.", 0)
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(detailOf(body, `Không tải được tệp (${response.status}).`), response.status)
  }
  const blob = await response.blob()
  const filename = response.headers.get("content-disposition")?.match(/filename="([^"]+)"/)?.[1] ?? fallbackName
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement("a")
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function detailOf(body: unknown, fallback: string): string {
  const detail = (body as { detail?: unknown })?.detail
  if (typeof detail === "string") return detail
  // Lỗi validation của FastAPI: [{loc, msg}, …]
  if (Array.isArray(detail) && detail.length) {
    return detail.map((d: { msg?: string }) => d.msg).filter(Boolean).join("; ")
  }
  return fallback
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, { cache: "no-store", ...init })
  } catch {
    throw new ApiError("Không kết nối được giao diện với máy chủ. Kiểm tra lệnh npm run dev còn chạy.", 0)
  }
  const body = await res.json().catch(() => null)
  if (!res.ok) throw new ApiError(detailOf(body, `Lỗi ${res.status}.`), res.status, body?.detail)
  return body as T
}

export const api = {
  replays: () => request<{ cases: ReplayCase[] }>("/replay.json"),
  health: () => request<HealthResponse>("/api/health"),
  models: () => request<ModelsResponse>("/api/models"),
  examples: () => request<ExamplesResponse>("/api/examples"),
  export: (payload: { source: string; prediction: string; decisions: Record<string, Decision> }) =>
    request<{ text: string; decisions: Record<string, Decision> }>("/api/export", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    }),
  correct: (payload: { lang: Lang; text: string; target?: string; models: string[]; conservative?: boolean; line_boxes?: { text: string; words: OcrWord[] }[] }) =>
    request<CorrectResponse>("/api/correct", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    }),
  document: (file: File, page = 1) => {
    const form = new FormData()
    form.set("file", file)
    form.set("page", String(page))
    return request<DocumentPage>("/api/document", { method: "POST", body: form })
  },
  ocr: (file: File, lang: Lang, page = 1, region?: BoundingBox | null, engine?: OcrEngine) => {
    const form = new FormData()
    form.set("file", file)
    form.set("lang", lang)
    if (engine) form.set("engine", engine)
    form.set("page", String(page))
    if (region) form.set("region", JSON.stringify(region))
    return request<OcrResponse>("/api/ocr", { method: "POST", body: form })
  },
}
