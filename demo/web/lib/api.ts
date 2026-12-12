export type Lang = "vi" | "en"

export interface ModelInfo {
  id: string
  name: string
  family: "baseline" | "seq2seq" | "llm"
  note: string
  downloaded: boolean
  loaded: boolean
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

export interface LineStats {
  changed: boolean
  numbers_changed: boolean
  numbers_fixed: boolean | null
  numbers_wrong: boolean | null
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
}

export interface CorrectResponse {
  lang: Lang
  lines: string[]
  targets: string[] | null
  results: ModelResult[]
  warnings: string[]
}

export interface HealthResponse {
  status: string
  device: string
  gpu: string | null
  tesseract: string | null
  tesseract_languages: string[]
  busy: boolean
  loaded: string[]
  limits: { max_lines: number; max_chars_per_line: number }
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message)
  }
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
  if (!res.ok) throw new ApiError(detailOf(body, `Lỗi ${res.status}.`), res.status)
  return body as T
}

export const api = {
  health: () => request<HealthResponse>("/api/health"),
  models: () => request<ModelsResponse>("/api/models"),
  examples: () => request<ExamplesResponse>("/api/examples"),
  correct: (payload: { lang: Lang; text: string; target?: string; models: string[] }) =>
    request<CorrectResponse>("/api/correct", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    }),
  ocr: (file: File, lang: Lang) => {
    const form = new FormData()
    form.set("file", file)
    form.set("lang", lang)
    return request<{ text: string; lines: number }>("/api/ocr", { method: "POST", body: form })
  },
}
