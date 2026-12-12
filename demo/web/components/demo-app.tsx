"use client"

import { useEffect, useId, useRef, useState } from "react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  api,
  ApiError,
  type CorrectResponse,
  type ExamplesResponse,
  type HealthResponse,
  type Lang,
  type ModelsResponse,
} from "@/lib/api"

import { countInvisible, stripInvisible } from "@/lib/diff"

import { ProofSheet } from "./proof-sheet"
import { ServerStatus } from "./server-status"
import { SummaryTable } from "./summary-table"

const LANG_LABEL: Record<Lang, string> = { vi: "Tiếng Việt", en: "Tiếng Anh" }

interface ServerInfo {
  health: HealthResponse
  models: ModelsResponse
  examples: ExamplesResponse
}

async function fetchServerInfo(): Promise<ServerInfo> {
  const [health, models, examples] = await Promise.all([api.health(), api.models(), api.examples()])
  return { health, models, examples }
}

export function DemoApp({ initialLang }: { initialLang: Lang }) {
  const [lang, setLang] = useState<Lang>(initialLang)
  const [text, setText] = useState("")
  const [target, setTarget] = useState("")
  const [selected, setSelected] = useState<Record<Lang, string[]>>({ vi: [], en: [] })

  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [examples, setExamples] = useState<ExamplesResponse | null>(null)

  const [running, setRunning] = useState(false)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const [now, setNow] = useState(0)
  const [infoVersion, setInfoVersion] = useState(0)
  const [result, setResult] = useState<CorrectResponse | null>(null)
  const [runError, setRunError] = useState<string | null>(null)
  const [ocrBusy, setOcrBusy] = useState(false)
  const [ocrMessage, setOcrMessage] = useState<string | null>(null)

  const textRef = useRef<HTMLTextAreaElement>(null)
  const resultRef = useRef<HTMLDivElement>(null)
  const ids = { text: useId(), target: useId(), file: useId(), models: useId(), lang: useId() }

  // Ngôn ngữ nằm trên URL (?lang=en) để mở lại đúng trạng thái.
  const changeLang = (next: Lang) => {
    setLang(next)
    const url = new URL(window.location.href)
    if (next === "vi") url.searchParams.delete("lang")
    else url.searchParams.set("lang", next)
    window.history.replaceState(null, "", url)
  }

  // Đọc trạng thái máy chủ, danh sách mô hình và ví dụ; đọc lại sau mỗi lần chạy.
  useEffect(() => {
    let cancelled = false
    fetchServerInfo().then(
      ({ health: h, models: m, examples: e }) => {
        if (cancelled) return
        setHealth(h)
        setHealthError(null)
        setModels(m)
        setExamples(e)
        setSelected((prev) => ({
          vi: prev.vi.length ? prev.vi : m.defaults.vi,
          en: prev.en.length ? prev.en : m.defaults.en,
        }))
      },
      (err: unknown) => {
        if (cancelled) return
        setHealth(null)
        setHealthError(err instanceof ApiError ? err.message : "Không đọc được trạng thái máy chủ mô hình.")
      },
    )
    return () => {
      cancelled = true
    }
  }, [infoVersion])

  // Đồng hồ chạy khi đang chờ mô hình.
  useEffect(() => {
    if (startedAt === null) return
    const t = setInterval(() => setNow(Date.now()), 500)
    return () => clearInterval(t)
  }, [startedAt])
  const elapsed = startedAt === null ? 0 : Math.max(0, Math.floor((now - startedAt) / 1000))

  const toggleModel = (id: string, on: boolean) =>
    setSelected((prev) => ({
      ...prev,
      [lang]: on ? [...prev[lang], id] : prev[lang].filter((m) => m !== id),
    }))

  const applyExample = (source: string, answer: string) => {
    setText(source)
    setTarget(answer)
    setRunError(null)
  }

  const run = async () => {
    if (!text.trim()) {
      setRunError("Chưa có văn bản OCR. Dán ít nhất một dòng hoặc chọn một ví dụ.")
      textRef.current?.focus()
      return
    }
    const chosen = (models?.models[lang] ?? []).map((m) => m.id).filter((id) => selected[lang].includes(id))
    if (!chosen.length) {
      setRunError("Chọn ít nhất một mô hình để so sánh.")
      return
    }
    const t0 = Date.now()
    setRunning(true)
    setStartedAt(t0)
    setNow(t0)
    setRunError(null)
    try {
      const res = await api.correct({ lang, text, target: target.trim() || undefined, models: chosen })
      setResult(res)
      requestAnimationFrame(() => resultRef.current?.focus({ preventScroll: false }))
    } catch (err) {
      setRunError(err instanceof ApiError ? err.message : "Không chạy được. Thử lại.")
    } finally {
      setRunning(false)
      setStartedAt(null)
      setInfoVersion((v) => v + 1)
    }
  }

  const onPickImage = async (file: File | undefined) => {
    if (!file) return
    setOcrBusy(true)
    setOcrMessage(null)
    try {
      const res = await api.ocr(file, lang)
      setText(res.text)
      setTarget("")
      setOcrMessage(res.lines ? `Đã đọc ${res.lines} dòng từ ảnh. Kiểm tra lại rồi chạy so sánh.` : "Không đọc được chữ nào trong ảnh.")
    } catch (err) {
      setOcrMessage(err instanceof ApiError ? err.message : "Không đọc được ảnh.")
    } finally {
      setOcrBusy(false)
    }
  }

  const langModels = models?.models[lang] ?? []
  const langExamples = examples?.[lang] ?? []
  const lineCount = text.split("\n").filter((l) => l.trim()).length
  const invisibleCount = countInvisible(text) + countInvisible(target)
  const maxLines = health?.limits.max_lines ?? 20

  return (
    <div className="mx-auto flex w-full max-w-[1400px] flex-col gap-8 px-4 py-8 sm:px-8 lg:py-12">
      <header className="flex flex-col gap-4 border-b border-rule pb-6 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-[62ch]">
          <h1 className="text-[1.75rem] leading-tight font-semibold tracking-tight text-ink sm:text-[2rem]">
            Soát lỗi OCR báo cáo tài chính
          </h1>
          <p className="mt-2 text-[0.9375rem] leading-relaxed text-ink-soft">
            Đưa vào những dòng chữ nhận dạng từ bản scan, xem mỗi mô hình sửa gì. Con số bị đổi sai được khoanh đỏ.
          </p>
        </div>
        <ServerStatus health={health} error={healthError} />
      </header>

      <div className="grid gap-10 lg:grid-cols-[minmax(320px,400px)_minmax(0,1fr)]">
        {/* Cột nhập liệu */}
        <form
          className="flex flex-col gap-6"
          onSubmit={(e) => {
            e.preventDefault()
            void run()
          }}
          aria-describedby={runError ? "loi-chay" : undefined}
        >
          <fieldset className="flex flex-col gap-2">
            <legend id={ids.lang} className="mb-2 text-sm font-medium text-ink">
              Ngôn ngữ
            </legend>
            <ToggleGroup
              aria-labelledby={ids.lang}
              value={[lang]}
              onValueChange={(v: string[]) => v[0] && changeLang(v[0] as Lang)}
              variant="outline"
              spacing={0}
            >
              {(["vi", "en"] as Lang[]).map((l) => (
                <ToggleGroupItem key={l} value={l} className="px-4 data-[pressed]:bg-ink data-[pressed]:text-sheet">
                  {LANG_LABEL[l]}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
          </fieldset>

          {langExamples.length > 0 && (
            <div className="flex flex-col gap-2">
              <p className="text-sm font-medium text-ink">Ví dụ từ tập dev</p>
              <ul className="flex flex-col gap-1">
                {langExamples.map((ex) => (
                  <li key={ex.title}>
                    <button
                      type="button"
                      onClick={() => applyExample(ex.source, ex.target)}
                      className="w-full rounded-sm px-2 py-1.5 text-left text-sm text-ink underline decoration-rule underline-offset-4 transition-colors hover:bg-secondary hover:decoration-ink focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                    >
                      {ex.title}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="flex flex-col gap-2">
            <Label htmlFor={ids.text} className="text-sm font-medium text-ink">
              Văn bản OCR
            </Label>
            <Textarea
              id={ids.text}
              ref={textRef}
              name="ocr-text"
              translate="no"
              rows={5}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={lang === "vi" ? "Doanh thu thuan nam 2025 dat 1.25O.000 trieu dong…" : "Net revenue reached VND 1,25O billion…"}
              autoComplete="off"
              spellCheck={false}
              className="ledger-line min-h-32 bg-sheet text-sm"
              aria-describedby={`${ids.text}-hint`}
            />
            <p id={`${ids.text}-hint`} className={`text-xs ${lineCount > maxLines ? "text-pencil" : "text-ink-soft"}`}>
              Mỗi dòng một câu, tối đa {maxLines} dòng. Đang có {lineCount} dòng.
            </p>
            {invisibleCount > 0 && (
              <div role="status" className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-pencil">
                <span>
                  Có {invisibleCount} ký tự vô hình (thường lẫn vào khi copy từ PDF hoặc Word). Chúng làm mô hình sửa sai.
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setText(stripInvisible(text))
                    setTarget(stripInvisible(target))
                  }}
                  className="rounded-sm font-medium underline underline-offset-4 hover:text-ink focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
                >
                  Xoá ký tự vô hình
                </button>
              </div>
            )}
          </div>

          <div className="flex flex-col gap-2">
            <Label htmlFor={ids.target} className="text-sm font-medium text-ink">
              Đáp án <span className="font-normal text-ink-soft">(không bắt buộc)</span>
            </Label>
            <Textarea
              id={ids.target}
              name="ocr-target"
              translate="no"
              rows={3}
              value={target}
              onChange={(e) => setTarget(e.target.value)}
              placeholder={lang === "vi" ? "Doanh thu thuần năm 2025 đạt 1.250.000 triệu đồng…" : "Net revenue reached VND 1,250 billion…"}
              autoComplete="off"
              spellCheck={false}
              className="ledger-line min-h-20 bg-sheet text-sm"
              aria-describedby={`${ids.target}-hint`}
            />
            <p id={`${ids.target}-hint`} className="text-xs text-ink-soft">
              Có đáp án cùng số dòng thì phần mô hình sửa được chấm đúng hoặc sai.
            </p>
          </div>

          <div className="flex flex-col gap-2">
            <p className="text-sm font-medium text-ink">Đọc chữ từ ảnh</p>
            {health && !health.tesseract ? (
              <p className="text-xs text-ink-soft">
                Máy chủ chưa cài Tesseract nên chưa đọc được ảnh. Dán văn bản OCR vào ô trên, hoặc cài Tesseract theo
                hướng dẫn trong demo/README.md.
              </p>
            ) : health && !health.tesseract_languages.includes(lang === "vi" ? "vie" : "eng") ? (
              <p className="text-xs text-ink-soft">
                Tesseract chưa có gói ngôn ngữ {lang === "vi" ? "tiếng Việt (vie)" : "tiếng Anh (eng)"}. Cài thêm gói
                này theo hướng dẫn trong demo/README.md.
              </p>
            ) : (
              <>
                <label
                  htmlFor={ids.file}
                  className="inline-flex w-fit cursor-pointer items-center rounded-sm border border-input bg-sheet px-3 py-1.5 text-sm text-ink transition-colors hover:bg-secondary focus-within:ring-2 focus-within:ring-ring"
                >
                  {ocrBusy ? "Đang đọc ảnh…" : "Chọn ảnh đoạn báo cáo"}
                  <input
                    id={ids.file}
                    type="file"
                    accept="image/png,image/jpeg,image/webp,image/tiff"
                    className="sr-only"
                    disabled={ocrBusy}
                    onChange={(e) => {
                      void onPickImage(e.target.files?.[0])
                      e.target.value = ""
                    }}
                  />
                </label>
                {ocrMessage && (
                  <p aria-live="polite" className="text-xs text-ink-soft">
                    {ocrMessage}
                  </p>
                )}
              </>
            )}
          </div>

          <fieldset className="flex flex-col gap-1">
            <legend id={ids.models} className="mb-2 text-sm font-medium text-ink">
              Mô hình so sánh
            </legend>
            {langModels.length === 0 && (
              <p className="text-xs text-ink-soft">Danh sách mô hình hiện ra khi máy chủ mô hình chạy.</p>
            )}
            {langModels.map((m) => {
              const id = `${ids.models}-${m.id}`
              return (
                <label
                  key={m.id}
                  htmlFor={id}
                  className="flex cursor-pointer items-start gap-3 rounded-sm px-2 py-2 transition-colors hover:bg-secondary"
                >
                  <Checkbox
                    id={id}
                    className="mt-0.5"
                    checked={selected[lang].includes(m.id)}
                    onCheckedChange={(v: boolean) => toggleModel(m.id, v)}
                  />
                  <span className="flex min-w-0 flex-col">
                    <span className="text-sm font-medium text-ink" translate="no">
                      {m.name}
                    </span>
                    <span className="text-xs leading-snug text-ink-soft">
                      {m.note}
                      {!m.downloaded && " Lần đầu chạy sẽ tải checkpoint về máy."}
                    </span>
                  </span>
                </label>
              )
            })}
          </fieldset>

          <div className="flex flex-col gap-3">
            <Button type="submit" size="lg" disabled={running} className="h-10 w-full text-[0.9375rem]">
              {running ? `Đang chạy… ${elapsed}s` : "Chạy so sánh"}
            </Button>
            <p aria-live="polite" className="text-xs text-ink-soft">
              {running && "Lần đầu chạy mỗi mô hình cần vài giây để nạp vào bộ nhớ."}
            </p>
            {runError && (
              <Alert variant="destructive" id="loi-chay" role="alert">
                <AlertTitle>Chưa chạy được</AlertTitle>
                <AlertDescription>{runError}</AlertDescription>
              </Alert>
            )}
          </div>
        </form>

        {/* Bản soát */}
        <div
          id="ket-qua"
          ref={resultRef}
          tabIndex={-1}
          aria-busy={running}
          className="min-w-0 rounded-md border border-rule bg-sheet px-5 py-6 focus:outline-none sm:px-8"
        >
          <h2 className="mb-6 text-lg font-semibold text-ink">Bản soát</h2>
          {!result ? (
            <p className="max-w-[60ch] text-[0.9375rem] leading-relaxed text-ink-soft">
              Chọn một ví dụ ở cột trái hoặc dán dòng OCR, chọn mô hình rồi bấm Chạy so sánh. Bản sửa của từng mô
              hình sẽ hiện ở đây, xếp dưới dòng OCR để so từng ký tự.
            </p>
          ) : (
            <div className="flex flex-col gap-10">
              {result.warnings.length > 0 && (
                <ul className="flex flex-col gap-1 text-sm text-pencil">
                  {result.warnings.map((w) => (
                    <li key={w}>{w}</li>
                  ))}
                </ul>
              )}
              <ProofSheet data={result} />
              <section aria-labelledby="tom-tat">
                <h3 id="tom-tat" className="mb-3 text-sm font-semibold text-ink">
                  Tóm tắt theo mô hình
                </h3>
                <SummaryTable data={result} />
              </section>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
