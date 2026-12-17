"use client"

import { useEffect, useId, useRef, useState } from "react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import {
  api, ApiError, OCR_ENGINE_LABELS, type BoundingBox, type CorrectResponse, type DocumentPage, type ExamplesResponse,
  type HealthResponse, type Lang, type ModelsResponse, type OcrEngine, type OcrResponse, type ReplayCase,
} from "@/lib/api"
import { countInvisible, stripInvisible } from "@/lib/diff"
import { combineBatches, createBatches, type CorrectionBatch } from "@/lib/batches"

import { CorrectionPanel } from "./correction-panel"
import { DocumentViewer } from "./document-viewer"
import { OcrSource } from "./ocr-source"
import { ServerStatus } from "./server-status"

const errorMessage = (error: unknown) => error instanceof ApiError ? error.message : "Chưa thực hiện được. Thử lại."

export function DemoApp({ initialLang }: { initialLang: Lang }) {
  const [lang, setLang] = useState<Lang>(initialLang)
  const [manualText, setManualText] = useState("")
  const [target, setTarget] = useState("")
  const [file, setFile] = useState<File | null>(null)
  const [document, setDocument] = useState<DocumentPage | null>(null)
  const [region, setRegion] = useState<BoundingBox | null>(null)
  const [ocr, setOcr] = useState<OcrResponse | null>(null)
  const [selectedLines, setSelectedLines] = useState<string[]>([])
  const [activeLineId, setActiveLineId] = useState<string | null>(null)
  const [selectedModels, setSelectedModels] = useState<Record<Lang, string[]>>({ vi: [], en: [] })
  const [conservative, setConservative] = useState(false)
  const [ocrEngines, setOcrEngines] = useState<Partial<Record<Lang, OcrEngine>>>({})
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [examples, setExamples] = useState<ExamplesResponse | null>(null)
  const [replays, setReplays] = useState<ReplayCase[]>([])
  const [infoVersion, setInfoVersion] = useState(0)
  const [task, setTask] = useState<"document" | "ocr" | "correct" | null>(null)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const [now, setNow] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [result, setResult] = useState<CorrectResponse | null>(null)
  const [batches, setBatches] = useState<CorrectionBatch[]>([])
  const [runVersion, setRunVersion] = useState(0)
  const textRef = useRef<HTMLTextAreaElement>(null)
  const resultRef = useRef<HTMLDivElement>(null)
  const textId = useId()
  const targetId = useId()
  const modelsId = useId()
  const langId = useId()
  const engineId = useId()
  const busy = task !== null
  const maxLines = health?.limits.max_lines ?? 2000
  const chosenLines = ocr?.line_boxes.filter((line) => selectedLines.includes(line.id) && line.text.trim()) ?? []
  const text = ocr ? chosenLines.map((line) => line.text).join("\n") : manualText
  const invisibleCount = countInvisible(text) + countInvisible(target)

  useEffect(() => {
    let cancelled = false
    Promise.allSettled([api.health(), api.models(), api.examples()]).then(([h, m, e]) => {
      if (cancelled) return
      if (h.status === "fulfilled") { setHealth(h.value); setHealthError(null) }
      else { setHealth(null); setHealthError(errorMessage(h.reason)) }
      if (m.status === "fulfilled") {
        setModels(m.value)
        setSelectedModels((previous) => ({
          vi: previous.vi.length ? previous.vi : m.value.defaults.vi,
          en: previous.en.length ? previous.en : m.value.defaults.en,
        }))
      }
      if (e.status === "fulfilled") setExamples(e.value)
    })
    return () => { cancelled = true }
  }, [infoVersion])

  useEffect(() => {
    let cancelled = false
    api.replays().then((data) => { if (!cancelled) setReplays(data.cases) }).catch(() => {})
    return () => { cancelled = true }
  }, [])

  useEffect(() => {
    if (startedAt === null) return
    const timer = setInterval(() => setNow(Date.now()), 500)
    return () => clearInterval(timer)
  }, [startedAt])

  const clearOcr = () => {
    setOcr(null)
    setSelectedLines([])
    setActiveLineId(null)
    setManualText("")
    setTarget("")
    setResult(null)
    setBatches([])
    setError(null)
    setNotice(null)
  }

  const changeLang = (next: Lang) => {
    if (next === lang) return
    setLang(next)
    clearOcr()
    const url = new URL(window.location.href)
    if (next === "vi") url.searchParams.delete("lang")
    else url.searchParams.set("lang", next)
    window.history.replaceState(null, "", url)
  }

  const loadDocument = async (source: File, page = 1) => {
    if (busy) return
    const maxBytes = health?.limits.max_document_bytes ?? 100 * 1024 * 1024
    if (source.size > maxBytes) {
      setError(`Tài liệu lớn hơn ${Math.round(maxBytes / 2 ** 20)} MB. Chọn tệp nhỏ hơn.`)
      return
    }
    setTask("document")
    setError(null)
    try {
      const preview = await api.document(source, page)
      clearOcr()
      setFile(source)
      setDocument(preview)
      setRegion(null)
    } catch (reason) { setError(errorMessage(reason)) }
    finally { setTask(null) }
  }

  const readOcr = async () => {
    if (!file || !document || busy) return
    setTask("ocr")
    setError(null)
    try {
      const data = await api.ocr(file, lang, document.page, region, ocrEngine)
      setOcr(data)
      setSelectedLines(data.line_boxes.slice(0, maxLines).map((line) => line.id))
      setActiveLineId(data.line_boxes[0]?.id ?? null)
      setManualText("")
      setTarget("")
      setResult(null)
      setBatches([])
      setNotice(data.lines ? `Đã đọc ${data.lines} dòng từ ${region ? "vùng chọn" : "trang"}.${data.lines > maxLines ? ` Đã chọn ${maxLines} dòng đầu; các dòng còn lại vẫn hiện để bạn chọn.` : ""}` : "Không đọc được chữ. Thử vùng chọn khác hoặc ảnh rõ hơn.")
    } catch (reason) { setError(errorMessage(reason)) }
    finally { setTask(null) }
  }

  const changeRegion = (next: BoundingBox | null) => {
    clearOcr()
    setRegion(next)
    setNotice("Đã đổi vùng đọc. Bấm Chạy OCR để nhận dạng vùng mới.")
  }

  const chooseLines = (ids: string[]) => {
    setSelectedLines(ids)
    setTarget("")
    setResult(null)
    setBatches([])
    if (target) setNotice("Đã thay đổi dòng được chọn; nhập lại đáp án nếu muốn chấm.")
  }

  const applyText = (source: string, answer: string) => {
    clearOcr()
    setDocument(null)
    setFile(null)
    setRegion(null)
    setManualText(source)
    setTarget(answer)
  }

  const run = async () => {
    if (busy) return
    const input = text.split("\n").map((line) => line.trim()).filter(Boolean)
    const answers = target.split("\n").filter((line) => line.trim())
    if (!input.length) {
      setError(ocr ? "Chọn ít nhất một dòng OCR để chạy mô hình." : "Tải tài liệu và chạy OCR, hoặc dán văn bản OCR có sẵn.")
      textRef.current?.focus()
      return
    }
    if (input.length > maxLines || input.some((line) => line.length > (health?.limits.max_chars_per_line ?? 600))) {
      setError(`Mỗi lượt tối đa ${maxLines} dòng, mỗi dòng ${health?.limits.max_chars_per_line ?? 600} ký tự. Chọn ít dòng hơn hoặc khoanh vùng nhỏ hơn.`)
      return
    }
    if (answers.length && answers.length !== input.length) {
      setError("Đáp án và văn bản OCR cần có cùng số dòng.")
      return
    }
    const chosen = (models?.models[lang] ?? []).filter((model) => selectedModels[lang].includes(model.id) && (!model.modes || model.modes.includes("ocr"))).map((model) => model.id)
    if (!chosen.length) { setError("Chọn ít nhất một mô hình để so sánh."); return }
    setTask("correct")
    setStartedAt(Date.now())
    setNow(Date.now())
    setError(null)
    setRunVersion((value) => value + 1)
    setResult(null)
    const work = createBatches(input, Math.max(1, Math.min(20, health?.limits.batch_lines ?? 20)))
    setBatches([...work])
    try {
      for (const batch of work) {
        batch.status = "running"
        setBatches(work.map((item) => ({ ...item })))
        try {
          const boxes = chosenLines.slice(batch.start, batch.start + batch.lines.length)
          batch.response = await api.correct({ lang, text: batch.lines.join("\n"),
            target: answers.length ? answers.slice(batch.start, batch.start + batch.lines.length).join("\n") : undefined,
            models: chosen, conservative,
            line_boxes: ocr && boxes.every((line) => line.words) ? boxes.map((line) => ({ text: line.text, words: line.words! })) : undefined })
          batch.status = batch.response.results.some((model) => model.error) ? "error" : "done"
        } catch (reason) {
          batch.status = "error"
          batch.error = errorMessage(reason)
        }
        setBatches(work.map((item) => ({ ...item })))
        const data = combineBatches(work, lang, answers)
        if (document && ocr) {
          data.source_line_ids = chosenLines.map((line) => line.id)
          data.ocr_lines = ocr.line_boxes
          data.document = { name: document.name, kind: document.kind, page: document.page,
            page_count: document.page_count, width: document.width, height: document.height,
            sha256: document.sha256, region }
        }
        setResult(data)
      }
      requestAnimationFrame(() => resultRef.current?.focus({ preventScroll: true }))
    } catch (reason) { setError(errorMessage(reason)) }
    finally { setTask(null); setStartedAt(null); setInfoVersion((value) => value + 1) }
  }

  const elapsed = startedAt === null ? 0 : Math.max(0, Math.floor((now - startedAt) / 1000))
  const engineOptions = health?.ocr_engines?.options[lang] ?? []
  const ocrEngine = ocrEngines[lang] ?? health?.ocr_engines?.default[lang]
  const needsTesseract = !ocrEngine || ocrEngine === "tesseract"
  const canOcr = Boolean(health && (!needsTesseract
    || (health.tesseract && health.tesseract_languages.includes(lang === "vi" ? "vie" : "eng"))))

  return (
    <div className="mx-auto flex w-full max-w-[1600px] flex-col gap-5 px-4 py-6 sm:px-6 lg:px-8">
      <header className="flex flex-wrap items-end justify-between gap-4 border-b border-rule pb-5">
        <div className="max-w-[70ch]">
          <h1 className="text-2xl font-semibold tracking-tight text-ink sm:text-[1.8rem]">Soát lỗi OCR báo cáo tài chính</h1>
          <p className="mt-2 text-sm leading-relaxed text-ink-soft">Đối chiếu tài liệu gốc, OCR thô và bản sửa của Transformer. Chọn một dòng để xem đúng vị trí trên trang.</p>
        </div>
        <ServerStatus health={health} error={healthError} />
      </header>

      <form onSubmit={(event) => { event.preventDefault(); void run() }} className="rounded-md border border-rule bg-sheet p-4">
        <fieldset disabled={busy} className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex flex-wrap items-start gap-5">
            <div>
              <p id={langId} className="mb-2 text-xs font-medium text-ink-soft">Ngôn ngữ OCR và mô hình</p>
              <ToggleGroup aria-labelledby={langId} value={[lang]} variant="outline" spacing={0}
                onValueChange={(values: string[]) => values[0] && changeLang(values[0] as Lang)}>
                <ToggleGroupItem value="vi" className="px-3 data-[pressed]:bg-ink data-[pressed]:text-sheet">Tiếng Việt</ToggleGroupItem>
                <ToggleGroupItem value="en" className="px-3 data-[pressed]:bg-ink data-[pressed]:text-sheet">Tiếng Anh</ToggleGroupItem>
              </ToggleGroup>
            </div>
            {engineOptions.length > 0 && <div>
              <label htmlFor={engineId} className="mb-2 block text-xs font-medium text-ink-soft">Bộ OCR</label>
              <select id={engineId} value={ocrEngine} onChange={(event) => setOcrEngines((previous) => ({ ...previous, [lang]: event.target.value as OcrEngine }))}
                className="h-9 rounded-md border border-rule bg-sheet px-2 text-sm">
                {engineOptions.map((option) => <option key={option} value={option}>
                  {OCR_ENGINE_LABELS[option]}{option === health?.ocr_engines?.default[lang] ? " (mặc định)" : ""}
                </option>)}
              </select>
            </div>}
            <details className="min-w-0 max-w-xl pt-1">
              <summary className="cursor-pointer text-sm font-medium">Chọn mô hình ({selectedModels[lang].length})</summary>
              <fieldset className="mt-3 flex flex-wrap gap-x-5 gap-y-3">
                <legend className="sr-only">Mô hình so sánh</legend>
                {(models?.models[lang] ?? []).filter((model) => !model.modes || model.modes.includes("ocr")).map((model) => (
                  <label key={model.id} htmlFor={`${modelsId}-${model.id}`} className="flex cursor-pointer items-start gap-2 text-sm">
                    <Checkbox id={`${modelsId}-${model.id}`} checked={selectedModels[lang].includes(model.id)}
                      onCheckedChange={(checked: boolean) => setSelectedModels((previous) => ({ ...previous,
                        [lang]: checked ? [...previous[lang], model.id] : previous[lang].filter((id) => id !== model.id) }))} />
                    <span>{model.name}<span className="block max-w-56 text-xs text-ink-soft">{model.note}{!model.downloaded && " Cần tải checkpoint lần đầu."}</span></span>
                  </label>
                ))}
                {!models && <p className="text-xs text-ink-soft">Danh sách hiện ra khi kết nối được API.</p>}
              </fieldset>
              <label className="mt-3 flex items-start gap-2 text-sm">
                <Checkbox checked={conservative} onCheckedChange={setConservative} />
                <span>Thêm đối chứng lọc thận trọng<span className="block text-xs text-ink-soft">Giữ OCR khi đổi chuỗi số hoặc sinh bất thường; có thể từ chối cả sửa đúng.</span></span>
              </label>
            </details>
          </div>
          <div className="flex flex-col gap-1">
            <Button type="submit" size="lg">{task === "correct" ? `Đang chạy… ${elapsed}s` : "Chạy so sánh"}</Button>
            <span className="text-xs text-ink-soft">{ocr ? `${chosenLines.length} dòng được chọn` : "Dùng văn bản OCR bên dưới"}</span>
          </div>
        </fieldset>
        {healthError && <Button type="button" variant="link" size="sm" onClick={() => setInfoVersion((value) => value + 1)}>Thử kết nối lại</Button>}
      </form>

      {error && <Alert variant="destructive" role="alert"><AlertTitle>Chưa thực hiện được</AlertTitle><AlertDescription>{error}</AlertDescription></Alert>}
      {notice && <p role="status" className="text-sm text-ink-soft">{notice}</p>}
      {batches.length > 0 && <section aria-label="Tiến độ sửa toàn trang" className="rounded-md border border-rule bg-sheet p-4 text-sm">
        <p role="status">Đã xử lý {batches.filter((batch) => batch.status === "done" || batch.status === "error").length}/{batches.length} lô</p>
        <progress className="mt-2 w-full" aria-label="Tiến độ theo lô" max={batches.length} value={batches.filter((batch) => batch.status === "done" || batch.status === "error").length} />
        <ul className="mt-2 space-y-1">{batches.map((batch) => <li key={batch.index}>
          Lô {batch.index + 1}, dòng {batch.start + 1}–{batch.start + batch.lines.length}: {batch.status === "done" ? "Hoàn tất" : batch.status === "running" ? "Đang xử lý" : batch.status === "error" ? "Có lỗi" : "Đang chờ"}
          {batch.error && <span role="alert" className="ml-2 text-pencil">{batch.error}</span>}
          {batch.response?.results.filter((model) => model.error).map((model) => <p key={model.model} role="alert" className="text-pencil">{model.name}: {model.error}</p>)}
        </li>)}</ul>
      </section>}
      {document && !canOcr && health && <p className="text-sm text-ink-soft">OCR bằng Tesseract cần Tesseract và gói {lang === "vi" ? "vie" : "eng"} trên máy chủ. Bạn vẫn có thể xem tài liệu hoặc dùng ví dụ đã lưu.</p>}

      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <DocumentViewer key={`${document?.sha256 ?? "empty"}-${document?.page ?? 0}`} document={document}
          lines={ocr?.line_boxes ?? []} region={region} activeLineId={activeLineId} busy={busy}
          loading={task === "document"} ocrBusy={task === "ocr"} canOcr={canOcr}
          onFile={(source) => void loadDocument(source)} onPage={(page) => { if (file) void loadDocument(file, page) }}
          onRegion={changeRegion} onLine={setActiveLineId} onOcr={() => void readOcr()} />

        <div className="flex min-w-0 flex-col gap-4">
          {ocr ? <OcrSource ocr={ocr} reviews={result?.line_reviews} sourceLineIds={result?.source_line_ids} selected={selectedLines} activeLineId={activeLineId} maxLines={maxLines}
            disabled={busy} onSelect={chooseLines} onActivate={setActiveLineId} /> : (
            <section className="rounded-md border border-rule bg-sheet p-4" aria-labelledby="manual-title">
              <h2 id="manual-title" className="mb-2 font-semibold text-ink">2. OCR thô</h2>
              <Label htmlFor={textId} className="text-sm">Văn bản OCR</Label>
              <Textarea id={textId} ref={textRef} rows={5} disabled={busy} readOnly={Boolean(document)} value={manualText}
                onChange={(event) => { setManualText(event.target.value); setResult(null); setBatches([]) }}
                spellCheck={false} autoComplete="off" translate="no" className="ledger-line mt-2 min-h-32 bg-sheet text-sm"
                placeholder={document ? "Bấm Chạy OCR bên tài liệu gốc để nhận dạng trang hoặc vùng chọn." : "Tải tài liệu bên trái hoặc dán văn bản OCR có sẵn vào đây…"} />
              <p className="mt-2 text-xs text-ink-soft">{document ? "OCR thô sẽ được giữ nguyên để đối chiếu." : `Mỗi lượt tối đa ${maxLines} dòng, xử lý theo lô tối đa 20 dòng. Dán OCR có sẵn sẽ không có liên kết tọa độ.`}</p>
              {invisibleCount > 0 && <Button type="button" variant="link" size="sm" disabled={busy}
                onClick={() => { setManualText(stripInvisible(manualText)); setTarget(stripInvisible(target)) }}>Xóa {invisibleCount} ký tự vô hình</Button>}
            </section>
          )}

          <details className="rounded-md border border-rule bg-sheet px-4 py-3">
            <summary className="cursor-pointer text-sm font-medium">Đánh giá với đáp án chuẩn</summary>
            <Label htmlFor={targetId} className="mt-3 text-sm">Đáp án (không bắt buộc)</Label>
            <Textarea id={targetId} rows={3} value={target} disabled={busy} onChange={(event) => { setTarget(event.target.value); setResult(null); setBatches([]) }}
              className="ledger-line mt-2 bg-sheet text-sm" spellCheck={false} translate="no" />
            <p className="mt-2 text-xs leading-relaxed text-ink-soft">Đáp án phải cùng thứ tự và số dòng được chọn. Khi chưa có đáp án, hệ thống chỉ đánh dấu thay đổi để bạn kiểm tra trên tài liệu gốc.</p>
          </details>

          <div id="ket-qua" ref={resultRef} tabIndex={-1} aria-busy={task === "correct"} className="min-w-0 focus:outline-none">
            {result ? <CorrectionPanel key={runVersion} data={result} activeLineId={activeLineId} onLine={setActiveLineId} busy={busy} />
              : <section className="rounded-md border border-rule bg-sheet p-5"><h2 className="font-semibold text-ink">Bản soát</h2>
                <p className="mt-2 text-sm leading-relaxed text-ink-soft">Sau khi có OCR, chọn dòng và mô hình rồi bấm Chạy so sánh. Bản sửa hiện ở đây; tài liệu và OCR thô vẫn được giữ để đối chiếu.</p></section>}
          </div>
        </div>
      </div>

      <details className="rounded-md border border-rule bg-sheet p-4">
        <summary className="cursor-pointer text-sm font-medium">Ví dụ dev và phát lại kết quả</summary>
        <div className="mt-3 grid gap-4 md:grid-cols-2">
          <div><p className="mb-2 text-xs font-medium text-ink-soft">Ví dụ văn bản từ tập dev</p>
            {(examples?.[lang] ?? []).map((example) => <Button key={example.title} type="button" size="sm" variant="link" disabled={busy}
              onClick={() => applyText(example.source, example.target)}>{example.title}</Button>)}
          </div>
          <div><p className="mb-2 text-xs leading-relaxed text-ink-soft">Phát lại mẫu hợp đồng duyệt đã lưu, không chạy mô hình trực tiếp và không kèm ảnh gốc.</p>
            <div className="flex flex-col items-start gap-2">{replays.map((item) => <button key={item.id} type="button" disabled={busy}
              className="rounded-sm text-left text-sm underline underline-offset-4 disabled:opacity-50"
              onClick={() => { changeLang(item.response.lang); applyText(item.response.lines.join("\n"), item.response.targets?.join("\n") ?? ""); setRunVersion((value) => value + 1); setResult(item.response) }}>{item.title}</button>)}</div>
          </div>
        </div>
      </details>
    </div>
  )
}
