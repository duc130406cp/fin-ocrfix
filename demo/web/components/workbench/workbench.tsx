"use client"

import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import { Alert, AlertDescription } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { ApiError, downloadFile } from "@/lib/api"
import {
  fin2, parsePageRange, statementRange, type AuditResult, type BBox, type DocumentSession, type EditSource, type Equation, type Highlight, type Mode,
  type OcrReady, type PageParseResult, type ParseOptions,
} from "@/lib/fin2"
import { explain } from "@/lib/explain"
import { textChanged } from "@/lib/text-diff"

import { DocumentCanvas, type ModelFix } from "./document-canvas"
import { Inspector, type EditedItem, type Reveal } from "./inspector"
import { PageSidebar } from "./page-sidebar"

type Step = { label: string; state: "todo" | "run" | "done" }
const STEPS = ["Phân trang", "OCR & bóc bảng", "Kiểm chứng kế toán"]
const message = (e: unknown) => e instanceof ApiError ? e.message : "Chưa thực hiện được. Thử lại."
const rowOfCell = (cellId: string) => cellId.replace(/-c\d+$/, "")
const inside = (b: BBox, x: number, y: number, pad = 0) =>
  x >= b.x - pad && x <= b.x + b.width + pad && y >= b.y - pad && y <= b.y + b.height + pad
const pageOfCell = (cellId: string) => Number(cellId.match(/^p(\d+)-/)?.[1] ?? 0)

export function Workbench({ initialLang }: { initialLang: "vi" | "en" }) {
  const [options, setOptions] = useState<ParseOptions>({ lang: initialLang, engine: "auto", model: "byt5-base-ocr" })
  const [session, setSession] = useState<DocumentSession | null>(null)
  const [current, setCurrent] = useState(1)
  const [range, setRange] = useState("")
  const [mode, setMode] = useState<Mode>("local")
  const [parses, setParses] = useState<Record<number, PageParseResult>>({})
  const [analyzedBy, setAnalyzedBy] = useState<Record<number, ParseOptions>>({})
  const [audit, setAudit] = useState<AuditResult | null>(null)
  const [focused, setFocused] = useState<Set<string>>(new Set())
  const [focusKey, setFocusKey] = useState(0)
  const [pin, setPin] = useState<{ page: number; bbox: BBox } | null>(null)
  const [reveal, setReveal] = useState<Reveal | null>(null)
  const [picked, setPicked] = useState<{ page: number; id: string } | null>(null)
  const [steps, setSteps] = useState<Step[] | null>(null)
  const [progress, setProgress] = useState("")
  const [busy, setBusy] = useState(false)
  const [run, setRun] = useState<{ pages: number[]; done: number[]; minutes: number | null; stopping: boolean } | null>(null)
  const stop = useRef(false)
  const [error, setError] = useState<string | null>(null)
  const [ready, setReady] = useState<OcrReady | null>(null)

  const selected = useMemo(() => new Set(parsePageRange(range, session?.page_count ?? 0)), [range, session])
  const page = session?.pages[current - 1] ?? null
  const highlights = useMemo(() => audit?.highlights.filter((h) => h.page === current) ?? [], [audit, current])
  const fixes = useMemo(() => {
    const parse = parses[current]
    if (!parse) return []
    const items = [
      ...parse.prose_lines,
      ...parse.tables.flatMap((t) => t.rows.flatMap((r) => r.cells.filter((c) => c.col_index === 0)
        .map((c) => ({ ...c, id: c.cell_id })))),
    ]
    // Text typed by hand is not the model's work any more
    return items.filter((i) => i.before_edit === null).map((i) => ({ id: i.id, bbox: i.bbox, before: i.text, after: i.corrected_text }))
      .filter((f): f is ModelFix => !!f.bbox && textChanged(f.before, f.after))
  }, [parses, current])

  const note = useMemo(() => {
    const parse = parses[current]
    return parse && picked?.page === current ? explain(picked.id, parse, audit) : null
  }, [parses, current, picked, audit])

  const edited = useMemo<EditedItem[]>(() => Object.values(parses).flatMap((parse) => [
    ...parse.tables.flatMap((t) => t.rows.flatMap((r) => r.cells.map((c) => (
      { ...c, id: c.cell_id, page: parse.page, place: `${r.code ? `Mã ${r.code}` : r.label} · ${t.columns[c.col_index] ?? ""}`, hint: r.label }
    )))),
    ...parse.prose_lines.map((l) => ({ ...l, page: parse.page, place: "Dòng chữ", hint: l.corrected_text })),
  ].filter((item) => item.before_edit !== null)), [parses])

  const upload = useCallback(async (file: File) => {
    setBusy(true)
    setError(null)
    setSteps([{ label: STEPS[0], state: "run" }])
    try {
      const next = await fin2.upload(file)
      setSession(next)
      setParses({})
      setAnalyzedBy({})
      setAudit(null)
      setFocused(new Set())
      setPin(null)
      setReveal(null)
      setPicked(null)
      setOptions((o) => ({ ...o, engine: "auto" }))
      const statements = statementRange(next)
      setRange(statements)
      setCurrent(parsePageRange(statements, next.page_count)[0] ?? 1)
      setSteps([{ label: STEPS[0], state: "done" }])
    } catch (e) {
      setError(message(e))
      setSteps(null)
    } finally {
      setBusy(false)
    }
  }, [])

  useEffect(() => {
    fin2.ocrReady().then(setReady).catch(() => setReady(null))
  }, [])

  const missing = ready ? [!ready.paddle && "PaddleOCR", !ready.vietocr && "VietOCR"].filter(Boolean) : []

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const file = [...(event.clipboardData?.files ?? [])].find((f) => f.type.startsWith("image/"))
      if (file && !busy) upload(file)
    }
    window.addEventListener("paste", onPaste)
    return () => window.removeEventListener("paste", onPaste)
  }, [busy, upload])

  const analyze = async () => {
    if (!session) return
    const pages = [...selected]
    setBusy(true)
    setError(null)
    setSteps(STEPS.map((label, i) => ({ label, state: i === 0 ? "done" : i === 1 ? "run" : "todo" })))
    stop.current = false
    const started = Date.now()
    setRun({ pages, done: [], minutes: null, stopping: false })
    try {
      const results: Record<number, PageParseResult> = {}
      for (const [i, p] of pages.entries()) {
        if (stop.current) break
        setProgress(`trang ${p} (${i + 1}/${pages.length})`)
        results[p] = await fin2.parse(session.document_id, p, options)
        setAnalyzedBy((prev) => ({ ...prev, [p]: options }))
        setParses((prev) => ({ ...prev, [p]: results[p] }))
        // A sideways scan is turned upright while it is read; its image and size change with it
        if (results[p].rotation !== session.pages[p - 1].rotation) setSession(await fin2.session(session.document_id))
        const left = pages.length - i - 1
        const minutes = Math.ceil(((Date.now() - started) / (i + 1)) * left / 60000)
        setRun((prev) => prev && { ...prev, done: [...prev.done, p], minutes: left ? minutes : null })
        // Local checks take milliseconds, so the audit is refreshed as soon as a page with tables is ready
        if (mode === "local" && left && results[p].tables.length) {
          setAudit(await fin2.audit(session.document_id, "local", pages.filter((q) => results[q])))
        }
      }
      const parsed = pages.filter((p) => results[p])
      if (parsed.length) {
        setSteps(STEPS.map((label, i) => ({ label, state: i < 2 ? "done" : "run" })))
        setProgress(mode === "hybrid" ? "kiểm chứng + Hybrid AI" : "kiểm chứng")
        setAudit(await fin2.audit(session.document_id, mode, parsed))
        setSteps(STEPS.map((label) => ({ label, state: "done" })))
      }
      const firstError = parsed.find((p) => results[p]?.tables.length)
      if (firstError && !results[current]?.tables.length) setCurrent(firstError)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
      setProgress("")
      setRun(null)
    }
  }

  const edit = async (cellId: string, text: string, source: EditSource = "manual") => {
    if (!session) return
    setBusy(true)
    setError(null)
    try {
      const next = await fin2.editCells(session.document_id, [{ cell_id: cellId, text, source }], mode)
      const p = pageOfCell(cellId)
      const refreshed = await fin2.parse(session.document_id, p, analyzedBy[p] ?? options)
      setParses((prev) => ({ ...prev, [p]: refreshed }))
      setAudit(next)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  const rotate = async () => {
    if (!session || !page) return
    setBusy(true)
    setError(null)
    try {
      setSession(await fin2.rotate(session.document_id, current, (page.rotation + 90) % 360))
      setPin(null)
      setFocused(new Set())
      if (parses[current]) {
        const rest = Object.keys(parses).map(Number).filter((p) => p !== current)
        setParses((prev) => Object.fromEntries(Object.entries(prev).filter(([p]) => Number(p) !== current)))
        setAudit(rest.length ? await fin2.audit(session.document_id, "local", rest) : null)
      }
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  const step = useCallback((delta: 1 | -1) => {
    const next = current + delta
    if (!session || next < 1 || next > session.page_count) return false
    setCurrent(next)
    return true
  }, [current, session])

  const focusEquation = (equation: Equation) => {
    setFocused(new Set(equation.involved_cells))
    setPin(null)
    setPicked(null)
    setFocusKey((k) => k + 1)
    const p = equation.page ?? pageOfCell(equation.involved_cells[0] ?? "")
    if (p) setCurrent(p)
  }

  const focusEdited = ({ id, bbox, page: p }: EditedItem) => {
    setFocused(new Set([id]))
    setPin(bbox && { page: p, bbox })
    setPicked({ page: p, id })
    setFocusKey((k) => k + 1)
    setCurrent(p)
  }

  const locate = (bbox: BBox | null) => {
    if (!bbox) return
    setFocused(new Set())
    setPicked(null)
    setPin({ page: current, bbox })
    setFocusKey((k) => k + 1)
  }

  const selectHighlight = (h: Highlight) => {
    setPin(null)
    const cells = audit?.equations.filter((e) => h.equation_ids.includes(e.id)).flatMap((e) => e.involved_cells) ?? []
    setFocused(new Set([h.target_id, ...cells]))
    setPicked({ page: current, id: h.target_id })
    showInPanel("row", rowOfCell(h.target_id))
  }

  const showInPanel = (kind: Reveal["kind"], id: string) => setReveal((r) => ({ kind, id, key: (r?.key ?? 0) + 1 }))

  // Find what was read at a point of the page: a table cell, else its table row, else a line of text
  const pick = (x: number, y: number) => {
    const parse = parses[current]
    if (!parse) return
    const rows = parse.tables.flatMap((t) => t.rows.map((r) => ({ table: t, cells: r.cells.filter((c) => c.bbox) })))
    const cell = rows.flatMap((r) => r.cells).find((c) => inside(c.bbox!, x, y, 3))
      ?? rows.find(({ table, cells }) => cells.length && table.bbox && inside(table.bbox, x, y)
        && y >= Math.min(...cells.map((c) => c.bbox!.y)) && y <= Math.max(...cells.map((c) => c.bbox!.y + c.bbox!.height)))?.cells[0]
    const line = cell ? undefined : parse.prose_lines.find((l) => l.bbox && inside(l.bbox, x, y, 3))
    const found = cell ?? line
    if (!found) return
    // The page stays where it is: the reader is already looking at this spot
    setPin({ page: current, bbox: found.bbox! })
    setPicked({ page: current, id: cell ? cell.cell_id : line!.id })
    setFocused(new Set(cell ? [cell.cell_id] : []))
    if (cell) showInPanel("row", rowOfCell(cell.cell_id))
    else if (line) showInPanel("line", line.id)
  }

  const download = async (file: "export.xlsx" | "report.html" | "report.pdf") => {
    if (!session) return
    setBusy(true)
    setError(null)
    try {
      await downloadFile(`/api/document/${session.document_id}/${file}`, `${session.document_id}-${file}`)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="grid h-[calc(100vh-3rem)] grid-cols-[260px_minmax(0,1fr)_minmax(380px,34%)]">
      <PageSidebar
        session={session}
        current={current}
        selected={selected}
        range={range}
        mode={mode}
        options={options}
        busy={busy}
        status={run ? Object.fromEntries(run.pages.map((p) => [p, run.done.includes(p) ? "done" : "wait"]))
          : Object.fromEntries(Object.keys(parses).map((p) => [p, "done"]))}
        onFile={upload}
        onPage={setCurrent}
        onRange={setRange}
        onMode={setMode}
        onOptions={setOptions}
        onAnalyze={analyze}
      />
      <div className="relative min-h-0">
        {steps?.some((s) => s.state !== "done") && (
          <ol className="absolute left-3 top-3 z-10 flex max-w-[max(12rem,calc(100%_-_19rem))] flex-wrap gap-x-3 rounded-md border border-rule bg-sheet px-3 py-1 text-xs" aria-label="Tiến trình">
            {steps.map((s) => (
              <li key={s.label} className={s.state === "done" ? "text-audit" : s.state === "run" ? "font-medium text-blue-pencil" : "text-ink-soft"}>
                {s.label}{s.state === "run" && progress ? `: ${progress}` : ""}
              </li>
            ))}
          </ol>
        )}
        {run && (
          <div className="absolute inset-x-3 top-12 z-10 rounded-md border border-rule bg-sheet px-3 py-2 text-xs" data-testid="scan-progress">
            <div className="flex items-center justify-between gap-3">
              <span>
                Đã xong {run.done.length}/{run.pages.length} trang
                {run.minutes !== null && `, còn khoảng ${run.minutes} phút`}
                . Bấm vào trang đã xong để xem trong lúc chờ.
              </span>
              <Button size="sm" variant="outline" disabled={run.stopping} onClick={() => { stop.current = true; setRun({ ...run, stopping: true }) }}>
                {run.stopping ? "Đang dừng" : "Dừng"}
              </Button>
            </div>
            <div className="mt-2 h-1.5 rounded bg-rule">
              <div className="h-1.5 rounded bg-blue-pencil transition-all" style={{ width: `${(100 * run.done.length) / run.pages.length}%` }} />
            </div>
          </div>
        )}
        {missing.length > 0 && (
          <Alert className="absolute inset-x-3 top-12 z-10 w-auto" data-testid="ocr-missing">
            <AlertDescription>
              Thiếu {missing.join(" và ")}: Workbench sẽ dùng bộ OCR dự phòng, kết quả kém hơn. Chạy python tools/setup.py rồi khởi động lại.
            </AlertDescription>
          </Alert>
        )}
        {error && (
          <Alert variant="destructive" className="absolute inset-x-3 bottom-3 z-30 w-auto">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        <DocumentCanvas page={page} highlights={highlights} focused={focused} focusKey={focusKey} pin={pin?.page === current ? pin.bbox : null} onSelect={selectHighlight} onPick={pick} onStep={step} onGoTo={setCurrent} onRotate={rotate} busy={busy} total={session?.page_count ?? 0} fixes={fixes} note={note} />
      </div>
      <div className="flex min-h-0 flex-col">
        <div className="flex flex-wrap gap-2 border-b border-l border-rule bg-sheet p-2" role="group" aria-label="Xuất tài liệu">
          {([
            ["export.xlsx", "Xuất Excel", "Các bảng đã kiểm tra, ô tổng giữ công thức =SUM"],
            ["report.html", "Báo cáo HTML", "Báo cáo kiểm tra: phương trình đạt, lệch và đề xuất sửa"],
            ["report.pdf", "Báo cáo PDF", "Báo cáo kiểm tra dạng PDF"],
          ] as const).map(([file, label, hint]) => (
            <Button key={file} size="sm" variant="outline" title={hint} disabled={busy || !session || !Object.keys(parses).length} onClick={() => download(file)}>
              {label}
            </Button>
          ))}
        </div>
        <div className="min-h-0 flex-1">
          <Inspector
            parse={parses[current] ?? null}
            audit={audit}
            focused={focused}
            reveal={reveal}
            busy={busy}
            onEdit={edit}
            onFocusEquation={focusEquation}
            edited={edited}
            onFocusEdited={focusEdited}
            onLocate={locate}
          />
        </div>
      </div>
    </div>
  )
}
