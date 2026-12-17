"use client"

import { useCallback, useEffect, useMemo, useState } from "react"

import { Alert, AlertDescription } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { ApiError, downloadFile } from "@/lib/api"
import {
  fin2, parsePageRange, statementRange, type AuditResult, type DocumentSession, type Equation, type Highlight, type Mode,
  type PageParseResult,
} from "@/lib/fin2"

import { DocumentCanvas } from "./document-canvas"
import { Inspector } from "./inspector"
import { PageSidebar } from "./page-sidebar"

type Step = { label: string; state: "todo" | "run" | "done" }
const STEPS = ["Phân trang", "OCR & bóc bảng", "Kiểm chứng kế toán"]
const message = (e: unknown) => e instanceof ApiError ? e.message : "Chưa thực hiện được. Thử lại."
const pageOfCell = (cellId: string) => Number(cellId.match(/^p(\d+)-/)?.[1] ?? 0)

export function Workbench({ lang }: { lang: "vi" | "en" }) {
  const [session, setSession] = useState<DocumentSession | null>(null)
  const [current, setCurrent] = useState(1)
  const [range, setRange] = useState("")
  const [mode, setMode] = useState<Mode>("local")
  const [parses, setParses] = useState<Record<number, PageParseResult>>({})
  const [audit, setAudit] = useState<AuditResult | null>(null)
  const [focused, setFocused] = useState<Set<string>>(new Set())
  const [steps, setSteps] = useState<Step[] | null>(null)
  const [progress, setProgress] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const selected = useMemo(() => new Set(parsePageRange(range, session?.page_count ?? 0)), [range, session])
  const page = session?.pages[current - 1] ?? null
  const highlights = useMemo(() => audit?.highlights.filter((h) => h.page === current) ?? [], [audit, current])

  const upload = useCallback(async (file: File) => {
    setBusy(true)
    setError(null)
    setSteps([{ label: STEPS[0], state: "run" }])
    try {
      const next = await fin2.upload(file)
      setSession(next)
      setParses({})
      setAudit(null)
      setFocused(new Set())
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
    try {
      const results: Record<number, PageParseResult> = {}
      for (const [i, p] of pages.entries()) {
        setProgress(`trang ${p} (${i + 1}/${pages.length})`)
        results[p] = await fin2.parse(session.document_id, p, lang)
        setParses((prev) => ({ ...prev, [p]: results[p] }))
      }
      setSteps(STEPS.map((label, i) => ({ label, state: i < 2 ? "done" : "run" })))
      setProgress(mode === "hybrid" ? "kiểm chứng + Hybrid AI" : "kiểm chứng")
      setAudit(await fin2.audit(session.document_id, mode, pages))
      setSteps(STEPS.map((label) => ({ label, state: "done" })))
      const firstError = pages.find((p) => results[p]?.tables.length)
      if (firstError && !results[current]?.tables.length) setCurrent(firstError)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
      setProgress("")
    }
  }

  const edit = async (cellId: string, text: string) => {
    if (!session) return
    setBusy(true)
    setError(null)
    try {
      const next = await fin2.editCells(session.document_id, [{ cell_id: cellId, text }], mode)
      const p = pageOfCell(cellId)
      const refreshed = await fin2.parse(session.document_id, p, lang)
      setParses((prev) => ({ ...prev, [p]: refreshed }))
      setAudit(next)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }

  const focusEquation = (equation: Equation) => {
    setFocused(new Set(equation.involved_cells))
    const p = equation.page ?? pageOfCell(equation.involved_cells[0] ?? "")
    if (p) setCurrent(p)
  }

  const selectHighlight = (h: Highlight) => {
    const cells = audit?.equations.filter((e) => h.equation_ids.includes(e.id)).flatMap((e) => e.involved_cells) ?? []
    setFocused(new Set([h.target_id, ...cells]))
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
        busy={busy}
        onFile={upload}
        onPage={setCurrent}
        onRange={setRange}
        onMode={setMode}
        onAnalyze={analyze}
      />
      <div className="relative min-h-0">
        {steps && (
          <ol className="absolute left-3 top-3 z-10 flex gap-3 rounded-md border border-rule bg-sheet px-3 py-1 text-xs" aria-label="Tiến trình">
            {steps.map((s) => (
              <li key={s.label} className={s.state === "done" ? "text-audit" : s.state === "run" ? "font-medium text-blue-pencil" : "text-ink-soft"}>
                {s.label}{s.state === "run" && progress ? `: ${progress}` : ""}
              </li>
            ))}
          </ol>
        )}
        {error && (
          <Alert variant="destructive" className="absolute inset-x-3 bottom-3 z-10 w-auto">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
        <DocumentCanvas page={page} highlights={highlights} focused={focused} onSelect={selectHighlight} />
      </div>
      <div className="flex min-h-0 flex-col">
        <div className="flex flex-wrap gap-2 border-b border-l border-rule bg-sheet p-2" role="group" aria-label="Xuất tài liệu">
          {([
            ["export.xlsx", "Xuất Excel"],
            ["report.html", "Báo cáo HTML"],
            ["report.pdf", "Báo cáo PDF"],
          ] as const).map(([file, label]) => (
            <Button key={file} size="sm" variant="outline" disabled={busy || !session || !Object.keys(parses).length} onClick={() => download(file)}>
              {label}
            </Button>
          ))}
        </div>
        <div className="min-h-0 flex-1">
          <Inspector
            parse={parses[current] ?? null}
            audit={audit}
            focused={focused}
            busy={busy}
            onEdit={edit}
            onFocusEquation={focusEquation}
          />
        </div>
      </div>
    </div>
  )
}
