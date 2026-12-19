"use client"

import { useMemo, useState, type KeyboardEvent } from "react"

import { Button } from "@/components/ui/button"
import { diffChars, textChanged } from "@/lib/text-diff"
import type { AuditResult, BBox, Cell, Equation, HighlightLevel, PageParseResult } from "@/lib/fin2"

type Tab = "table" | "audit" | "text"

const CELL_CLASS: Record<HighlightLevel, string> = {
  ok_green: "bg-audit/10",
  warn_yellow: "bg-amber-200/60",
  error_red: "bg-pencil/15 text-pencil font-medium",
}
const STATUS_LABEL: Record<Equation["status"], string> = { pass: "Đạt", fail: "Lệch", ambiguous: "Nhập nhằng", skipped: "Bỏ qua" }
const ENGINE_LABEL: Record<string, string> = {
  "pp-ocrv5+vietocr": "PP-OCRv5 + VietOCR",
  "rapidocr+vietocr": "RapidOCR + VietOCR",
  "pp-ocrv5": "PP-OCRv5",
  rapidocr: "RapidOCR",
  tesseract: "Tesseract",
}
const MODEL_LABEL: Record<string, string> = { "byt5-base-ocr": "ByT5-base", "qwen-0.8b": "Qwen3.5-0.8B", rule: "luật" }
const engineLabel = (engine: string) => {
  if (engine === "pdf-text") return "Đọc từ lớp chữ PDF, không cần OCR"
  const model = Object.keys(MODEL_LABEL).find((m) => engine.endsWith(`+${m}`))
  const ocr = model ? engine.slice(0, -model.length - 1) : engine
  const name = `OCR ${ENGINE_LABEL[ocr] ?? ocr}`
  return model ? `${name} · sửa chữ ${MODEL_LABEL[model]}` : name
}
const formatDelta = (v: number | null) => v === null ? "" : (v >= 0 ? "+" : "-") + Math.abs(v).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".")

interface Props {
  parse: PageParseResult | null
  audit: AuditResult | null
  focused: Set<string>
  busy: boolean
  onEdit: (cellId: string, text: string) => void
  onFocusEquation: (equation: Equation) => void
  onLocate: (bbox: BBox | null) => void
}

export function Inspector({ parse, audit, focused, busy, onEdit, onFocusEquation, onLocate }: Props) {
  const [tab, setTab] = useState<Tab>("table")
  const levels = useMemo(() => new Map(audit?.highlights.map((h) => [h.target_id, h.level]) ?? []), [audit])

  return (
    <section className="flex h-full flex-col overflow-hidden border-l border-rule bg-sheet">
      <div role="tablist" className="flex border-b border-rule text-sm">
        {([
          ["table", "Bảng số liệu", "Bảng dựng lại từ trang, bấm đúp vào ô để sửa số"],
          ["audit", "Kiểm tra & Reasoning", "Các phương trình kế toán đạt, lệch và đề xuất sửa"],
          ["text", "Rà soát chữ", "Các dòng chữ mô hình đã sửa, chấp nhận hoặc từ chối từng dòng"],
        ] as const).map(([id, label, hint]) => (
          <button
            key={id}
            role="tab"
            type="button"
            aria-selected={tab === id}
            title={hint}
            onClick={() => setTab(id)}
            className={`flex-1 px-3 py-2 ${tab === id ? "border-b-2 border-ink font-medium" : "text-ink-soft"}`}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="flex-1 overflow-auto p-3">
        {tab === "table" && <TablesView parse={parse} levels={levels} focused={focused} busy={busy} onEdit={onEdit} />}
        {tab === "audit" && <AuditView audit={audit} busy={busy} onEdit={onEdit} onFocusEquation={onFocusEquation} />}
        {tab === "text" && <TextView parse={parse} onLocate={onLocate} />}
      </div>
    </section>
  )
}

function TablesView({ parse, levels, focused, busy, onEdit }: {
  parse: PageParseResult | null
  levels: Map<string, HighlightLevel>
  focused: Set<string>
  busy: boolean
  onEdit: (cellId: string, text: string) => void
}) {
  const [editing, setEditing] = useState<string | null>(null)
  if (!parse) return <p className="text-sm text-ink-soft">Trang này chưa được phân tích. Chọn trang ở ô Trang cần phân tích rồi bấm Phân tích BCTC.</p>
  if (!parse.tables.length) {
    return (
      <div className="space-y-2 text-sm">
        <p className="text-ink-soft">
          Trang {parse.page} là trang văn bản, không có bảng số để kiểm tra. Chữ đã đọc ({parse.prose_lines.length} dòng):
        </p>
        <div className="space-y-0.5 rounded border border-rule bg-white p-3" data-testid="page-text">
          {parse.prose_lines.map((line) => <p key={line.id}>{line.corrected_text}</p>)}
        </div>
      </div>
    )
  }
  const fixedLabels = parse.tables.flatMap((t) => t.rows).filter((r) => {
    const name = r.cells.find((c) => c.col_index === 0)
    return name && textChanged(name.text, name.corrected_text)
  }).length
  return (
    <div className="space-y-6">
      {fixedLabels > 0 && (
        <p className="text-xs text-ink-soft">
          Chỉ tiêu tô tím: mô hình đã sửa chữ ({fixedLabels} dòng), rê chuột để xem bản OCR. Số liệu không đi qua mô hình; số đọc sai được bắt bằng phương trình kế toán.
        </p>
      )}
      {parse.tables.map((table) => {
        const valueCols = table.columns.map((name, i) => ({ name, i })).filter(({ i }) => i >= 3)
        return (
          <div key={table.table_id}>
            <p className="mb-1 text-xs text-ink-soft">
              {table.section} · {table.table_id} · đơn vị {table.unit ?? "?"}{table.unit_scale > 1 ? ` x${table.unit_scale}` : ""} · {engineLabel(parse.engine)}
            </p>
            <table className="w-full border-collapse font-mono text-xs">
              <thead>
                <tr className="border-b border-rule text-left">
                  <th className="py-1 pr-2 font-sans font-medium">Chỉ tiêu</th>
                  <th className="px-1 font-sans font-medium">Mã</th>
                  {valueCols.map(({ name, i }) => <th key={i} className="px-1 text-right font-sans font-medium">{name}</th>)}
                </tr>
              </thead>
              <tbody>
                {table.rows.map((row) => {
                  const byCol = new Map(row.cells.map((c) => [c.col_index, c]))
                  const name = byCol.get(0)
                  const fixed = name && textChanged(name.text, name.corrected_text)
                  return (
                    <tr key={row.row_index} className="border-b border-rule/50 align-top">
                      <td
                        className={`max-w-56 truncate py-1 pr-2 font-sans ${fixed ? "bg-violet-400/15 text-violet-800" : ""}`}
                        data-testid={fixed ? "label-fixed" : undefined}
                        title={fixed ? `OCR đọc: ${name.text}\nMô hình sửa: ${name.corrected_text}` : row.label}
                      >
                        {row.label}
                      </td>
                      <td className="px-1">{row.code}</td>
                      {valueCols.map(({ i }) => {
                        const cell = byCol.get(i)
                        return (
                          <td key={i} className="px-1 text-right">
                            {cell && (
                              <ValueCell
                                cell={cell}
                                level={levels.get(cell.cell_id)}
                                focused={focused.has(cell.cell_id)}
                                editing={editing === cell.cell_id}
                                disabled={busy}
                                onStart={() => setEditing(cell.cell_id)}
                                onDone={(text) => {
                                  setEditing(null)
                                  if (text !== null && text !== cell.corrected_text) onEdit(cell.cell_id, text)
                                }}
                              />
                            )}
                          </td>
                        )
                      })}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )
      })}
    </div>
  )
}

function ValueCell({ cell, level, focused, editing, disabled, onStart, onDone }: {
  cell: Cell
  level?: HighlightLevel
  focused: boolean
  editing: boolean
  disabled: boolean
  onStart: () => void
  onDone: (text: string | null) => void
}) {
  if (editing) return <CellEditor initial={cell.corrected_text} onDone={onDone} />
  const edited = cell.corrected_text !== cell.text
  return (
    <button
      type="button"
      disabled={disabled}
      onDoubleClick={onStart}
      title={`${cell.cell_id}${cell.ocr_conf !== null ? ` · OCR ${cell.ocr_conf.toFixed(0)}%` : ""}${edited ? ` · gốc: ${cell.text}` : ""} · bấm đúp để sửa`}
      className={`rounded px-1 tabular-nums ${level ? CELL_CLASS[level] : ""} ${focused ? "ring-2 ring-blue-pencil" : ""} ${edited ? "underline decoration-dotted" : ""}`}
    >
      {cell.corrected_text || "—"}
    </button>
  )
}

function CellEditor({ initial, onDone }: { initial: string; onDone: (text: string | null) => void }) {
  const [value, setValue] = useState(initial)
  const onKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") onDone(value.trim())
    if (e.key === "Escape") onDone(null)
  }
  return (
    <input
      autoFocus
      value={value}
      onChange={(e) => setValue(e.target.value)}
      onKeyDown={onKey}
      onBlur={() => onDone(null)}
      className="w-36 rounded border border-blue-pencil px-1 text-right"
    />
  )
}

function AuditView({ audit, busy, onEdit, onFocusEquation }: {
  audit: AuditResult | null
  busy: boolean
  onEdit: (cellId: string, text: string) => void
  onFocusEquation: (equation: Equation) => void
}) {
  const [showPassed, setShowPassed] = useState(false)
  if (!audit) return <p className="text-sm text-ink-soft">Bấm “Phân tích BCTC” để chạy kiểm tra.</p>
  const { audit_score: score } = audit
  const order = { fail: 0, ambiguous: 1, skipped: 2, pass: 3 }
  const equations = [...audit.equations].sort((a, b) => order[a.status] - order[b.status])
    .filter((e) => showPassed || e.status !== "pass")
  return (
    <div className="space-y-3 text-sm">
      <div className="grid grid-cols-4 gap-2 text-center">
        <Stat label="Audit score" value={score.pass_rate === null ? "—" : `${(score.pass_rate * 100).toFixed(1)}%`} />
        <Stat label="Đạt" value={`${score.passed}/${score.total}`} />
        <Stat label="Lệch" value={String(score.fail_count)} tone="text-pencil" />
        <Stat label="Nhập nhằng" value={String(score.ambiguous_count)} tone="text-amber-700" />
      </div>
      {audit.explanation && <p className="rounded border border-rule bg-paper p-2 text-xs">{audit.explanation}</p>}
      {audit.findings.length > 0 && (
        <ul className="space-y-1 text-xs text-pencil">
          {audit.findings.map((f, i) => <li key={i}>{f.message}</li>)}
        </ul>
      )}
      <label className="flex items-center gap-2 text-xs text-ink-soft">
        <input type="checkbox" checked={showPassed} onChange={(e) => setShowPassed(e.target.checked)} />
        Hiện cả phương trình đạt
      </label>
      {equations.length === 0 && <p className="text-xs text-audit">Mọi phương trình kế toán đều khớp.</p>}
      <ul className="space-y-2">
        {equations.map((e) => (
          <li key={e.id} className="rounded border border-rule p-2">
            <button type="button" className="w-full text-left" onClick={() => onFocusEquation(e)}>
              <span className={`mr-2 rounded px-1 text-xs ${e.status === "pass" ? "bg-audit/15 text-audit" : e.status === "ambiguous" ? "bg-amber-200 text-amber-800" : "bg-pencil/15 text-pencil"}`}>
                {STATUS_LABEL[e.status]}
              </span>
              <span className="font-mono text-xs">{e.formula}</span>
              <span className="ml-2 text-xs text-ink-soft">{e.column === "prior" ? "kỳ trước" : "kỳ này"} · trang {e.page ?? "?"}</span>
            </button>
            {e.status !== "pass" && (
              <>
                <p className="mt-1 font-mono text-xs">Chênh lệch {formatDelta(e.delta)}</p>
                <p className="mt-1 whitespace-pre-line text-xs text-ink-soft">{e.reasoning_trace}</p>
                {e.suggestion?.unique && (
                  <Button
                    size="sm"
                    className="mt-2"
                    disabled={busy}
                    onClick={() => onEdit(e.suggestion!.cell_id, e.suggestion!.proposed_text)}
                  >
                    Áp dụng đề xuất: {e.suggestion.current_text} → {e.suggestion.proposed_text}
                  </Button>
                )}
              </>
            )}
          </li>
        ))}
      </ul>
    </div>
  )
}

function Stat({ label, value, tone = "" }: { label: string; value: string; tone?: string }) {
  return (
    <div className="rounded border border-rule p-2">
      <p className={`text-base font-semibold tabular-nums ${tone}`}>{value}</p>
      <p className="text-[11px] text-ink-soft">{label}</p>
    </div>
  )
}

function TextView({ parse, onLocate }: { parse: PageParseResult | null; onLocate: (bbox: BBox | null) => void }) {
  const [onlyChanged, setOnlyChanged] = useState(false)
  const all = useMemo(() => [...(parse?.prose_lines ?? [])].sort((a, b) =>
    Number(textChanged(b.text, b.corrected_text)) - Number(textChanged(a.text, a.corrected_text)) || (a.ocr_conf ?? 101) - (b.ocr_conf ?? 101)), [parse])
  const changed = all.filter((line) => textChanged(line.text, line.corrected_text)).length
  const lines = onlyChanged ? all.slice(0, changed) : all
  const [index, setIndex] = useState(0)
  const [decisions, setDecisions] = useState<Record<string, "accept" | "reject">>({})
  if (!parse) return <p className="text-sm text-ink-soft">Trang này chưa được phân tích. Chọn trang ở ô Trang cần phân tích rồi bấm Phân tích BCTC.</p>
  if (!all.length) return <p className="text-sm text-ink-soft">Không có dòng văn bản ngoài bảng.</p>
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const line = lines[Math.min(index, lines.length - 1)]
    if (!line) return
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const next = e.key === "ArrowDown" ? Math.min(lines.length - 1, index + 1) : Math.max(0, index - 1)
      setIndex(next)
      onLocate(lines[next]?.bbox ?? null)
    }
    else if (e.key === "a" || e.key === "A") setDecisions((d) => ({ ...d, [line.id]: "accept" }))
    else if (e.key === "r" || e.key === "R") setDecisions((d) => ({ ...d, [line.id]: "reject" }))
    else return
    e.preventDefault()
  }
  return (
    <div tabIndex={0} onKeyDown={onKey} className="space-y-2 outline-none" aria-label="Rà soát chữ, phím A chấp nhận, R từ chối, mũi tên chuyển dòng">
      <div className="flex items-center justify-between gap-2 text-xs">
        <p data-testid="text-summary">
          <span className="font-medium">Mô hình sửa {changed}/{all.length} dòng.</span>
          <span className="text-ink-soft"> Dòng gạch ngang là chữ OCR gốc. Phím A: đúng, R: cần sửa, ↑/↓: chuyển dòng.</span>
        </p>
        <label className="flex shrink-0 items-center gap-1 text-ink-soft">
          <input type="checkbox" checked={onlyChanged} onChange={(e) => { setOnlyChanged(e.target.checked); setIndex(0) }} />
          Chỉ dòng đã sửa
        </label>
      </div>
      {!lines.length && <p className="text-sm text-ink-soft">Mô hình không sửa dòng nào trên trang này.</p>}
      {lines.map((line, i) => (
        <div
          key={line.id}
          onClick={() => { setIndex(i); onLocate(line.bbox) }}
          title="Bấm để xem dòng này trên trang"
          className={`rounded border p-2 text-sm ${i === index ? "border-blue-pencil" : "border-rule"} ${decisions[line.id] === "accept" ? "bg-audit/10" : decisions[line.id] === "reject" ? "bg-pencil/10" : line.corrected_text !== line.text ? "bg-blue-pencil/5" : ""}`}
        >
          {textChanged(line.text, line.corrected_text) ? (
            <>
              <p data-testid="line-diff">
                {diffChars(line.text, line.corrected_text).filter((d) => d.kind !== "del").map((d, k) => (
                  <span key={k} className={d.kind === "add" ? "rounded-sm bg-violet-400/30 font-semibold text-violet-900" : ""}>{d.text}</span>
                ))}
              </p>
              <p className="text-[11px] text-ink-soft">
                OCR:{" "}
                {diffChars(line.text, line.corrected_text).filter((d) => d.kind !== "add").map((d, k) => (
                  <span key={k} className={d.kind === "del" ? "rounded-sm bg-pencil/20 text-pencil line-through" : ""}>{d.text}</span>
                ))}
              </p>
            </>
          ) : (
            <p>{line.corrected_text}</p>
          )}
          <p className="text-[11px] text-ink-soft">
            {line.id}{line.ocr_conf !== null ? ` · OCR ${line.ocr_conf.toFixed(0)}%` : " · lớp chữ PDF"}
          </p>
        </div>
      ))}
    </div>
  )
}
