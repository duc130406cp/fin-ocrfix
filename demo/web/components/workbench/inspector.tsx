"use client"

import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react"

import { Button } from "@/components/ui/button"
import { diffChars, textChanged } from "@/lib/text-diff"
import { modelText, type AuditResult, type BBox, type Cell, type EditSource, type Equation, type HighlightLevel, type PageParseResult, type ProseLine } from "@/lib/fin2"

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

// A number, row name or line of text changed by hand
export interface EditedItem {
  id: string
  page: number
  place: string
  hint: string
  bbox: BBox | null
  corrected_text: string
  before_edit: string | null
  edited_by: EditSource | null
}

// The table row or line of text picked on the page; key grows with every pick
export interface Reveal { kind: "row" | "line"; id: string; key: number }

interface Props {
  parse: PageParseResult | null
  audit: AuditResult | null
  focused: Set<string>
  reveal: Reveal | null
  busy: boolean
  edited: EditedItem[]
  onEdit: (cellId: string, text: string, source?: EditSource) => void
  onFocusEquation: (equation: Equation) => void
  onFocusEdited: (edited: EditedItem) => void
  onLocate: (bbox: BBox | null) => void
}

export function Inspector({ parse, audit, focused, reveal, busy, edited, onEdit, onFocusEquation, onFocusEdited, onLocate }: Props) {
  const [tab, setTab] = useState<Tab>("table")
  const [revealed, setRevealed] = useState(0)
  const panel = useRef<HTMLDivElement>(null)
  if (reveal && reveal.key !== revealed) {
    setRevealed(reveal.key)
    setTab(reveal.kind === "row" ? "table" : "text")
  }
  useEffect(() => {
    const node = reveal && panel.current?.querySelector(`[data-${reveal.kind}="${reveal.id}"]`)
    if (!node || !panel.current) return
    // Only down or up: scrollIntoView would also shift a wide table sideways
    const [row, view] = [node.getBoundingClientRect(), panel.current.getBoundingClientRect()]
    panel.current.scrollTop += row.top - view.top - (view.height - row.height) / 2
  }, [reveal])
  const levels = useMemo(() => new Map(audit?.highlights.map((h) => [h.target_id, h.level]) ?? []), [audit])

  return (
    <section className="flex h-full flex-col overflow-hidden border-l border-rule bg-sheet">
      <div role="tablist" className="flex border-b border-rule text-sm">
        {([
          ["table", "Bảng số liệu", "Bảng dựng lại từ trang, bấm đúp vào ô để sửa số hoặc tên chỉ tiêu"],
          ["audit", "Kiểm tra & Reasoning", "Các phương trình kế toán đạt, lệch và đề xuất sửa"],
          ["text", "Rà soát chữ", "Các dòng chữ mô hình đã sửa, bấm đúp để sửa lại hoặc dùng chữ OCR gốc"],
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
      <div ref={panel} className="flex-1 overflow-auto p-3">
        {tab === "table" && <TablesView parse={parse} levels={levels} focused={focused} revealed={reveal?.id} busy={busy} onEdit={onEdit} />}
        {tab === "audit" && (
          <>
            <AuditView audit={audit} busy={busy} onEdit={onEdit} onFocusEquation={onFocusEquation} />
            {edited.length > 0 && <EditedView edited={edited} busy={busy} onEdit={onEdit} onFocusEdited={onFocusEdited} />}
          </>
        )}
        {tab === "text" && <TextView parse={parse} reveal={reveal} busy={busy} onEdit={onEdit} onLocate={onLocate} />}
      </div>
    </section>
  )
}

function TablesView({ parse, levels, focused, revealed, busy, onEdit }: {
  parse: PageParseResult | null
  levels: Map<string, HighlightLevel>
  focused: Set<string>
  revealed?: string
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
  const finish = (id: string, shown: string) => (text: string | null) => {
    setEditing(null)
    if (text !== null && text !== shown) onEdit(id, text)
  }
  const fixedLabels = parse.tables.flatMap((t) => t.rows).filter((r) => {
    const name = r.cells.find((c) => c.col_index === 0)
    return name && textChanged(name.text, modelText(name))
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
                  const retyped = name && name.before_edit !== null
                  const fixed = name && !retyped && textChanged(name.text, name.corrected_text)
                  const rowId = `${table.table_id}-r${row.row_index}`
                  return (
                    <tr key={row.row_index} data-row={rowId} className={`border-b border-rule/50 align-top ${rowId === revealed ? "bg-blue-pencil/15" : ""}`}>
                      <td
                        className={`min-w-40 max-w-56 break-words py-1 pr-2 font-sans ${fixed ? "bg-violet-400/15 text-violet-800" : ""} ${retyped ? "underline decoration-dotted" : ""}`}
                        data-testid={fixed ? "label-fixed" : undefined}
                        title={`${fixed ? `OCR đọc: ${name.text}\nMô hình sửa: ${name.corrected_text}` : retyped ? `Trước khi sửa: ${name.before_edit}` : row.label}${name ? "\nBấm đúp để sửa" : ""}`}
                        onDoubleClick={() => name && !busy && setEditing(name.cell_id)}
                      >
                        {name && editing === name.cell_id
                          ? <TextEditor item={name} onDone={finish(name.cell_id, name.corrected_text)} />
                          : row.label || (retyped ? "(trống)" : "")}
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
                                onDone={finish(cell.cell_id, cell.corrected_text)}
                              />
                            )}
                            {!cell && (editing === `${rowId}-c${i}`
                              ? <CellEditor initial="" onDone={finish(`${rowId}-c${i}`, "")} />
                              : (
                                <button
                                  type="button"
                                  disabled={busy}
                                  aria-label={`Ô trống${row.code ? ` mã ${row.code}` : ""}, ${table.columns[i]}`}
                                  title="Không đọc được số ở ô này. Nếu trên giấy có số, bấm đúp để nhập"
                                  onDoubleClick={() => setEditing(`${rowId}-c${i}`)}
                                  className="h-4 w-16 rounded border border-dashed border-rule align-middle"
                                />
                              ))}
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

// Row names and lines of text run over several lines, so they are typed in a larger box
function TextEditor({ item, onDone }: { item: Cell | ProseLine; onDone: (text: string | null) => void }) {
  const [value, setValue] = useState(item.corrected_text)
  return (
    <span className="block text-ink" onClick={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
      <textarea
        autoFocus
        aria-label="Sửa chữ"
        rows={3}
        value={value}
        onFocus={(e) => e.target.setSelectionRange(value.length, value.length)}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          e.stopPropagation()
          // Enter also confirms a word in Vietnamese input methods
          if (e.key === "Enter" && !e.nativeEvent.isComposing) {
            e.preventDefault()
            onDone(value.replace(/\s+/g, " ").trim())
          }
          if (e.key === "Escape") onDone(null)
        }}
        onBlur={() => onDone(null)}
        className="w-full rounded border border-blue-pencil bg-white px-1"
      />
      <span className="block text-[11px] text-ink-soft">Enter để lưu, Esc để bỏ</span>
      {textChanged(item.text, item.corrected_text) && <UseOcrText onUse={() => onDone(item.text)} />}
    </span>
  )
}

function UseOcrText({ disabled, onUse }: { disabled?: boolean; onUse: () => void }) {
  return (
    <button
      type="button"
      disabled={disabled}
      title="Bỏ chữ mô hình sửa, dùng lại chữ OCR đọc"
      className="text-[11px] text-blue-pencil underline"
      // Keep the focus in the text box: leaving it closes the box before the click arrives
      onMouseDown={(e) => e.preventDefault()}
      onClick={(e) => { e.stopPropagation(); onUse() }}
      onDoubleClick={(e) => e.stopPropagation()}
    >
      Dùng chữ OCR gốc
    </button>
  )
}

function EditedView({ edited, busy, onEdit, onFocusEdited }: {
  edited: EditedItem[]
  busy: boolean
  onEdit: (cellId: string, text: string) => void
  onFocusEdited: (edited: EditedItem) => void
}) {
  return (
    <section aria-label="Đã sửa" className="mt-4 border-t border-rule pt-3 text-sm">
      <h3 className="font-medium">Đã sửa ({edited.length})</h3>
      <ul className="mt-2 space-y-2">
        {edited.map((item) => (
          <li key={item.id} className="flex items-center gap-2 rounded border border-rule p-2">
            <button type="button" className="min-w-0 flex-1 text-left" title="Bấm để xem chỗ này trên trang" onClick={() => onFocusEdited(item)}>
              <span className="block truncate text-xs text-ink-soft" title={item.hint}>
                Trang {item.page} · {item.place} · {item.edited_by === "suggestion" ? "Theo đề xuất" : "Sửa tay"}
              </span>
              <span className="block break-words font-mono text-xs">
                {item.before_edit || "(trống)"} → {item.corrected_text || "(trống)"}
              </span>
            </button>
            <Button size="sm" variant="outline" disabled={busy} title="Trả chỗ này về như trước khi sửa"
              onClick={() => onEdit(item.id, item.before_edit ?? "")}>
              Hoàn tác
            </Button>
          </li>
        ))}
      </ul>
    </section>
  )
}

function AuditView({ audit, busy, onEdit, onFocusEquation }: {
  audit: AuditResult | null
  busy: boolean
  onEdit: (cellId: string, text: string, source?: EditSource) => void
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
                    onClick={() => onEdit(e.suggestion!.cell_id, e.suggestion!.proposed_text, "suggestion")}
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

function TextView({ parse, reveal, busy, onEdit, onLocate }: {
  parse: PageParseResult | null
  reveal: Reveal | null
  busy: boolean
  onEdit: (lineId: string, text: string) => void
  onLocate: (bbox: BBox | null) => void
}) {
  const [editing, setEditing] = useState<string | null>(null)
  const [onlyChanged, setOnlyChanged] = useState(false)
  const all = useMemo(() => [...(parse?.prose_lines ?? [])].sort((a, b) =>
    Number(textChanged(b.text, modelText(b))) - Number(textChanged(a.text, modelText(a))) || (a.ocr_conf ?? 101) - (b.ocr_conf ?? 101)), [parse])
  const changed = all.filter((line) => textChanged(line.text, modelText(line))).length
  const lines = onlyChanged ? all.slice(0, changed) : all
  const [index, setIndex] = useState(0)
  const [revealed, setRevealed] = useState(0)
  if (reveal && reveal.key !== revealed) {
    setRevealed(reveal.key)
    const found = all.findIndex((line) => line.id === reveal.id)
    if (found >= 0) {
      setIndex(found)
      if (found >= changed) setOnlyChanged(false)
    }
  }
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
    else return
    e.preventDefault()
  }
  return (
    <div tabIndex={0} onKeyDown={onKey} className="space-y-2 outline-none" aria-label="Rà soát chữ, mũi tên chuyển dòng">
      <div className="flex items-center justify-between gap-2 text-xs">
        <p data-testid="text-summary">
          <span className="font-medium">Mô hình sửa {changed}/{all.length} dòng.</span>
          <span className="text-ink-soft"> Dòng gạch ngang là chữ OCR gốc. Bấm một dòng hoặc dùng ↑/↓ để xem vị trí trên trang, bấm đúp để sửa.</span>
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
          data-line={line.id}
          onClick={() => { setIndex(i); onLocate(line.bbox) }}
          onDoubleClick={() => !busy && setEditing(line.id)}
          title="Bấm để xem dòng này trên trang, bấm đúp để sửa"
          className={`rounded border p-2 text-sm ${i === index ? "border-blue-pencil" : "border-rule"} ${line.corrected_text !== line.text ? "bg-blue-pencil/5" : ""}`}
        >
          {editing === line.id ? (
            <TextEditor item={line} onDone={(text) => {
              setEditing(null)
              if (text !== null && text !== line.corrected_text) onEdit(line.id, text)
            }} />
          ) : line.before_edit !== null ? (
            <>
              <p data-testid="line-edited">{line.corrected_text || "(trống)"}</p>
              <p className="text-[11px] text-ink-soft">Đã sửa tay, trước đó: {line.before_edit || "(trống)"}</p>
              <button
                type="button"
                disabled={busy}
                className="text-[11px] text-blue-pencil underline"
                onClick={(e) => { e.stopPropagation(); onEdit(line.id, line.before_edit!) }}
                onDoubleClick={(e) => e.stopPropagation()}
              >
                Hoàn tác
              </button>
            </>
          ) : textChanged(line.text, line.corrected_text) ? (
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
              <UseOcrText disabled={busy} onUse={() => onEdit(line.id, line.text)} />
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
