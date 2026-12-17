"use client"

import { diffChars } from "diff"
import { useEffect, useId, useRef, useState } from "react"

import { Button } from "@/components/ui/button"
import { api, ApiError, type CorrectResponse, type Decision, type EditType, type ModelResult, type ReviewBatch } from "@/lib/api"
import { batchKey, bulkDecisions, decisionOf, editLine, EDIT_TYPES, exportDecisions, filterEdits, isProtected, rebuildPreview, type Decisions } from "@/lib/review"

function ChangedText({ before, after, side }: { before: string; after: string; side: "before" | "after" }) {
  const text = side === "before" ? before : after
  if (!text) return <span className="text-ink-soft">{side === "before" ? "Chèn mới" : "Xóa"}</span>
  return <span className="whitespace-pre-wrap" translate="no">{diffChars(before, after).map((part, index) => {
    if ((side === "before" && part.added) || (side === "after" && part.removed)) return null
    return part.added || part.removed ? <mark key={index} className="rounded-sm bg-blue-pencil/10 font-semibold text-ink underline decoration-blue-pencil">{part.value}</mark> : part.value
  })}</span>
}

const percent = (value: number | null, scale = 1) => value === null ? "Chưa có" : `${(value * scale).toLocaleString("vi-VN", { maximumFractionDigits: 1 })}%`

export function ReviewPanel({ data, model, onLine, disabled }: {
  data: CorrectResponse
  model: ModelResult
  onLine: (id: string) => void
  disabled: boolean
}) {
  const [decisions, setDecisions] = useState<Record<string, Decisions>>({})
  const [type, setType] = useState<EditType | "all">("all")
  const [pending, setPending] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [blockers, setBlockers] = useState<{ key: string; batch: string; id: string; label: string }[]>([])
  const rowsRef = useRef(new Map<string, HTMLTableRowElement>())
  const focusRef = useRef<string | null>(null)
  const [focusTick, setFocusTick] = useState(0)
  const panelId = useId()
  const batches: ReviewBatch[] = model.review_batches ?? (model.source !== undefined && model.prediction !== undefined && model.review_edits
    ? [{ index: 0, line_start: 0, source: model.source, prediction: model.prediction, review_edits: model.review_edits }] : [])
  const allRows = batches.flatMap((batch) => batch.review_edits.map((edit) => ({ batch, edit, key: `${batchKey(batch)}:${edit.id}` })))
  const visible = batches.flatMap((batch) => filterEdits(batch.review_edits, decisions[batchKey(batch)] ?? {}, type, pending)
    .map((edit) => ({ batch, edit, key: `${batchKey(batch)}:${edit.id}` })))
  const remainingBlockers = blockers.filter((blocker) => !decisions[blocker.batch]?.[blocker.id])
  const preview = data.lines.flatMap((line, index) => {
    const batch = batches.find((batch) => batch.line_start === index)
    if (batch) return [rebuildPreview(batch.source, batch.review_edits, decisions[batchKey(batch)] ?? {})]
    return batches.some((batch) => index > batch.line_start && index < batch.line_start + batch.source.split("\n").length) ? [] : [line]
  }).join("\n")
  const complete = !disabled && data.complete !== false && !model.batch_errors?.length && !model.error
    && batches.reduce((count, batch) => count + batch.source.split("\n").length, 0) === data.lines.length
  const lineNumber = (line: number) => {
    const id = data.source_line_ids?.[line]
    const position = id ? data.ocr_lines?.findIndex((item) => item.id === id) : undefined
    return position !== undefined && position >= 0 ? position + 1 : line + 1
  }

  // Focus after the filters are cleared and the row is rendered.
  useEffect(() => {
    const row = focusRef.current ? rowsRef.current.get(focusRef.current) : undefined
    if (!row) return
    focusRef.current = null
    row.scrollIntoView({ block: "center", behavior: "smooth" })
    row.focus({ preventScroll: true })
  }, [focusTick, type, pending])
  const focusRow = (key: string) => {
    focusRef.current = key
    setType("all")
    setPending(false)
    setFocusTick((tick) => tick + 1)
  }
  const decide = (batch: ReviewBatch, id: string, decision: Decision) => {
    setDecisions((previous) => ({ ...previous, [batchKey(batch)]: { ...previous[batchKey(batch)], [id]: decision } }))
  }
  const bulk = (action: "safe" | "reject") => {
    setDecisions((previous) => {
      const next = { ...previous }
      for (const batch of batches) next[batchKey(batch)] = bulkDecisions(batch.review_edits, previous[batchKey(batch)] ?? {}, action)
      return next
    })
  }
  const download = async () => {
    if (!complete || exporting) return
    setExporting(true)
    setError(null)
    setBlockers([])
    const texts: string[] = []
    const blocked: typeof blockers = []
    try {
      for (const batch of batches) {
        try {
          const response = await api.export({ source: batch.source, prediction: batch.prediction,
            decisions: exportDecisions(batch.review_edits, decisions[batchKey(batch)] ?? {}) })
          texts.push(response.text)
        } catch (reason) {
          if (!(reason instanceof ApiError) || reason.status !== 409) throw reason
          const edits = reason.detail?.pending_number_edits ?? []
          if (!edits.length) throw new Error("Còn chỉnh sửa số chưa duyệt. Hãy kiểm tra các dòng số trước khi xuất.")
          blocked.push(...edits.map((edit) => ({ key: `${batchKey(batch)}:${edit.id}`, batch: batchKey(batch), id: edit.id,
            label: `Dòng ${lineNumber(editLine(batch, edit))}: ${edit.source} → ${edit.replacement}` })))
        }
      }
      if (blocked.length) {
        setBlockers(blocked)
        focusRow(blocked[0].key)
        return
      }
      const url = URL.createObjectURL(new Blob([texts.join("\n")], { type: "text/plain;charset=utf-8" }))
      const anchor = document.createElement("a")
      anchor.href = url
      anchor.download = `fin-ocrfix-${data.lang}-${data.mode ?? "live"}.txt`
      anchor.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Chưa xuất được kết quả. Thử lại.")
    } finally { setExporting(false) }
  }

  return <section className="mt-5 border-t border-rule pt-4" aria-labelledby={`${panelId}-title`}>
    <h3 id={`${panelId}-title`} className="font-semibold">Duyệt chỉnh sửa</h3>
    <p className="mt-2 text-xs leading-relaxed text-ink-soft">Duyệt riêng từng chỉnh sửa số, đơn vị, viết tắt và ngữ pháp. Chấp nhận tất cả an toàn chỉ áp dụng cho chỉnh sửa đang chờ duyệt ngoài các nhóm này.</p>
    <div className="my-3 flex flex-wrap items-center gap-3 text-sm">
      <label className="flex items-center gap-2">Loại chỉnh sửa
        <select value={type} onChange={(event) => setType(event.target.value as EditType | "all")}
          className="rounded-sm border border-input bg-sheet p-2 focus-visible:outline-2 focus-visible:outline-ring">
          <option value="all">Tất cả loại</option>
          {EDIT_TYPES.map((kind) => <option key={kind}>{kind}</option>)}
        </select>
      </label>
      <label className="flex items-center gap-2"><input type="checkbox" checked={pending} onChange={(event) => setPending(event.target.checked)} />Chỉ chờ duyệt</label>
      <Button size="sm" variant="outline" disabled={exporting || !allRows.length} onClick={() => bulk("safe")}>Chấp nhận tất cả an toàn</Button>
      <Button size="sm" variant="outline" disabled={exporting || !allRows.length} onClick={() => bulk("reject")}>Từ chối tất cả</Button>
    </div>
    <p role="status" className="mb-2 text-xs text-ink-soft">Hiển thị {visible.length}/{allRows.length} chỉnh sửa · {allRows.filter(({ batch, edit }) => decisionOf(edit, decisions[batchKey(batch)] ?? {}) === "pending").length} chờ duyệt</p>
    {remainingBlockers.length > 0 && <div role="alert" className="mb-3 rounded-sm border border-pencil p-3 text-sm text-pencil">
      <p>Các chỉnh sửa số sau đang chặn xuất kết quả:</p>
      <ul className="mt-2 space-y-2">{remainingBlockers.map((blocker) => <li key={blocker.key}><button type="button" className="text-left underline" onClick={() => focusRow(blocker.key)}>{blocker.label}</button></li>)}</ul>
    </div>}
    <div className="max-w-full overflow-x-auto rounded-sm border border-rule focus-visible:outline-2 focus-visible:outline-ring" tabIndex={0} role="region" aria-label="Bảng chỉnh sửa có thể cuộn ngang">
      <table className="w-full min-w-[760px] text-left text-xs" aria-label="Chỉnh sửa cần duyệt">
        <thead className="bg-secondary"><tr>{["Dòng và loại", "Trước", "Sau", "Độ tin cậy OCR", "Độ tin cậy mô hình", "Quyết định"].map((label) => <th key={label} scope="col" className="p-3 align-top">{label}</th>)}</tr></thead>
        <tbody>{visible.map(({ batch, edit, key }) => {
          const explicit = decisions[batchKey(batch)]?.[edit.id]
          const decision = decisionOf(edit, decisions[batchKey(batch)] ?? {})
          const line = editLine(batch, edit)
          const number = lineNumber(line)
          const lineId = data.source_line_ids?.[line]
          const status = explicit === "accept" ? "Đã chấp nhận" : explicit === "reject" ? "Đã từ chối"
            : edit.decision === "auto_apply" ? "Tự áp dụng" : edit.decision === "auto_reject" ? "Tự từ chối" : "Chờ duyệt"
          return <tr key={key} data-edit-id={edit.id} data-blocking={remainingBlockers.some((blocker) => blocker.key === key)}
            tabIndex={-1} ref={(node) => { if (node) rowsRef.current.set(key, node); else rowsRef.current.delete(key) }}
            className="border-t border-rule align-top focus:outline-2 focus:outline-ring data-[blocking=true]:bg-pencil/10">
            <td className="p-3"><p>{edit.type}</p>{lineId ? <button type="button" className="mt-1 underline" onClick={() => onLine(lineId)}>Đối chiếu dòng {number}</button> : <p className="mt-1">Dòng {number}</p>}
              {isProtected(edit) && <p className="mt-1 font-medium">Duyệt riêng</p>}</td>
            <td className="min-w-28 max-w-56 break-words p-3"><ChangedText before={edit.source} after={edit.replacement} side="before" /></td>
            <td className="min-w-28 max-w-56 break-words p-3"><ChangedText before={edit.source} after={edit.replacement} side="after" /></td>
            <td className="p-3 tabular-nums">Thấp nhất: {percent(edit.ocr_confidence.min)}<br />Trung bình: {percent(edit.ocr_confidence.mean)}</td>
            <td className="p-3 tabular-nums">{percent(edit.model_confidence, 100)}</td>
            <td className="p-3"><p className="mb-2 font-medium">{status}</p><div className="flex flex-col items-start gap-2">
              <Button size="xs" variant="outline" disabled={exporting} aria-pressed={decision === "accept"} aria-label={`Chấp nhận chỉnh sửa ${edit.type.toLocaleLowerCase("vi")} ở dòng ${number}, lô ${batch.index + 1}`} onClick={() => decide(batch, edit.id, "accept")}>Chấp nhận</Button>
              <Button size="xs" variant="outline" disabled={exporting} aria-pressed={decision === "reject"} aria-label={`Từ chối chỉnh sửa ${edit.type.toLocaleLowerCase("vi")} ở dòng ${number}, lô ${batch.index + 1}`} onClick={() => decide(batch, edit.id, "reject")}>Từ chối</Button>
            </div></td>
          </tr>
        })}</tbody>
      </table>
    </div>
    {!visible.length && <p className="mt-3 text-sm text-ink-soft">Không có chỉnh sửa phù hợp bộ lọc.</p>}
    {!batches.length && <p className="mt-3 text-sm text-ink-soft">Chưa có dữ liệu duyệt từ máy chủ.</p>}
    <h3 className="mt-5 font-semibold" id={`${panelId}-preview`}>Xem trước văn bản cuối</h3>
    <p className="mt-1 text-xs text-ink-soft">Bản xem trước cập nhật theo quyết định. Tệp tải về được máy chủ dựng lại khi xuất.{data.mode === "replay" && " Đang phát lại ngoại tuyến; cần kết nối máy chủ để xuất."}</p>
    <pre aria-labelledby={`${panelId}-preview`} data-testid="final-preview" className="ledger-line mt-3 whitespace-pre-wrap break-words rounded-sm border border-rule p-3" translate="no">{preview}</pre>
    {model.batch_errors?.map((message) => <p key={message} role="alert" className="mt-2 text-sm text-pencil">{message}</p>)}
    {!complete && <p className="mt-2 text-xs text-ink-soft">Cần hoàn tất mọi lô của mô hình này để xuất toàn bộ văn bản.</p>}
    {error && <p role="alert" className="mt-3 text-sm text-pencil">{error}</p>}
    <Button className="mt-3" disabled={!complete || exporting} onClick={() => void download()}>{exporting ? "Đang xuất…" : "Xuất văn bản cuối"}</Button>
  </section>
}
