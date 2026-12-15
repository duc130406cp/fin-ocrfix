"use client"

import { useId, useState } from "react"

import { Button } from "@/components/ui/button"
import type { CorrectResponse } from "@/lib/api"

import { Confusables, DiffLine } from "./diff-line"
import { Legend, Verdict } from "./correction-marks"
import { SummaryTable } from "./summary-table"
import { ReviewPanel } from "./review-panel"

export function CorrectionPanel({ data, activeLineId, onLine, busy }: {
  data: CorrectResponse
  activeLineId: string | null
  onLine: (id: string) => void
  busy: boolean
}) {
  const [selectedModel, setSelectedModel] = useState<string | null>(null)
  const [diff, setDiff] = useState(true)
  const panelId = useId()
  const current = data.results.find((model) => model.model === selectedModel)
    ?? data.results.find((model) => model.model !== "baseline") ?? data.results[0]

  return (
    <section aria-labelledby="correction-title" className="min-w-0 rounded-md border border-rule bg-sheet p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 id="correction-title" className="font-semibold text-ink">Bản soát</h2>
      </div>
      <p role="status" className="mt-2 break-words text-xs leading-relaxed text-ink-soft">
        {data.mode === "replay" ? "Phát lại kết quả đã lưu · không chạy mô hình" : "Kết quả chạy trực tiếp"}
        {` · ${data.lang === "vi" ? "Tiếng Việt" : "Tiếng Anh"} · ${data.lines.length} dòng`}
        {data.sample_ids?.length ? ` · ${data.sample_ids.join(", ")}` : ""}
      </p>
      {data.warnings.map((warning) => <p key={warning} className="mt-2 text-sm text-pencil">{warning}</p>)}
      <div role="tablist" aria-label="Bản sửa theo mô hình" className="mt-4 flex flex-wrap gap-2">
        {data.results.map((model, index) => (
          <Button key={model.model} role="tab" id={`${panelId}-tab-${index}`} aria-controls={panelId}
            tabIndex={current?.model === model.model ? 0 : -1} aria-selected={current?.model === model.model}
            variant={current?.model === model.model ? "default" : "outline"} size="sm"
            onKeyDown={(event) => {
              if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return
              event.preventDefault()
              const next = event.key === "Home" ? 0 : event.key === "End" ? data.results.length - 1
                : (index + (event.key === "ArrowRight" ? 1 : -1) + data.results.length) % data.results.length
              setSelectedModel(data.results[next].model)
              event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus()
            }}
            onClick={() => setSelectedModel(model.model)}>{model.name}</Button>
        ))}
      </div>
      <div className="my-4 flex flex-wrap items-center gap-3">
        <Button type="button" size="xs" variant="outline" aria-pressed={diff} onClick={() => setDiff(!diff)}>Tô thay đổi</Button>
        {!data.targets && <span className="text-xs text-ink-soft">Chưa có đáp án: thay đổi cần đối chiếu với tài liệu, chưa được chấm đúng/sai.</span>}
      </div>
      {diff && <Legend withTarget={Boolean(data.targets)} />}
      <div role="tabpanel" id={panelId} aria-labelledby={`${panelId}-tab-${data.results.indexOf(current)}`} className="mt-4 flex flex-col gap-3">
        {current?.error ? <p role="alert" className="text-sm text-pencil">{current.error}</p> : current?.predictions?.map((prediction, index) => {
          const id = data.source_line_ids?.[index]
          const stats = current.stats?.[index]
          const review = data.line_reviews?.[index]
          const sourceIndex = id ? data.ocr_lines?.findIndex((line) => line.id === id) : undefined
          const number = sourceIndex !== undefined && sourceIndex >= 0 ? sourceIndex + 1 : index + 1
          return (
            <article key={index} className={`min-w-0 rounded-sm border p-3 ${id && id === activeLineId ? "border-blue-pencil bg-blue-pencil/5" : "border-rule"}`}>
              {id ? <button type="button" onClick={() => onLine(id)} className="mb-2 rounded-sm text-xs font-medium underline underline-offset-4">Đối chiếu dòng {number}</button>
                : <p className="mb-2 text-xs text-ink-soft">Dòng {index + 1}</p>}
              <div className="break-words text-sm" translate="no">
                {diff ? <DiffLine source={data.lines[index]} prediction={prediction} target={data.targets?.[index]} />
                  : <span className="ledger-line"><Confusables text={prediction} /></span>}
              </div>
              {data.targets && <p className="mt-2 break-words text-xs text-ink-soft">Đáp án: {data.targets[index]}</p>}
              {review?.bypass && <p className="mt-2 text-xs text-ink-soft">Bỏ qua bộ sửa: {review.bypass_reasons.map((reason) => reason === "short_line" ? "dưới 5 từ" : reason === "number_only" ? "ô chỉ có số" : reason).join(", ")}{review.needs_review && " · Chờ duyệt OCR"}</p>}
              {stats && <div className="mt-2"><Verdict stats={stats} /></div>}
              {current.accepted?.[index] === false && <p className="mt-2 text-xs text-ink-soft">Bộ lọc giữ OCR gốc, cần người kiểm tra.</p>}
            </article>
          )
        })}
      </div>
      {data.results.map((model) => <div key={model.model} hidden={model.model !== current?.model}>
        <ReviewPanel data={data} model={model} onLine={onLine} disabled={busy} />
      </div>)}
      <details className="mt-5 border-t border-rule pt-3">
        <summary className="cursor-pointer text-sm font-medium text-ink">Chỉ số theo mô hình</summary>
        <div className="mt-3"><SummaryTable data={data} /></div>
      </details>
    </section>
  )
}
