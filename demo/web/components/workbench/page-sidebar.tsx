"use client"

import { useEffect, useRef, useState, type DragEvent } from "react"

import { Button } from "@/components/ui/button"
import { CORRECTION_MODELS, OCR_ENGINES, type DocumentSession, type Mode, type ParseOptions } from "@/lib/fin2"

const ACCEPT = ".pdf,.png,.jpg,.jpeg,.webp,.tif,.tiff"

interface Props {
  session: DocumentSession | null
  current: number
  selected: Set<number>
  range: string
  mode: Mode
  options: ParseOptions
  busy: boolean
  status: Record<number, "done" | "wait">
  onFile: (file: File) => void
  onPage: (page: number) => void
  onRange: (range: string) => void
  onMode: (mode: Mode) => void
  onOptions: (options: ParseOptions) => void
  onAnalyze: () => void
}

export function PageSidebar(props: Props) {
  const { session, current, selected, range, mode, options, busy } = props
  const engines = OCR_ENGINES.filter((e) => e.langs.includes(options.lang))
  const select = "mt-1 w-full rounded border border-input bg-white px-2 py-1 text-sm"
  const input = useRef<HTMLInputElement>(null)
  const list = useRef<HTMLOListElement>(null)
  useEffect(() => {
    list.current?.querySelector(`[data-page="${current}"]`)?.scrollIntoView({ block: "nearest" })
  }, [current])
  const [over, setOver] = useState(false)

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setOver(false)
    const file = event.dataTransfer.files[0]
    if (file) props.onFile(file)
  }

  return (
    <aside className="flex h-full flex-col gap-3 overflow-hidden border-r border-rule bg-sheet p-3">
      <div
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={onDrop}
        className={`rounded-md border border-dashed p-3 text-center text-xs ${over ? "border-blue-pencil bg-blue-pencil/5" : "border-rule"}`}
      >
        <p className="mb-2 text-ink-soft">Kéo thả PDF/ảnh, dán ảnh (Ctrl+V) hoặc</p>
        <Button size="sm" variant="outline" disabled={busy} onClick={() => input.current?.click()}>Chọn tệp</Button>
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          className="hidden"
          data-testid="upload-input"
          onChange={(e) => { const f = e.target.files?.[0]; if (f) props.onFile(f); e.target.value = "" }}
        />
        <p className="mt-2 text-[11px] text-ink-soft">PDF tối đa 100 MB, 500 trang</p>
      </div>

      {session && (
        <>
          <div className="text-xs">
            <p className="truncate font-medium" title={session.name}>{session.name}</p>
            <p className="text-ink-soft">{session.page_count} trang · {(session.size_bytes / 2 ** 20).toFixed(1)} MB</p>
          </div>
          <label className="text-xs">
            <span className="text-ink-soft">Trang cần phân tích</span>
            <span className="mt-1 flex gap-1">
              <input
                value={range}
                onChange={(e) => props.onRange(e.target.value)}
                placeholder="6-10, 12"
                className="w-full rounded border border-input bg-white px-2 py-1 text-sm"
              />
              <Button size="sm" variant="outline" disabled={busy} onClick={() => props.onRange(`1-${session.page_count}`)}>Tất cả</Button>
            </span>
          </label>
          <label className="text-xs">
            <span className="text-ink-soft">Ngôn ngữ</span>
            <select
              value={options.lang}
              disabled={busy}
              onChange={(e) => {
                const lang = e.target.value as ParseOptions["lang"]
                const engine = OCR_ENGINES.find((x) => x.id === options.engine)?.langs.includes(lang) ? options.engine : "auto"
                props.onOptions({ ...options, lang, engine })
              }}
              className={select}
            >
              <option value="vi">Tiếng Việt</option>
              <option value="en">Tiếng Anh</option>
            </select>
          </label>
          <label className="text-xs">
            <span className="text-ink-soft">Bộ OCR</span>
            <select
              value={options.engine}
              disabled={busy}
              onChange={(e) => props.onOptions({ ...options, engine: e.target.value as ParseOptions["engine"] })}
              className={select}
            >
              {engines.map((e) => <option key={e.id} value={e.id}>{e.label}</option>)}
            </select>
          </label>
          <label className="text-xs">
            <span className="text-ink-soft">Mô hình sửa chữ</span>
            <select
              value={options.model}
              disabled={busy}
              onChange={(e) => props.onOptions({ ...options, model: e.target.value as ParseOptions["model"] })}
              className={select}
            >
              {CORRECTION_MODELS.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </label>
          <div className="flex rounded-md border border-rule text-xs" role="radiogroup" aria-label="Chế độ">
            {(["local", "hybrid"] as const).map((m) => (
              <button
                key={m}
                type="button"
                role="radio"
                aria-checked={mode === m}
                onClick={() => props.onMode(m)}
                className={`flex-1 px-2 py-1.5 ${mode === m ? "bg-ink text-sheet" : "text-ink-soft"}`}
              >
                {m === "local" ? "Local bảo mật" : "Hybrid AI"}
              </button>
            ))}
          </div>
          <Button disabled={busy || selected.size === 0} onClick={props.onAnalyze}>Phân tích BCTC</Button>
          <ol ref={list} className="-mx-1 flex-1 space-y-2 overflow-y-auto px-1" aria-label="Các trang">
            {session.pages.map((p) => (
              <li key={p.page} data-page={p.page}>
                <button
                  type="button"
                  onClick={() => props.onPage(p.page)}
                  className={`flex w-full gap-2 rounded border p-1 text-left text-xs ${p.page === current ? "border-blue-pencil bg-blue-pencil/5" : "border-transparent hover:border-rule"}`}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={p.thumbnail_url} alt="" loading="lazy" className="h-16 w-12 shrink-0 border border-rule bg-white object-cover" />
                  <span className="flex flex-col gap-0.5">
                    <span className="font-medium">Trang {p.page}</span>
                    <span className="text-ink-soft">{p.kind}</span>
                    {p.detected_section !== "other" && (
                      <span className="w-fit rounded bg-ink/80 px-1 text-[10px] text-sheet">{p.detected_section}</span>
                    )}
                    {props.status[p.page] === "done" ? <span className="text-[10px] text-audit">đã xong</span>
                      : props.status[p.page] === "wait" ? <span className="text-[10px] text-ink-soft">đang chờ</span>
                      : selected.has(p.page) && <span className="text-[10px] text-blue-pencil">đã chọn</span>}
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </>
      )}
    </aside>
  )
}
