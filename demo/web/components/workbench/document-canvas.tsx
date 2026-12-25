"use client"

import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from "react"

import type { Note, NoteTone } from "@/lib/explain"
import type { BBox, Highlight, PageInfo } from "@/lib/fin2"

export interface ModelFix { id: string; bbox: BBox; before: string; after: string }

// Marks are drawn with mix-blend-multiply, so the print under them always stays readable
const LEVEL_CLASS: Record<Highlight["level"], string> = {
  ok_green: "border-audit/70 bg-audit/10",
  warn_yellow: "border-amber-500 bg-amber-300/25",
  error_red: "border-pencil bg-pencil/20",
}

const TONE_CLASS: Record<NoteTone, string> = {
  ok: LEVEL_CLASS.ok_green,
  warn: LEVEL_CLASS.warn_yellow,
  error: LEVEL_CLASS.error_red,
  model: "border-dashed border-violet-600 bg-violet-400/10",
  plain: "border-rule bg-white",
}
const LEVEL_TONE: Record<Highlight["level"], NoteTone> = { ok_green: "ok", warn_yellow: "warn", error_red: "error" }
const LEGEND: [NoteTone, string][] = [["ok", "Khớp"], ["warn", "Nên xem lại"], ["error", "Phép tính lệch"], ["model", "Mô hình sửa chữ"]]

const overlaps = (a: BBox, b: BBox) =>
  a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height

interface Props {
  page: PageInfo | null
  highlights: Highlight[]
  focused: Set<string>
  focusKey: number
  pin: BBox | null
  onSelect: (highlight: Highlight) => void
  onPick: (x: number, y: number) => void
  onStep: (step: 1 | -1) => boolean
  onGoTo: (page: number) => void
  onRotate: () => void
  busy: boolean
  total: number
  fixes: ModelFix[]
  note: Note | null
}

export function DocumentCanvas({ page, highlights, focused, focusKey, pin, onSelect, onPick, onStep, onGoTo, onRotate, busy, total, fixes, note }: Props) {
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null)
  const surface = useRef<HTMLDivElement>(null)
  const sheet = useRef<HTMLDivElement>(null)
  const flipped = useRef(0)
  const shown = useRef(0)
  const landing = useRef<"top" | "bottom" | null>(null)

  // Scroll to the cells of the equation or line picked in the side panel, keeping the zoom
  useEffect(() => {
    const node = surface.current
    const content = sheet.current
    if (!page || !node || !content || focusKey === shown.current) return
    const boxes = [...highlights.filter((h) => h.bbox && focused.has(h.target_id)).map((h) => h.bbox!), ...(pin ? [pin] : [])]
    if (!boxes.length) return
    shown.current = focusKey
    const top = Math.min(...boxes.map((b) => b.y))
    const bottom = Math.max(...boxes.map((b) => b.y + b.height))
    const left = Math.min(...boxes.map((b) => b.x))
    const right = Math.max(...boxes.map((b) => b.x + b.width))
    const scale = content.offsetWidth / page.width
    const view = node.getBoundingClientRect()
    const room = Math.max(0, content.offsetHeight * zoom - view.height + 32)
    const y = view.height / 2 - 16 - ((top + bottom) / 2) * scale * zoom
    const half = content.offsetWidth / 2
    const screenX = (px: number, ox: number) => content.offsetLeft + half + (px * scale - half) * zoom + ox
    setOffset((o) => {
      const visible = screenX(left, o.x) >= 0 && screenX(right, o.x) <= view.width
      const x = visible ? o.x : o.x + view.width / 2 - screenX((left + right) / 2, o.x)
      return { x, y: Math.min(0, Math.max(-room, y)) }
    })
  }, [focusKey, page, highlights, focused, pin, zoom])

  // The wheel scrolls through the page and moves to the next or previous page at its edge; zoom is on the buttons
  useEffect(() => {
    const node = surface.current
    if (!node) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const box = node.getBoundingClientRect()
      const content = sheet.current?.getBoundingClientRect()
      if (!content || event.timeStamp - flipped.current < 500) return
      const down = event.deltaY > 0
      const room = down ? content.bottom - (box.bottom - 16) : box.top + 16 - content.top
      if (room > 1) {
        const move = Math.min(Math.abs(event.deltaY), room)
        setOffset((o) => ({ ...o, y: o.y + (down ? -move : move) }))
      } else if (onStep(down ? 1 : -1)) {
        flipped.current = event.timeStamp
        landing.current = down ? "top" : "bottom"
      }
    }
    node.addEventListener("wheel", onWheel, { passive: false })
    return () => node.removeEventListener("wheel", onWheel)
  }, [page, onStep])

  // Land at the top or bottom of the page just reached, measured once that page is laid out
  useLayoutEffect(() => {
    const node = surface.current
    const content = sheet.current
    if (!landing.current || !node || !content) return
    const overflow = Math.max(0, content.offsetHeight * zoom - node.getBoundingClientRect().height + 32)
    setOffset((o) => ({ ...o, y: landing.current === "top" ? 0 : -overflow }))
    landing.current = null
  }, [page, zoom])

  if (!page) {
    return <div className="grid h-full place-items-center text-sm text-ink-soft">Chọn một trang ở thanh bên trái.</div>
  }

  const goTo = (input: HTMLInputElement) => {
    const wanted = Number(input.value.trim() || NaN)
    const target = Number.isInteger(wanted) ? Math.min(total, Math.max(1, wanted)) : page.page
    input.value = String(target)
    input.blur()
    if (target === page.page) return
    landing.current = "top"
    onGoTo(target)
  }

  // A corrected name keeps only the violet frame: drawn over the yellow one it looked like an error
  const fixed = new Set(fixes.map((f) => f.id))
  const tones = new Set<NoteTone>([...highlights.filter((h) => !fixed.has(h.target_id)).map((h) => LEVEL_TONE[h.level]), ...(fixes.length ? ["model" as const] : [])])

  const onPointerDown = (event: PointerEvent) => {
    if ((event.target as HTMLElement).dataset.highlight) return
    drag.current = { x: event.clientX, y: event.clientY, ox: offset.x, oy: offset.y }
    ;(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId)
  }
  const onPointerMove = (event: PointerEvent) => {
    if (!drag.current) return
    setOffset({ x: drag.current.ox + event.clientX - drag.current.x, y: drag.current.oy + event.clientY - drag.current.y })
  }

  // A press that did not drag the page is a click on whatever is printed there
  const onPointerUp = (event: PointerEvent) => {
    const start = drag.current
    drag.current = null
    const box = sheet.current?.getBoundingClientRect()
    if (!start || !box || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 4) return
    onPick(((event.clientX - box.left) / box.width) * page.width, ((event.clientY - box.top) / box.height) * page.height)
  }

  return (
    <div className="relative h-full overflow-hidden bg-[#dfe5df]">
      <div className="absolute right-3 top-3 z-10 flex items-center gap-1 rounded-md border border-rule bg-sheet px-2 py-1 text-xs">
        {page && (
          <span data-testid="page-indicator" className="mr-2 border-r border-rule pr-2 font-medium tabular-nums">
            Trang{" "}
            <input key={page.page} defaultValue={page.page} aria-label="Đến trang" inputMode="numeric" autoComplete="off"
              title="Gõ số trang rồi nhấn Enter để đến trang đó"
              className="w-9 rounded border border-rule bg-white px-1 text-center"
              onFocus={(event) => event.currentTarget.select()}
              onBlur={(event) => { event.currentTarget.value = String(page.page) }}
              onKeyDown={(event) => {
                if (event.key === "Enter") goTo(event.currentTarget)
                if (event.key === "Escape") event.currentTarget.blur()
              }}
            />
            /{total}
          </span>
        )}
        <button type="button" className="px-1" onClick={() => setZoom((z) => Math.max(0.4, z / 1.25))}>-</button>
        <button type="button" title="Về 100% và căn giữa trang" className="w-12 rounded text-center tabular-nums hover:bg-rule/40"
          onClick={() => { setZoom(1); setOffset({ x: 0, y: 0 }) }}>
          {Math.round(zoom * 100)}%
        </button>
        <button type="button" className="px-1" onClick={() => setZoom((z) => Math.min(6, z * 1.25))}>+</button>
        <button type="button" aria-label="Xoay trang" title="Xoay trang 90°. Trang đã xoay cần phân tích lại." disabled={busy}
          className="ml-1 border-l border-rule pl-2 pr-1 text-sm leading-none disabled:opacity-40"
          onClick={() => { setOffset({ x: 0, y: 0 }); onRotate() }}>
          ⟳
        </button>
      </div>
      {(tones.size > 0 || note) && (
        <div className="absolute bottom-3 left-3 right-3 z-10 w-fit space-y-1 rounded-md border border-rule bg-sheet px-2 py-1 text-xs">
          {note && (
            <p role="status" className="flex items-start gap-2 text-sm">
              <span className={`mt-1 inline-block h-3 w-4 shrink-0 border ${TONE_CLASS[note.tone]}`} />
              <span>{note.text}</span>
            </p>
          )}
          {tones.size > 0 && (
            <p className="flex flex-wrap items-center gap-x-3 text-ink-soft">
              {LEGEND.filter(([tone]) => tones.has(tone)).map(([tone, label]) => (
                <span key={tone} className="flex items-center gap-1">
                  <span className={`inline-block h-3 w-4 border ${TONE_CLASS[tone]}`} />
                  {label}{tone === "model" ? ` (${fixes.length})` : ""}
                </span>
              ))}
              <span>Bấm vào khung để xem lý do</span>
            </p>
          )}
        </div>
      )}
      <div
        className="h-full w-full cursor-grab touch-none active:cursor-grabbing"
        ref={surface}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={() => { drag.current = null }}
        data-testid="document-canvas"
      >
        <div
          ref={sheet}
          className="relative mx-auto mt-4 origin-top shadow-md"
          style={{
            width: "min(100%, 900px)",
            aspectRatio: `${page.width} / ${page.height}`,
            transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})`,
          }}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={page.image_url} alt={`Trang ${page.page}`} className="h-full w-full select-none bg-white" draggable={false} />
          {fixes.map((f) => (
            <span
              key={f.id}
              data-testid="model-fix"
              title={`OCR đọc: ${f.before}\nMô hình sửa: ${f.after}`}
              className="absolute border border-dashed border-violet-600 bg-violet-400/10 mix-blend-multiply"
              style={{
                left: `${(f.bbox.x / page.width) * 100}%`,
                top: `${(f.bbox.y / page.height) * 100}%`,
                width: `${(f.bbox.width / page.width) * 100}%`,
                height: `${(f.bbox.height / page.height) * 100}%`,
              }}
            />
          ))}
          {pin && (
            <span
              data-testid="located-line"
              className="absolute z-10 animate-pulse rounded-sm outline-2 outline-offset-2 outline-blue-pencil mix-blend-multiply"
              style={{
                left: `${(pin.x / page.width) * 100}%`,
                top: `${(pin.y / page.height) * 100}%`,
                width: `${(pin.width / page.width) * 100}%`,
                height: `${(pin.height / page.height) * 100}%`,
              }}
            />
          )}
          {highlights.map((h) => h.bbox && (
            <button
              key={h.target_id}
              type="button"
              data-highlight={h.level}
              title={[h.equation_ids.join(", "), ...fixes.filter((f) => overlaps(f.bbox, h.bbox!)).map((f) => `OCR đọc: ${f.before}\nMô hình sửa: ${f.after}`)].join("\n")}
              onClick={() => onSelect(h)}
              className={`absolute border mix-blend-multiply ${fixed.has(h.target_id) ? "border-transparent" : LEVEL_CLASS[h.level]} ${focused.has(h.target_id) ? "z-10 animate-pulse outline-2 outline-offset-1 outline-blue-pencil" : ""}`}
              style={{
                left: `${(h.bbox.x / page.width) * 100}%`,
                top: `${(h.bbox.y / page.height) * 100}%`,
                width: `${(h.bbox.width / page.width) * 100}%`,
                height: `${(h.bbox.height / page.height) * 100}%`,
              }}
            />
          ))}
        </div>
      </div>
    </div>
  )
}
