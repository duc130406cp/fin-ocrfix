"use client"

import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from "react"

import type { BBox, Highlight, PageInfo } from "@/lib/fin2"

export interface ModelFix { id: string; bbox: BBox; before: string; after: string }

const LEVEL_CLASS: Record<Highlight["level"], string> = {
  ok_green: "border-audit/70 bg-audit/10",
  warn_yellow: "border-amber-500 bg-amber-300/25",
  error_red: "border-pencil bg-pencil/20",
}

const overlaps = (a: BBox, b: BBox) =>
  a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height

interface Props {
  page: PageInfo | null
  highlights: Highlight[]
  focused: Set<string>
  focusKey: number
  pin: BBox | null
  onSelect: (highlight: Highlight) => void
  onStep: (step: 1 | -1) => boolean
  total: number
  fixes: ModelFix[]
}

export function DocumentCanvas({ page, highlights, focused, focusKey, pin, onSelect, onStep, total, fixes }: Props) {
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

  const onPointerDown = (event: PointerEvent) => {
    if ((event.target as HTMLElement).dataset.highlight) return
    drag.current = { x: event.clientX, y: event.clientY, ox: offset.x, oy: offset.y }
    ;(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId)
  }
  const onPointerMove = (event: PointerEvent) => {
    if (!drag.current) return
    setOffset({ x: drag.current.ox + event.clientX - drag.current.x, y: drag.current.oy + event.clientY - drag.current.y })
  }

  return (
    <div className="relative h-full overflow-hidden bg-[#dfe5df]">
      <div className="absolute right-3 top-3 z-10 flex items-center gap-1 rounded-md border border-rule bg-sheet px-2 py-1 text-xs">
        {page && (
          <span data-testid="page-indicator" className="mr-2 border-r border-rule pr-2 font-medium tabular-nums">
            Trang {page.page}/{total}
          </span>
        )}
        <button type="button" className="px-1" onClick={() => setZoom((z) => Math.max(0.4, z / 1.25))}>-</button>
        <button type="button" title="Về 100% và căn giữa trang" className="w-12 rounded text-center tabular-nums hover:bg-rule/40"
          onClick={() => { setZoom(1); setOffset({ x: 0, y: 0 }) }}>
          {Math.round(zoom * 100)}%
        </button>
        <button type="button" className="px-1" onClick={() => setZoom((z) => Math.min(6, z * 1.25))}>+</button>
      </div>
      {fixes.length > 0 && (
        <div className="absolute bottom-3 left-3 z-10 flex items-center gap-2 rounded-md border border-rule bg-sheet px-2 py-1 text-xs">
          <span className="inline-block h-3 w-4 border-2 border-dashed border-violet-600 bg-violet-400/15" />
          Mô hình sửa {fixes.length} chỗ trên trang này. Rê chuột vào khung tím để xem.
        </div>
      )}
      <div
        className="h-full w-full cursor-grab touch-none active:cursor-grabbing"
        ref={surface}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={() => { drag.current = null }}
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
              className="absolute border-2 border-dashed border-violet-600 bg-violet-400/15"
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
              className="absolute z-10 animate-pulse rounded-sm ring-4 ring-blue-pencil"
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
              className={`absolute border ${LEVEL_CLASS[h.level]} ${focused.has(h.target_id) ? "z-10 animate-pulse ring-4 ring-blue-pencil" : ""}`}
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
