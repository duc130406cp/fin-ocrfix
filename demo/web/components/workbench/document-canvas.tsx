"use client"

import { useEffect, useRef, useState, type PointerEvent } from "react"

import type { Highlight, PageInfo } from "@/lib/fin2"

const LEVEL_CLASS: Record<Highlight["level"], string> = {
  ok_green: "border-audit/70 bg-audit/10",
  warn_yellow: "border-amber-500 bg-amber-300/25",
  error_red: "border-pencil bg-pencil/20",
}

interface Props {
  page: PageInfo | null
  highlights: Highlight[]
  focused: Set<string>
  onSelect: (highlight: Highlight) => void
}

export function DocumentCanvas({ page, highlights, focused, onSelect }: Props) {
  const [zoom, setZoom] = useState(1)
  const [offset, setOffset] = useState({ x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null)
  const surface = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const node = surface.current
    if (!node) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      setZoom((z) => Math.min(6, Math.max(0.4, z * (event.deltaY < 0 ? 1.12 : 1 / 1.12))))
    }
    node.addEventListener("wheel", onWheel, { passive: false })
    return () => node.removeEventListener("wheel", onWheel)
  }, [page])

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
        <button type="button" className="px-1" onClick={() => setZoom((z) => Math.max(0.4, z / 1.25))}>-</button>
        <span className="w-12 text-center tabular-nums">{Math.round(zoom * 100)}%</span>
        <button type="button" className="px-1" onClick={() => setZoom((z) => Math.min(6, z * 1.25))}>+</button>
        <button type="button" className="ml-1 px-1 text-ink-soft" onClick={() => { setZoom(1); setOffset({ x: 0, y: 0 }) }}>
          Vừa khung
        </button>
      </div>
      <div
        className="h-full w-full cursor-grab touch-none active:cursor-grabbing"
        ref={surface}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={() => { drag.current = null }}
        data-testid="document-canvas"
      >
        <div
          className="relative mx-auto mt-4 origin-top shadow-md"
          style={{
            width: "min(100%, 900px)",
            aspectRatio: `${page.width} / ${page.height}`,
            transform: `translate(${offset.x}px, ${offset.y}px) scale(${zoom})`,
          }}
        >
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={page.image_url} alt={`Trang ${page.page}`} className="h-full w-full select-none bg-white" draggable={false} />
          {highlights.map((h) => h.bbox && (
            <button
              key={h.target_id}
              type="button"
              data-highlight={h.level}
              title={h.equation_ids.join(", ")}
              onClick={() => onSelect(h)}
              className={`absolute border ${LEVEL_CLASS[h.level]} ${focused.has(h.target_id) ? "ring-2 ring-blue-pencil" : ""}`}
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
