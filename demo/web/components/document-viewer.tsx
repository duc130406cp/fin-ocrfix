"use client"

import Image from "next/image"
import { useEffect, useRef, useState, type PointerEvent } from "react"

import { Button } from "@/components/ui/button"
import type { BoundingBox, DocumentPage, OcrLine } from "@/lib/api"
import { boxStyle, regionFromPoints, relativePoint, type Point } from "@/lib/document"

interface Props {
  document: DocumentPage | null
  lines: OcrLine[]
  region: BoundingBox | null
  activeLineId: string | null
  busy: boolean
  loading: boolean
  ocrBusy: boolean
  canOcr: boolean
  onFile: (file: File) => void
  onPage: (page: number) => void
  onRegion: (region: BoundingBox | null) => void
  onLine: (id: string) => void
  onOcr: () => void
}

export function DocumentViewer(props: Props) {
  const { document, lines, region, activeLineId, busy } = props
  const [zoom, setZoom] = useState(1)
  const [selecting, setSelecting] = useState(false)
  const [drag, setDrag] = useState<{ start: Point; end: Point } | null>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const activeBox = useRef<HTMLButtonElement>(null)

  useEffect(() => {
    const container = viewport.current
    const box = activeBox.current
    if (!container || !box) return
    const containerRect = container.getBoundingClientRect()
    const boxRect = box.getBoundingClientRect()
    container.scrollTo({
      top: container.scrollTop + boxRect.top - containerRect.top - container.clientHeight / 2 + boxRect.height / 2,
      left: container.scrollLeft + boxRect.left - containerRect.left - container.clientWidth / 2 + boxRect.width / 2,
      behavior: "smooth",
    })
  }, [activeLineId, zoom])

  const point = (event: PointerEvent<HTMLDivElement>) =>
    relativePoint(event.clientX, event.clientY, event.currentTarget.getBoundingClientRect())
  const draft = drag ? regionFromPoints(drag.start, drag.end) : null

  return (
    <section aria-labelledby="source-title" className="min-w-0 rounded-md border border-rule bg-sheet lg:sticky lg:top-4 lg:self-start">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule p-4">
        <div>
          <h2 id="source-title" className="font-semibold text-ink">1. Tài liệu gốc</h2>
          <p className="mt-1 text-xs text-ink-soft">Ảnh hoặc PDF · chọn trang và vùng văn bản để đọc</p>
        </div>
        <label className={`rounded-sm border border-input px-3 py-2 text-sm ${busy ? "opacity-50" : "cursor-pointer hover:bg-secondary"}`}>
          {props.loading ? "Đang mở…" : document ? "Đổi tài liệu" : "Tải ảnh / PDF"}
          <input type="file" aria-label="Tải ảnh hoặc PDF" className="sr-only" disabled={busy}
            accept="application/pdf,image/png,image/jpeg,image/webp,image/tiff"
            onChange={(event) => {
              const file = event.target.files?.[0]
              if (file) props.onFile(file)
              event.target.value = ""
            }} />
        </label>
      </div>
      {document ? (
        <>
          <div className="flex flex-wrap items-center gap-2 border-b border-rule p-3 text-xs">
            {document.page_count > 1 && (
              <>
                <Button size="xs" variant="outline" aria-label="Trang trước" disabled={busy || document.page === 1}
                  onClick={() => props.onPage(document.page - 1)}>‹</Button>
                <select aria-label="Trang tài liệu" value={document.page} disabled={busy}
                  className="rounded-sm border border-input bg-sheet px-2 py-1"
                  onChange={(event) => props.onPage(Number(event.target.value))}>
                  {Array.from({ length: document.page_count }, (_, index) => (
                    <option key={index + 1} value={index + 1}>Trang {index + 1} / {document.page_count}</option>
                  ))}
                </select>
                <Button size="xs" variant="outline" aria-label="Trang sau" disabled={busy || document.page === document.page_count}
                  onClick={() => props.onPage(document.page + 1)}>›</Button>
              </>
            )}
            <Button size="xs" variant="outline" aria-label="Thu nhỏ" disabled={zoom <= 0.5}
              onClick={() => setZoom((value) => Math.max(0.5, value - 0.25))}>−</Button>
            <span className="min-w-10 text-center tabular-nums">{Math.round(zoom * 100)}%</span>
            <Button size="xs" variant="outline" aria-label="Phóng to" disabled={zoom >= 3}
              onClick={() => setZoom((value) => Math.min(3, value + 0.25))}>+</Button>
            <Button size="xs" variant="ghost" onClick={() => setZoom(1)}>Vừa khung</Button>
            <Button size="xs" variant={selecting ? "default" : "outline"} aria-pressed={selecting} disabled={busy}
              onClick={() => { setSelecting(!selecting); setDrag(null) }}>Khoanh vùng</Button>
            <Button size="xs" variant="ghost" disabled={busy || !region} onClick={() => props.onRegion(null)}>Dùng toàn trang</Button>
          </div>
          <div ref={viewport} data-testid="document-viewport" className="max-h-[70vh] min-h-64 overflow-auto bg-secondary p-2 sm:min-h-96">
            <div className="relative mx-auto" data-testid="document-canvas"
              style={{ width: `${zoom * 100}%`, touchAction: selecting ? "none" : "auto", cursor: selecting ? "crosshair" : "auto" }}
              onPointerDown={(event) => {
                if (!selecting || busy) return
                event.preventDefault()
                event.currentTarget.setPointerCapture(event.pointerId)
                const start = point(event)
                setDrag({ start, end: start })
              }}
              onPointerMove={(event) => { if (drag) setDrag({ start: drag.start, end: point(event) }) }}
              onPointerCancel={() => setDrag(null)}
              onPointerUp={(event) => {
                if (!drag) return
                const next = regionFromPoints(drag.start, point(event))
                setDrag(null)
                if (next) { props.onRegion(next); setSelecting(false) }
              }}>
              <Image src={document.image_url} alt={`Tài liệu gốc: ${document.name}, trang ${document.page}`}
                width={document.width} height={document.height} unoptimized draggable={false}
                className="block h-auto w-full select-none" />
              {lines.map((line, index) => (
                <button key={line.id} type="button" tabIndex={-1}
                  ref={line.id === activeLineId ? activeBox : undefined}
                  aria-label={`Vị trí dòng ${index + 1}`} aria-pressed={line.id === activeLineId}
                  data-testid={`line-box-${line.id}`} data-active={line.id === activeLineId}
                  className={`absolute rounded-[2px] border transition-colors ${line.id === activeLineId ? "border-blue-pencil bg-blue-pencil/15 ring-1 ring-blue-pencil" : "border-transparent hover:border-blue-pencil hover:bg-blue-pencil/10"}`}
                  style={{ ...boxStyle(line.bbox, document.width, document.height), pointerEvents: selecting ? "none" : "auto" }}
                  onClick={() => props.onLine(line.id)} title={line.text} />
              ))}
              {(draft ?? region) && <div data-testid="document-region" className="pointer-events-none absolute border-2 border-dashed border-blue-pencil bg-blue-pencil/5"
                style={boxStyle((draft ?? region)!)} />}
            </div>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-rule p-4">
            <p className="min-w-0 max-w-full break-words text-xs text-ink-soft">
              {document.name} · {document.kind === "pdf" ? `PDF, trang ${document.page}` : "Ảnh"}
              <span className="mt-1 block">{selecting ? "Kéo trên ảnh để chọn một đoạn văn bản." : region ? "OCR sẽ chỉ đọc vùng đã khoanh." : "OCR sẽ đọc toàn trang. Có thể khoanh một đoạn để đối chiếu dễ hơn."}</span>
            </p>
            <Button type="button" disabled={busy || !props.canOcr} onClick={props.onOcr}>
              {props.ocrBusy ? "Đang OCR…" : "Chạy OCR"}
            </Button>
          </div>
        </>
      ) : (
        <div className="flex min-h-72 flex-col items-center justify-center gap-4 p-8 text-center sm:min-h-[440px]">
          <div className="flex h-20 w-16 items-center justify-center rounded-sm border-2 border-rule text-2xl text-ink-soft" aria-hidden="true">Aa</div>
          <p className="max-w-72 text-sm leading-relaxed text-ink-soft">
            Tải ảnh đoạn báo cáo hoặc PDF. Trang gốc sẽ nằm ở đây để đối chiếu từng dòng với OCR và bản sửa.
          </p>
          <p className="text-xs text-ink-soft">Ảnh tối đa 8 MB · PDF tối đa 100 MB, 500 trang</p>
        </div>
      )}
    </section>
  )
}
