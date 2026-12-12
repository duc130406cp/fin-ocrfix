import { Button } from "@/components/ui/button"
import type { OcrResponse } from "@/lib/api"

interface Props {
  ocr: OcrResponse
  selected: string[]
  activeLineId: string | null
  maxLines: number
  disabled: boolean
  onSelect: (ids: string[]) => void
  onActivate: (id: string) => void
}

export function OcrSource({ ocr, selected, activeLineId, maxLines, disabled, onSelect, onActivate }: Props) {
  return (
    <section aria-labelledby="ocr-title" className="rounded-md border border-rule bg-sheet">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule p-4">
        <div>
          <h2 id="ocr-title" className="font-semibold text-ink">2. OCR thô</h2>
          <p className="mt-1 text-xs text-ink-soft">Đã đọc {ocr.lines} dòng · chọn {selected.length}/{maxLines} dòng để chạy mô hình</p>
        </div>
        <div className="flex gap-1">
          <Button size="xs" variant="ghost" disabled={disabled} onClick={() => onSelect(ocr.line_boxes.slice(0, maxLines).map((line) => line.id))}>
            Chọn {Math.min(ocr.lines, maxLines)} dòng đầu
          </Button>
          <Button size="xs" variant="ghost" disabled={disabled || !selected.length} onClick={() => onSelect([])}>Bỏ chọn</Button>
        </div>
      </div>
      <div aria-label="Văn bản OCR" className="max-h-80 overflow-y-auto">
        {ocr.line_boxes.map((line, index) => (
          <div key={line.id} data-line-id={line.id} className={`flex gap-3 border-b border-rule/60 px-4 py-3 last:border-0 ${line.id === activeLineId ? "bg-blue-pencil/10" : ""}`}>
            <input type="checkbox" aria-label={`Dùng dòng ${index + 1} để sửa`} checked={selected.includes(line.id)}
              disabled={disabled || (!selected.includes(line.id) && selected.length >= maxLines)} className="mt-1 accent-[var(--ink)]"
              onChange={(event) => {
                onSelect(event.target.checked ? [...selected, line.id] : selected.filter((id) => id !== line.id))
                onActivate(line.id)
              }} />
            <button type="button" aria-label={`Xem dòng ${index + 1} trên tài liệu`} aria-pressed={line.id === activeLineId}
              onClick={() => onActivate(line.id)} className="min-w-0 flex-1 rounded-sm text-left focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none">
              <span className="mr-2 text-xs tabular-nums text-ink-soft">{index + 1}</span>
              <span className="ledger-line text-sm" translate="no">{line.text}</span>
            </button>
          </div>
        ))}
        {!ocr.lines && <p className="p-4 text-sm text-ink-soft">Không đọc được chữ. Thử chọn vùng khác hoặc ảnh rõ hơn.</p>}
      </div>
      <p className="border-t border-rule p-3 text-xs leading-relaxed text-ink-soft">
        OCR thô được giữ nguyên. Bấm một dòng để xem vị trí trên tài liệu; ô chọn quyết định những dòng đưa vào mô hình.
      </p>
    </section>
  )
}
