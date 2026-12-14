import { Button } from "@/components/ui/button"
import type { LineReview, OcrResponse } from "@/lib/api"

interface Props {
  ocr: OcrResponse
  selected: string[]
  activeLineId: string | null
  maxLines: number
  disabled: boolean
  onSelect: (ids: string[]) => void
  onActivate: (id: string) => void
  reviews?: LineReview[]
  sourceLineIds?: string[]
}

export function OcrSource({ ocr, selected, activeLineId, maxLines, disabled, onSelect, onActivate, reviews, sourceLineIds }: Props) {
  return (
    <section aria-labelledby="ocr-title" className="rounded-md border border-rule bg-sheet">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule p-4">
        <div>
          <h2 id="ocr-title" className="font-semibold text-ink">2. OCR thô</h2>
          <p className="mt-1 text-xs text-ink-soft">Đã đọc {ocr.lines} dòng · chọn {selected.length}/{maxLines} dòng để chạy mô hình</p>
          <p className="mt-1 text-xs text-ink-soft">
            {ocr.engine && ocr.engine !== "tesseract"
              ? `Bộ OCR: ${ocr.engine_version ?? ocr.engine}`
              : `Phiên bản Tesseract: ${ocr.tesseract_version ?? "Chưa có"}`}
          </p>
          {ocr.engine_fallback && (
            <p role="status" className="mt-1 text-xs text-ink-soft">Không nạp được bộ OCR đã chọn nên đã dùng Tesseract.</p>
          )}
        </div>
        <div className="flex gap-1">
          <Button size="xs" variant="ghost" disabled={disabled} onClick={() => onSelect(ocr.line_boxes.slice(0, maxLines).map((line) => line.id))}>
            {ocr.lines <= maxLines ? "Chọn toàn trang" : `Chọn ${maxLines} dòng đầu`}
          </Button>
          <Button size="xs" variant="ghost" disabled={disabled || !selected.length} onClick={() => onSelect([])}>Bỏ chọn</Button>
        </div>
      </div>
      <div aria-label="Văn bản OCR" className="max-h-80 overflow-y-auto">
        {ocr.line_boxes.map((line, index) => {
          const review = reviews?.[sourceLineIds?.indexOf(line.id) ?? -1] ?? line
          return (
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
              <span className="ledger-line text-sm" translate="no">{line.words?.length ? line.words.map((word, wordIndex) => {
                const known = word.conf !== null && word.conf >= 0
                const low = known && word.conf! < 60
                const label = `Độ tin cậy OCR: ${known ? `${word.conf!.toLocaleString("vi-VN", { maximumFractionDigits: 1 })}%` : "chưa có"}`
                return <span key={wordIndex}>{wordIndex > 0 && " "}<span title={label} aria-label={`${word.text}, ${label}`}
                  className={low ? "rounded-sm bg-blue-pencil/10 underline decoration-dotted underline-offset-4" : undefined}>{word.text}</span></span>
              }) : line.text}</span>
              {review.bypass && <span className="mt-1 block text-xs text-ink-soft">Bỏ qua bộ sửa: {review.bypass_reasons?.map((reason) => reason === "short_line" ? "dưới 5 từ" : reason === "number_only" ? "ô chỉ có số" : reason).join(", ")}{review.needs_review && " · Chờ duyệt OCR"}</span>}
            </button>
          </div>
        )})}
        {!ocr.lines && <p className="p-4 text-sm text-ink-soft">Không đọc được chữ. Thử chọn vùng khác hoặc ảnh rõ hơn.</p>}
      </div>
      <p className="border-t border-rule p-3 text-xs leading-relaxed text-ink-soft">
        OCR thô được giữ nguyên. Từ có độ tin cậy dưới 60% được gạch chấm; trỏ vào từng từ để xem điểm. Bấm một dòng để xem vị trí trên tài liệu.
      </p>
    </section>
  )
}
