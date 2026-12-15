import type { LineStats } from "@/lib/api"
import type { SegmentKind } from "@/lib/diff"
import { Check, X } from "lucide-react"

import { MARK_LABEL, numberMarkLabel } from "./diff-line"
import { PencilRing } from "./pencil-ring"

export function Verdict({ stats }: { stats: LineStats }) {
  const items: { text: string; tone: "ok" | "bad" | "plain" }[] = []
  if (stats.exact) items.push({ text: "Khớp đáp án", tone: "ok" })
  if (stats.corrupted_clean) items.push({ text: "Làm hỏng dòng đúng", tone: "bad" })
  else if (stats.worse_than_ocr) items.push({ text: "Tệ hơn OCR", tone: "bad" })
  else if (!stats.exact && stats.cer_pred !== null && stats.cer_ocr !== null && stats.cer_pred < stats.cer_ocr) {
    items.push({ text: "Tốt hơn OCR", tone: "plain" })
  }
  if (stats.broken_valid_numbers) items.push({ text: "Làm mất số vốn đúng", tone: "bad" })
  if (stats.numbers_remaining_wrong) items.push({ text: "Còn lỗi số", tone: "bad" })
  else if (stats.numbers_restored) items.push({ text: "Khôi phục tập số", tone: "ok" })
  if (stats.number_set_match && !stats.number_sequence_match) {
    items.push({ text: "Khác thứ tự hoặc số lần lặp", tone: "bad" })
  }
  if (stats.numbers_changed && stats.number_set_match === null) {
    items.push({ text: "Đổi số liệu, cần kiểm tra", tone: "bad" })
  }
  if (!stats.changed) items.push({ text: "Giữ nguyên", tone: "plain" })

  return (
    <ul className="flex flex-col gap-0.5 text-[0.8125rem] leading-snug">
      {items.map((it) => (
        <li
          key={it.text}
          className={
            it.tone === "ok" ? "text-audit" : it.tone === "bad" ? "font-medium text-pencil" : "text-ink-soft"
          }
        >
          {it.tone !== "plain" && (
            <span aria-hidden="true" className="mr-1 inline-block w-3">
              {it.tone === "ok" ? <Check className="size-3" /> : <X className="size-3" />}
            </span>
          )}
          {it.text}
        </li>
      ))}
    </ul>
  )
}

export function Legend({ withTarget }: { withTarget: boolean }) {
  const kinds: SegmentKind[] = withTarget ? ["fix", "bad", "num", "miss", "del-ok", "del-bad"] : ["edit", "num", "del"]
  const sample = (k: SegmentKind) => {
    if (k === "num") return <PencilRing label={numberMarkLabel(withTarget)}>1.205</PencilRing>
    if (k.startsWith("del")) {
      const cls = k === "del-ok" ? "mark-del mark-del-ok" : k === "del-bad" ? "mark-del mark-del-bad" : "mark-del mark-del-none"
      return <del className={cls}>ab</del>
    }
    const cls = k === "fix" ? "mark-fix" : k === "bad" ? "mark-bad" : k === "edit" ? "mark-edit" : "mark-miss"
    return <span className={cls}>abc</span>
  }
  return (
    <dl className="flex flex-wrap gap-x-6 gap-y-2 text-[0.8125rem] text-ink-soft">
      {kinds.map((k) => (
        <div key={k} className="flex items-baseline gap-2">
          <dt className="ledger-line text-ink">{sample(k)}</dt>
          <dd>{k === "num" ? numberMarkLabel(withTarget) : MARK_LABEL[k]}</dd>
        </div>
      ))}
      <div className="flex items-baseline gap-2">
        <dt className="ledger-line text-ink">
          2<span className="mark-letter">O</span>24
        </dt>
        <dd>Chữ cái lẫn trong số</dd>
      </div>
    </dl>
  )
}
