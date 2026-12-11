import type { CorrectResponse, LineStats } from "@/lib/api"
import type { SegmentKind } from "@/lib/diff"

import { Confusables, DiffLine, MARK_LABEL } from "./diff-line"
import { PencilRing } from "./pencil-ring"

function Verdict({ stats }: { stats: LineStats }) {
  const items: { text: string; tone: "ok" | "bad" | "plain" }[] = []
  if (stats.exact) items.push({ text: "khớp đáp án", tone: "ok" })
  if (stats.corrupted_clean) items.push({ text: "làm hỏng dòng đúng", tone: "bad" })
  else if (stats.worse_than_ocr) items.push({ text: "tệ hơn OCR", tone: "bad" })
  else if (!stats.exact && stats.cer_pred !== null && stats.cer_ocr !== null && stats.cer_pred < stats.cer_ocr) {
    items.push({ text: "tốt hơn OCR", tone: "plain" })
  }
  if (stats.numbers_wrong) items.push({ text: "làm sai số liệu", tone: "bad" })
  else if (stats.numbers_fixed) items.push({ text: "sửa đúng số liệu", tone: "ok" })
  else if (stats.numbers_changed && stats.numbers_wrong === null) {
    // Không có đáp án: chưa biết đúng sai, nhưng đổi số trong báo cáo tài chính cần được kiểm.
    items.push({ text: "đổi số liệu, cần kiểm", tone: "bad" })
  }
  if (!stats.changed) items.push({ text: "giữ nguyên", tone: "plain" })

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
              {it.tone === "ok" ? "✓" : "✗"}
            </span>
          )}
          {it.text}
        </li>
      ))}
    </ul>
  )
}

function Legend({ withTarget }: { withTarget: boolean }) {
  const kinds: SegmentKind[] = withTarget ? ["fix", "bad", "num", "miss", "del-ok", "del-bad"] : ["edit", "num", "del"]
  const sample = (k: SegmentKind) => {
    if (k === "num") return <PencilRing label={MARK_LABEL[k]}>1.205</PencilRing>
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
          <dd>{MARK_LABEL[k]}</dd>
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

/** Bản soát: mỗi dòng OCR kèm đáp án và bản sửa đã tô của từng mô hình. */
export function ProofSheet({ data }: { data: CorrectResponse }) {
  const hasTarget = Boolean(data.targets)
  return (
    <div className="flex flex-col gap-8">
      <Legend withTarget={hasTarget} />
      {data.lines.map((line, i) => {
        const target = data.targets?.[i] ?? null
        return (
          <section key={i} aria-labelledby={`dong-${i + 1}`} className="scroll-mt-6">
            <h3 id={`dong-${i + 1}`} className="mb-2 text-sm font-semibold text-ink">
              Dòng {i + 1}
            </h3>
            <table className="proof-table w-full border-collapse text-left">
              <tbody>
                <tr className="border-t border-rule">
                  <th scope="row" className="w-44 py-2 pr-4 align-top text-[0.8125rem] font-medium text-ink-soft">
                    OCR
                  </th>
                  <td className="py-2 align-top">
                    <span className="ledger-line" translate="no">
                      <Confusables text={line} />
                    </span>
                  </td>
                  <td className="w-44" />
                </tr>
                {target !== null && (
                  <tr className="border-t border-rule">
                    <th scope="row" className="py-2 pr-4 align-top text-[0.8125rem] font-medium text-ink-soft">
                      Đáp án
                    </th>
                    <td className="py-2 align-top text-ink-soft">
                      <span className="ledger-line" translate="no">
                        <Confusables text={target} />
                      </span>
                    </td>
                    <td />
                  </tr>
                )}
                {data.results.map((r) => (
                  <tr key={r.model} className="border-t border-rule">
                    <th scope="row" className="py-2 pr-4 align-top text-[0.8125rem] font-semibold text-ink">
                      <span className="break-words" translate="no">
                        {r.name}
                      </span>
                    </th>
                    {r.error || !r.predictions || !r.stats ? (
                      <td colSpan={2} className="py-2 align-top text-sm text-pencil">
                        {r.error ?? "Không có kết quả."}
                      </td>
                    ) : (
                      <>
                        <td className="min-w-0 py-2 align-top">
                          <DiffLine source={line} prediction={r.predictions[i]} target={target} />
                        </td>
                        <td className="py-2 pl-4 align-top">
                          <Verdict stats={r.stats[i]} />
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )
      })}
    </div>
  )
}
