import { diffSegments, splitDisplay, type Segment, type SegmentKind } from "@/lib/diff"

import { PencilRing } from "./pencil-ring"

export const MARK_LABEL: Record<SegmentKind, string> = {
  same: "Giữ nguyên",
  fix: "Sửa đúng",
  bad: "Sửa sai",
  num: "Con số bị đổi sai",
  edit: "Mô hình đã đổi",
  miss: "Lỗi còn sót",
  "del-ok": "Xoá đúng",
  "del-bad": "Xoá sai",
  del: "Mô hình đã xoá",
}

export const numberMarkLabel = (withTarget: boolean) => withTarget ? MARK_LABEL.num : "Số đã đổi, cần kiểm tra"

const INS_CLASS: Partial<Record<SegmentKind, string>> = {
  fix: "mark-fix",
  bad: "mark-bad",
  edit: "mark-edit",
}

export const DEL_CLASS: Partial<Record<SegmentKind, string>> = {
  "del-ok": "mark-del mark-del-ok",
  "del-bad": "mark-del mark-del-bad",
  del: "mark-del mark-del-none",
}

/**
 * Văn bản thường, tô riêng chữ cái nằm lẫn trong con số (O trong 2O24, l trong l5%)
 * và hiện ký tự vô hình (khoảng trắng rộng 0, gạch nối mềm…) thành mã Unicode.
 */
export function Confusables({ text }: { text: string }) {
  return (
    <>
      {splitDisplay(text).map((p, i) =>
        p.kind === "confusable" ? (
          <span key={i} className="mark-letter" title="Chữ cái nằm lẫn trong con số">
            {p.text}
          </span>
        ) : p.kind === "invisible" ? (
          <span key={i} className="mark-invisible" title={`Ký tự vô hình ${p.text}`}>
            {p.text}
          </span>
        ) : (
          p.text
        ),
      )}
    </>
  )
}

function Mark({ seg }: { seg: Segment }) {
  const label = MARK_LABEL[seg.kind]
  if (seg.kind === "same" || seg.kind === "num") return <Confusables text={seg.text} />
  if (seg.kind === "miss") {
    return (
      <span className="mark-miss" title={label}>
        <Confusables text={seg.text} />
      </span>
    )
  }
  if (DEL_CLASS[seg.kind]) {
    return (
      <del className={DEL_CLASS[seg.kind]} title={label}>
        <Confusables text={seg.text} />
      </del>
    )
  }
  return (
    <ins className={INS_CLASS[seg.kind]} title={label}>
      <Confusables text={seg.text} />
    </ins>
  )
}

/** Một dòng bản sửa, tô theo ký hiệu soát bản; mỗi con số sai được khoanh trong một vòng. */
export function DiffLine({
  source,
  prediction,
  target,
}: {
  source: string
  prediction: string
  target?: string | null
}) {
  const segments = diffSegments(source, prediction, target)

  // Gom các đoạn liền nhau cùng `ring` thành một nhóm để khoanh chung.
  const groups: { ring?: number; segs: Segment[] }[] = []
  for (const seg of segments) {
    const last = groups[groups.length - 1]
    if (seg.ring !== undefined && last?.ring === seg.ring) last.segs.push(seg)
    else groups.push({ ring: seg.ring, segs: [seg] })
  }

  return (
    <span className="ledger-line" translate="no">
      {groups.map((g, gi) =>
        g.ring !== undefined ? (
          <PencilRing key={gi} label={numberMarkLabel(target != null)}>
            {g.segs.map((s, si) => (
              <Mark key={si} seg={s} />
            ))}
          </PencilRing>
        ) : (
          g.segs.map((s, si) => <Mark key={`${gi}-${si}`} seg={s} />)
        ),
      )}
    </span>
  )
}
