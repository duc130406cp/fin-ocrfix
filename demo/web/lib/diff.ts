import { diffChars } from "diff"

/** Phân loại đoạn giữ nguyên, sửa, xóa và số sai khi đối chiếu OCR với bản sửa và đáp án. */
export type SegmentKind = "same" | "fix" | "bad" | "num" | "edit" | "miss" | "del-ok" | "del-bad" | "del"

export interface Segment {
  text: string
  kind: SegmentKind
  /** Các đoạn cùng `ring` thuộc một con số sai, được khoanh chung một vòng. */
  ring?: number
}

/** Cùng regex với NUMBER_RE trong src/metrics.py để demo và metric hiểu "con số" giống nhau. */
export const NUMBER_RE = /\d+(?:[.,]\d+)*%?/g

export function normalizeText(text: string): string {
  return text.normalize("NFC").replace(/\s+/g, " ").trim()
}

export function extractNumbers(text: string): string[] {
  return normalizeText(text).match(NUMBER_RE) ?? []
}

interface Part {
  value: string
  added?: boolean
  removed?: boolean
}

/** Gộp vùng thay đổi qua các đoạn chung ngắn, giữ riêng đoạn toàn chữ số. */
export function coalesceChanges(parts: Part[]): Part[] {
  const isChange = (p?: Part) => Boolean(p && (p.added || p.removed))
  const expanded: Part[] = []
  parts.forEach((p, idx) => {
    if (!isChange(p)) {
      const small = p.value.trim() === "" || (p.value.length <= 2 && !/^\d+$/.test(p.value))
      if (small && isChange(expanded[expanded.length - 1]) && isChange(parts[idx + 1])) {
        expanded.push({ value: p.value, removed: true }, { value: p.value, added: true })
        return
      }
    }
    expanded.push(p)
  })

  const out: Part[] = []
  let removed = ""
  let added = ""
  const flush = () => {
    if (removed) out.push({ value: removed, removed: true })
    if (added) out.push({ value: added, added: true })
    removed = added = ""
  }
  for (const p of expanded) {
    if (p.removed) removed += p.value
    else if (p.added) added += p.value
    else {
      flush()
      out.push({ value: p.value })
    }
  }
  flush()
  return out
}

/** mask[i] = true nếu ký tự a[i] nằm trong phần chung khi căn a với b. */
function commonMask(a: string, b: string): boolean[] {
  const mask = new Array<boolean>(a.length).fill(false)
  let i = 0
  for (const part of diffChars(a, b)) {
    const n = part.value.length
    if (part.added) continue
    if (!part.removed) mask.fill(true, i, i + n)
    i += n
  }
  return mask
}

/** Chia bản sửa thành các đoạn để tô màu, xét đúng sai theo cả token số. */
export function diffSegments(source: string, prediction: string, target?: string | null): Segment[] {
  const src = normalizeText(source)
  const pred = normalizeText(prediction)
  const tgt = target ? normalizeText(target) : null

  const predOk = tgt !== null ? commonMask(pred, tgt) : null
  const srcKept = tgt !== null ? commonMask(src, tgt) : null

  const parts = coalesceChanges(diffChars(src, pred))

  // Đánh dấu các con số do mô hình tạo ra mà sai.
  const countOf = (nums: string[]) => {
    const m = new Map<string, number>()
    for (const n of nums) m.set(n, (m.get(n) ?? 0) + 1)
    return m
  }
  const take = (m: Map<string, number>, key: string) => {
    const left = m.get(key) ?? 0
    if (left > 0) m.set(key, left - 1)
    return left > 0
  }
  const inTarget = countOf(tgt !== null ? extractNumbers(tgt) : [])
  const inSource = countOf(extractNumbers(src))
  // ringOf[j] = số thứ tự con số sai chứa ký tự j của bản sửa (-1 nếu không thuộc con số sai).
  const ringOf = new Array<number>(pred.length).fill(-1)
  let ringCount = 0
  for (const m of pred.matchAll(NUMBER_RE)) {
    const ok = (tgt !== null && take(inTarget, m[0])) || take(inSource, m[0])
    if (!ok) {
      const start = m.index ?? 0
      ringOf.fill(ringCount++, start, start + m[0].length)
    }
  }
  const badNumber = ringOf.map((r) => r >= 0)

  const raw: Segment[] = []
  let i = 0 // vị trí trong src
  let j = 0 // vị trí trong pred
  for (const p of parts) {
    const n = p.value.length
    if (p.removed) {
      const kind: SegmentKind =
        srcKept === null ? "del" : srcKept.slice(i, i + n).some(Boolean) ? "del-bad" : "del-ok"
      // Ký tự bị xoá nằm giữa một con số sai -> khoanh chung vòng với con số đó.
      const inside = j > 0 && j < pred.length && ringOf[j - 1] >= 0 && ringOf[j - 1] === ringOf[j]
      raw.push(inside ? { text: p.value, kind, ring: ringOf[j] } : { text: p.value, kind })
      i += n
      continue
    }
    for (let k = 0; k < n; k++, j++) {
      let kind: SegmentKind
      if (badNumber[j]) kind = "num"
      else if (predOk === null) kind = p.added ? "edit" : "same"
      else if (p.added) kind = predOk[j] ? "fix" : "bad"
      else kind = predOk[j] ? "same" : "miss"
      raw.push(kind === "num" ? { text: pred[j], kind, ring: ringOf[j] } : { text: pred[j], kind })
    }
    if (!p.added) i += n
  }

  // Gộp các ký tự liền nhau cùng loại (đoạn xoá giữ riêng để hiển thị đúng vị trí).
  const merged: Segment[] = []
  for (const seg of raw) {
    const last = merged[merged.length - 1]
    if (last && last.kind === seg.kind && last.ring === seg.ring && !seg.kind.startsWith("del")) last.text += seg.text
    else merged.push({ ...seg })
  }
  return merged
}

/** Tìm chữ cái dễ bị OCR nhầm với chữ số khi nằm trong token số. */
const CONFUSABLE = new Set("OoQDlIi|ZzSsBGbgq")
const isDigit = (c: string | undefined) => c !== undefined && c >= "0" && c <= "9"

export function splitConfusables(text: string): { text: string; confusable: boolean }[] {
  const out: { text: string; confusable: boolean }[] = []
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    const confusable = CONFUSABLE.has(ch) && (isDigit(text[i - 1]) || isDigit(text[i + 1]))
    const last = out[out.length - 1]
    if (last && last.confusable === confusable) last.text += ch
    else out.push({ text: ch, confusable })
  }
  return out
}

/** Nhận diện ký tự vô hình để hiển thị bằng mã Unicode. */
const INVISIBLE_RE = /[\u00AD\u180E\u200B-\u200F\u202A-\u202E\u2060-\u2064\uFEFF]/

/** Đếm và xoá ký tự vô hình trong văn bản nhập (dùng cho ô nhập liệu). */
export function countInvisible(text: string): number {
  return text.match(new RegExp(INVISIBLE_RE.source, "g"))?.length ?? 0
}
export function stripInvisible(text: string): string {
  return text.replace(new RegExp(INVISIBLE_RE.source, "g"), "")
}

export type DisplayPart = { text: string; kind: "plain" | "confusable" | "invisible" }

export function splitDisplay(text: string): DisplayPart[] {
  const out: DisplayPart[] = []
  // Dấu thanh đứng đầu đoạn (không có chữ cái gốc) -> gắn lên vòng tròn chấm để nhìn thấy được.
  const shown = /^\p{M}/u.test(text) ? "\u25CC" + text : text
  for (let i = 0; i < shown.length; i++) {
    const ch = shown[i]
    let part: DisplayPart
    if (INVISIBLE_RE.test(ch)) {
      const code = ch.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0")
      part = { text: `U+${code}`, kind: "invisible" }
      out.push(part)
      continue
    }
    const confusable = CONFUSABLE.has(ch) && (isDigit(shown[i - 1]) || isDigit(shown[i + 1]))
    const kind = confusable ? "confusable" : "plain"
    const last = out[out.length - 1]
    if (last && last.kind === kind) last.text += ch
    else out.push({ text: ch, kind })
  }
  return out
}

/** Ghép lại phần không bị xoá: phải đúng bằng bản sửa (dùng cho test). */
export function visibleText(segments: Segment[]): string {
  return segments
    .filter((s) => !s.kind.startsWith("del"))
    .map((s) => s.text)
    .join("")
}
