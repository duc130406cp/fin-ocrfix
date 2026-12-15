import type { Decision, EditType, ReviewBatch, ReviewEdit } from "./api"

export const EDIT_TYPES: EditType[] = ["Dấu", "Ký tự", "Số", "Tách-gộp", "Thiếu-thừa", "Thuật ngữ", "Ngữ pháp"]
export type Decisions = Record<string, Decision>

export function isProtected(edit: ReviewEdit): boolean {
  return edit.touches_number || edit.touches_unit || edit.touches_abbreviation || edit.type === "Số" || edit.type === "Ngữ pháp"
}

export function decisionOf(edit: ReviewEdit, decisions: Decisions): Decision | "pending" {
  return decisions[edit.id] ?? (edit.decision === "auto_apply" ? "accept" : edit.decision === "auto_reject" ? "reject" : "pending")
}

export function bulkDecisions(edits: ReviewEdit[], decisions: Decisions, action: "safe" | "reject"): Decisions {
  const next = { ...decisions }
  for (const edit of edits) {
    if (action === "reject") next[edit.id] = "reject"
    else if (!isProtected(edit) && decisionOf(edit, decisions) === "pending") next[edit.id] = "accept"
  }
  return next
}

export function filterEdits(edits: ReviewEdit[], decisions: Decisions, type: EditType | "all", pending: boolean): ReviewEdit[] {
  return edits.filter((edit) => (type === "all" || edit.type === type) && (!pending || decisionOf(edit, decisions) === "pending"))
}

// Python spans count Unicode code points, including characters outside the BMP.
export function rebuildPreview(source: string, edits: ReviewEdit[], decisions: Decisions): string {
  const ids = new Set(edits.map((edit) => edit.id))
  if (Object.entries(decisions).some(([id, value]) => !ids.has(id) || (value !== "accept" && value !== "reject"))) {
    throw new Error("Quyết định hoặc edit_id không hợp lệ")
  }
  const chars = Array.from(source)
  const accepted = edits.filter((edit) => decisionOf(edit, decisions) === "accept")
    .sort((a, b) => a.span.start - b.span.start || a.span.end - b.span.end)
  let position = 0
  let text = ""
  for (const edit of accepted) {
    if (edit.span.start < position) throw new Error("Chỉnh sửa chồng nhau")
    text += chars.slice(position, edit.span.start).join("") + edit.replacement
    position = edit.span.end
  }
  return text + chars.slice(position).join("")
}

export function exportDecisions(edits: ReviewEdit[], decisions: Decisions): Decisions {
  const result: Decisions = {}
  for (const edit of edits) {
    const decision = decisionOf(edit, decisions)
    if (decision !== "pending") result[edit.id] = decision
  }
  return result
}

export function batchKey(batch: ReviewBatch): string {
  return String(batch.index)
}

export function editLine(batch: ReviewBatch, edit: ReviewEdit): number {
  return batch.line_start + Array.from(batch.source).slice(0, edit.span.start).join("").split("\n").length - 1
}
