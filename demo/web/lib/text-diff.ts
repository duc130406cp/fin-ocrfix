const normText = (s: string) => s.normalize("NFC").replace(/\s+/g, " ").trim()

export const textChanged = (before: string, after: string) => !!after && normText(before) !== normText(after)

export interface DiffPart { text: string; kind: "same" | "add" | "del" }

export function diffChars(before: string, after: string): DiffPart[] {
  const a = [...normText(before)]
  const b = [...normText(after)]
  const dp = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0))
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1])
    }
  }
  const parts: DiffPart[] = []
  const push = (text: string, kind: DiffPart["kind"]) => {
    const last = parts[parts.length - 1]
    if (last && last.kind === kind) last.text += text
    else parts.push({ text, kind })
  }
  let i = 0
  let j = 0
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { push(a[i], "same"); i++; j++ }
    else if (dp[i + 1][j] >= dp[i][j + 1]) push(a[i++], "del")
    else push(b[j++], "add")
  }
  while (i < a.length) push(a[i++], "del")
  while (j < b.length) push(b[j++], "add")
  return parts
}
