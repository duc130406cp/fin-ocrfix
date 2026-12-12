import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import type { CorrectResponse } from "@/lib/api"

const seconds = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 1 })

/** Tổng hợp theo mô hình. Số liệu lấy từ metric của R5 (src/metrics.py) qua API. */
export function SummaryTable({ data }: { data: CorrectResponse }) {
  const n = data.lines.length
  const hasTarget = Boolean(data.targets)
  return (
    <Table className="tabular-nums">
      <TableHeader>
        <TableRow className="border-rule">
          <TableHead className="text-ink-soft">Mô hình</TableHead>
          <TableHead className="text-right text-ink-soft">Dòng bị đổi</TableHead>
          <TableHead className="text-right text-ink-soft">{hasTarget ? "Mất số vốn đúng" : "Đổi số liệu"}</TableHead>
          {hasTarget && (
            <>
              <TableHead className="text-right text-ink-soft">Khớp đáp án</TableHead>
              <TableHead className="text-right text-ink-soft">Tệ hơn OCR</TableHead>
            </>
          )}
          <TableHead className="text-right text-ink-soft">Tổng thời gian</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {data.results.map((r) => {
          const s = r.stats ?? []
          const count = (f: (x: (typeof s)[number]) => boolean | null) => s.filter((x) => f(x)).length
          const numbers = count((x) => (hasTarget ? x.broken_valid_numbers : x.numbers_changed))
          const worse = count((x) => x.worse_than_ocr)
          return (
            <TableRow key={r.model} className="border-rule">
              <TableCell className="font-medium whitespace-normal" translate="no">
                {r.name}
              </TableCell>
              {r.error ? (
                <TableCell colSpan={hasTarget ? 4 : 2} className="text-right text-pencil">
                  lỗi
                </TableCell>
              ) : (
                <>
                  <TableCell className="text-right">
                    {count((x) => x.changed)}/{n}
                  </TableCell>
                  <TableCell className={`text-right ${numbers ? "font-semibold text-pencil" : ""}`}>
                    {numbers}/{n}
                  </TableCell>
                  {hasTarget && (
                    <>
                      <TableCell className="text-right">
                        {count((x) => x.exact)}/{n}
                      </TableCell>
                      <TableCell className={`text-right ${worse ? "font-semibold text-pencil" : ""}`}>
                        {worse}/{n}
                      </TableCell>
                    </>
                  )}
                </>
              )}
              <TableCell className="text-right text-ink-soft">
                {data.mode === "replay" || r.policy ? "—" : `${seconds.format(r.seconds)} s`}
                {data.mode !== "replay" && Boolean(r.load_seconds) && (
                  <span className="block text-xs">nạp {seconds.format(r.load_seconds ?? 0)} s</span>
                )}
              </TableCell>
            </TableRow>
          )
        })}
      </TableBody>
    </Table>
  )
}
