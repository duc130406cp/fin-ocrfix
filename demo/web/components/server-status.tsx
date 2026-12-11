import type { HealthResponse } from "@/lib/api"

/** Một dòng trạng thái máy chủ mô hình, đặt ở đầu trang. */
export function ServerStatus({ health, error }: { health: HealthResponse | null; error: string | null }) {
  let dot = "bg-ink-soft/40"
  let text = "Đang kiểm tra máy chủ mô hình…"
  if (error) {
    dot = "bg-pencil"
    text = error
  } else if (health) {
    dot = health.busy ? "bg-blue-pencil" : "bg-audit"
    const where = health.gpu ? `trên ${health.gpu}` : "trên CPU (sẽ chậm)"
    text = health.busy ? `Máy chủ mô hình đang chạy một yêu cầu ${where}` : `Máy chủ mô hình sẵn sàng ${where}`
  }
  return (
    <p role="status" aria-live="polite" className="flex items-start gap-2 text-[0.8125rem] text-ink-soft">
      <span aria-hidden="true" className={`mt-1.5 inline-block size-2 shrink-0 rounded-full ${dot}`} />
      <span className="min-w-0 break-words">{text}</span>
    </p>
  )
}
