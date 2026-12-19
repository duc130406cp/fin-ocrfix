export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message)
  }
}

export async function downloadFile(path: string, fallbackName: string): Promise<void> {
  let response: Response
  try {
    response = await fetch(path, { cache: "no-store" })
  } catch {
    throw new ApiError("Không kết nối được máy chủ để tải tệp.", 0)
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(detailOf(body, `Không tải được tệp (${response.status}).`), response.status)
  }
  const blob = await response.blob()
  const filename = response.headers.get("content-disposition")?.match(/filename="([^"]+)"/)?.[1] ?? fallbackName
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement("a")
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function detailOf(body: unknown, fallback: string): string {
  const detail = (body as { detail?: unknown })?.detail
  if (typeof detail === "string") return detail
  if (Array.isArray(detail) && detail.length) {
    return detail.map((d: { msg?: string }) => d.msg).filter(Boolean).join("; ")
  }
  return fallback
}
