/**
 * Proxy /api/* -> máy chủ mô hình Python (demo/api/app.py).
 *
 * Dùng route handler thay cho rewrites để tự đặt thời gian chờ dài (lần đầu nạp model có thể
 * mất vài phút) và trả lỗi dễ hiểu khi máy chủ Python chưa chạy.
 */
const API_URL = (process.env.DEMO_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "")
const TIMEOUT_MS = Number(process.env.DEMO_API_TIMEOUT_MS ?? 10 * 60 * 1000)

const ALLOWED = new Set(["health", "models", "examples", "correct", "ocr", "document"])

function jsonError(status: number, detail: string) {
  return Response.json({ detail }, { status })
}

async function forward(request: Request, path: string[]) {
  if (path.length !== 1 || !ALLOWED.has(path[0])) {
    return jsonError(404, "Không có endpoint này.")
  }

  const headers = new Headers()
  const contentType = request.headers.get("content-type")
  if (contentType) headers.set("content-type", contentType)

  const init: RequestInit = {
    method: request.method,
    headers,
    signal: AbortSignal.timeout(TIMEOUT_MS),
    cache: "no-store",
  }
  if (request.method !== "GET" && request.method !== "HEAD") {
    init.body = await request.arrayBuffer()
  }

  try {
    const upstream = await fetch(`${API_URL}/api/${path[0]}`, init)
    const body = await upstream.arrayBuffer()
    return new Response(body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    })
  } catch (error) {
    const name = (error as Error)?.name
    if (name === "TimeoutError" || name === "AbortError") {
      return jsonError(
        504,
        "Máy chủ mô hình phản hồi quá lâu. Lần đầu chạy một mô hình có thể đang tải checkpoint; xem cửa sổ API rồi thử lại.",
      )
    }
    return jsonError(
      503,
      `Chưa kết nối được máy chủ mô hình ở ${API_URL}. Chạy "python demo/api/app.py" trong thư mục gốc repo rồi thử lại.`,
    )
  }
}

export async function GET(request: Request, ctx: RouteContext<"/api/[...path]">) {
  const { path } = await ctx.params
  return forward(request, path)
}

export async function POST(request: Request, ctx: RouteContext<"/api/[...path]">) {
  const { path } = await ctx.params
  return forward(request, path)
}
