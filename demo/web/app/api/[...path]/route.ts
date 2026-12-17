/** Chuyển tiếp /api/* tới máy chủ Python; body và response được stream, không đệm toàn bộ vào RAM. */
const API_URL = (process.env.DEMO_API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "")
const TIMEOUT_MS = Number(process.env.DEMO_API_TIMEOUT_MS ?? 10 * 60 * 1000)

const ALLOWED = new Set(["health", "models", "examples", "correct", "export", "ocr", "document"])
const SEGMENT = /^[A-Za-z0-9_.-]+$/

function jsonError(status: number, detail: string) {
  return Response.json({ detail }, { status })
}

async function forward(request: Request, path: string[]) {
  const nested = path[0] === "document" && path.length <= 5
  if (!ALLOWED.has(path[0]) || (path.length > 1 && !nested) || !path.every((p) => SEGMENT.test(p))) {
    return jsonError(404, "Không có endpoint này.")
  }

  const headers = new Headers()
  for (const name of ["content-type", "content-length"]) {
    const value = request.headers.get(name)
    if (value) headers.set(name, value)
  }

  const init: RequestInit & { duplex?: "half" } = {
    method: request.method,
    headers,
    signal: AbortSignal.timeout(TIMEOUT_MS),
    cache: "no-store",
  }
  if (request.method !== "GET" && request.method !== "HEAD" && request.body) {
    init.body = request.body
    init.duplex = "half"
  }

  try {
    const upstream = await fetch(`${API_URL}/api/${path.join("/")}${new URL(request.url).search}`, init)
    const out = new Headers({ "content-type": upstream.headers.get("content-type") ?? "application/json" })
    for (const name of ["cache-control", "content-disposition"]) {
      const value = upstream.headers.get(name)
      if (value) out.set(name, value)
    }
    return new Response(upstream.body, { status: upstream.status, headers: out })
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
      `Chưa kết nối được máy chủ mô hình ở ${API_URL}. Chạy ".\\demo\\start.ps1" trong thư mục gốc repo rồi thử lại.`,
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
