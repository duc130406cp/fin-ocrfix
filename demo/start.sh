#!/usr/bin/env bash
# Chạy demo fin-ocrfix trên macOS/Linux (hoặc Git Bash): máy chủ mô hình + giao diện.
#   ./demo/start.sh            # production, nạp sẵn ByT5-base
#   ./demo/start.sh --dev      # chế độ phát triển
# Biến môi trường: API_PORT (8000), WEB_PORT (3000), PRELOAD, PYTHON (python3)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEB="$ROOT/demo/web"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"
PRELOAD="${PRELOAD-byt5-base}"
if [ -z "${PYTHON:-}" ] && [ -x "$ROOT/.venv/bin/python" ]; then PYTHON="$ROOT/.venv/bin/python"; fi
PYTHON="${PYTHON:-python3}"
MODE=start
[ "${1:-}" = "--dev" ] && MODE=dev

cleanup() {
  [ -n "${WEB_PID:-}" ] && kill "$WEB_PID" 2>/dev/null || true
  [ -n "${API_PID:-}" ] && kill "$API_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  echo "Đã tắt demo."
}
trap cleanup EXIT INT TERM

[ -d "$WEB/node_modules" ] || (cd "$WEB" && npm ci)
if [ "$MODE" = start ] && [ ! -f "$WEB/.next/BUILD_ID" ]; then (cd "$WEB" && npm run build); fi

export PYTHONIOENCODING=utf-8 DEMO_API_URL="http://127.0.0.1:$API_PORT"
(cd "$ROOT" && exec "$PYTHON" demo/api/app.py --port "$API_PORT" ${PRELOAD:+--preload "$PRELOAD"}) &
API_PID=$!

for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$API_PORT/api/health" >/dev/null && break
  kill -0 "$API_PID" 2>/dev/null || { echo "Máy chủ mô hình không khởi động được."; exit 1; }
  sleep 0.5
done

(cd "$WEB" && exec npm run "$MODE" -- -p "$WEB_PORT") &
WEB_PID=$!
echo "Demo: http://localhost:$WEB_PORT  (Ctrl+C để tắt)"
wait -n "$API_PID" "$WEB_PID"
