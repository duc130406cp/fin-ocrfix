#!/usr/bin/env bash
# Chạy PaddleOCR, backend và frontend: ./demo/start.sh [--dev]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEB="$ROOT/demo/web"
API_PORT="${API_PORT:-8000}"
WEB_PORT="${WEB_PORT:-3000}"
PRELOAD="${PRELOAD-byt5-base-ocr}"
if [ -z "${PYTHON:-}" ] && [ -x "$ROOT/.venv/bin/python" ]; then PYTHON="$ROOT/.venv/bin/python"; fi
PYTHON="${PYTHON:-python3}"
MODE=start
[ "${1:-}" = "--dev" ] && MODE=dev

cleanup() {
  [ -n "${WEB_PID:-}" ] && kill "$WEB_PID" 2>/dev/null || true
  [ -n "${API_PID:-}" ] && kill "$API_PID" 2>/dev/null || true
  [ -n "${PADDLE_PID:-}" ] && kill "$PADDLE_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  echo "Đã tắt demo."
}
trap cleanup EXIT INT TERM

if [ ! -f "$WEB/node_modules/.package-lock.json" ] || [ "$WEB/package-lock.json" -nt "$WEB/node_modules/.package-lock.json" ]; then
  (cd "$WEB" && npm ci)
fi
if [ "$MODE" = start ] && { [ ! -f "$WEB/.next/BUILD_ID" ] || [ -n "$(find "$WEB/app" "$WEB/components" "$WEB/lib" "$WEB/package-lock.json" "$WEB/next.config.ts" "$WEB/tsconfig.json" -newer "$WEB/.next/BUILD_ID" -print -quit)" ]; }; then
  (cd "$WEB" && npm run build)
fi

PADDLE_PY="$ROOT/.venv-paddle/bin/python"
if [ -x "$PADDLE_PY" ]; then
  if ! curl -sf http://127.0.0.1:8010/health >/dev/null; then
    (cd "$ROOT" && PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True exec "$PADDLE_PY" src/fin2/paddle_worker.py --port 8010) &
    PADDLE_PID=$!
    for _ in $(seq 1 120); do curl -sf http://127.0.0.1:8010/health >/dev/null && break; sleep 1; done
  fi
else
  echo "Thiếu PaddleOCR (.venv-paddle): Workbench sẽ dùng bộ OCR dự phòng. Chạy: $PYTHON tools/setup.py"
fi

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
