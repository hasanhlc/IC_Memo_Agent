#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

echo "Starting FastAPI backend on http://127.0.0.1:8000 (using backend/.venv)..."
(
  cd "$ROOT/backend"
  exec "$ROOT/backend/.venv/bin/uvicorn" main:app --host 127.0.0.1 --port 8000 --reload
) &
BACK_PID=$!

echo "Starting Vite frontend on http://127.0.0.1:5173..."
(
  cd "$ROOT/frontend"
  exec npm run dev -- --host 127.0.0.1
) &
FRONT_PID=$!

trap 'kill "$BACK_PID" "$FRONT_PID" 2>/dev/null || true' EXIT INT TERM
wait
