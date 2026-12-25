#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
RELOAD_FLAG="--reload"

usage() {
  cat <<EOF
Usage: ./run.sh [OPTIONS]

Start PAVILION AI (FastAPI backend + React/Vite frontend).

Options:
  --no-reload         Run uvicorn without auto-reload
  --test              Run backend pytest suite and frontend type/build check, then exit
  -h, --help          Show this help message
EOF
}

RUN_TESTS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-reload)
      RELOAD_FLAG=""
      shift
      ;;
    --test)
      RUN_TESTS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

cd "$ROOT_DIR"

if [[ ! -f ".env" && -f ".env.example" ]]; then
  echo "[PAVILION AI] Creating .env from .env.example..."
  cp .env.example .env
fi

if [[ ! -x ".venv/bin/python" ]]; then
  echo "[PAVILION AI] Missing .venv. Create it with:"
  echo "  python3.11 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt"
  exit 1
fi

if [[ ! -d "frontend/node_modules" ]]; then
  echo "[PAVILION AI] Installing frontend dependencies..."
  (cd "$ROOT_DIR/frontend" && npm install)
fi

if [[ ! -f "backend/artifacts/faiss_gallery.index" ]]; then
  echo "[PAVILION AI] Warning: backend/artifacts/faiss_gallery.index not found."
  echo "  Run the ML pipeline scripts first (see README.md)."
fi

if [[ ! -f "backend/app/db/pavilion.db" ]]; then
  echo "[PAVILION AI] Seeding SQLite player database..."
  PYTHONPATH="$ROOT_DIR/backend" "$ROOT_DIR/.venv/bin/python" -m app.db.seed_players
fi

if [[ "$RUN_TESTS" -eq 1 ]]; then
  echo "[PAVILION AI] Running backend tests..."
  "$ROOT_DIR/.venv/bin/pytest" "$ROOT_DIR/backend/tests/test_api.py" -v
  echo "[PAVILION AI] Running frontend type-check & build..."
  (cd "$ROOT_DIR/frontend" && npx tsc --noEmit && npm run build)
  echo "[PAVILION AI] All checks passed."
  exit 0
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "[PAVILION AI] Shutting down servers..."
  for pid in "$FRONTEND_PID" "$BACKEND_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      pkill -P "$pid" 2>/dev/null || true
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
}

trap cleanup EXIT INT TERM

echo "[PAVILION AI] Starting FastAPI backend on http://${BACKEND_HOST}:${BACKEND_PORT} ..."
# shellcheck disable=SC2086
"$ROOT_DIR/.venv/bin/uvicorn" app.main:app \
  --app-dir "$ROOT_DIR/backend" \
  --host "$BACKEND_HOST" \
  --port "$BACKEND_PORT" \
  $RELOAD_FLAG &
BACKEND_PID=$!

echo "[PAVILION AI] Waiting for backend ML engine to finish loading..."
for _ in $(seq 1 30); do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[PAVILION AI] Backend exited unexpectedly."
    exit 1
  fi
  if "$ROOT_DIR/.venv/bin/python" -c "import urllib.request; urllib.request.urlopen('http://${BACKEND_HOST}:${BACKEND_PORT}/api/health', timeout=1)" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "[PAVILION AI] Starting Vite frontend on http://${FRONTEND_HOST}:${FRONTEND_PORT} ..."
(
  cd "$ROOT_DIR/frontend"
  exec npm run dev -- --host "$FRONTEND_HOST" --port "$FRONTEND_PORT"
) &
FRONTEND_PID=$!

echo ""
echo "============================================================"
echo " PAVILION AI is starting up!"
echo "   Frontend UI : http://${FRONTEND_HOST}:${FRONTEND_PORT}"
echo "   Backend API : http://${BACKEND_HOST}:${BACKEND_PORT}/docs"
echo " Press Ctrl+C to stop both servers."
echo "============================================================"
echo ""

wait "$BACKEND_PID" "$FRONTEND_PID"
