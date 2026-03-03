#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-18800}"
BASE_URL="http://127.0.0.1:${PORT}"
REPORT_PATH="${PROJECT_DIR}/data/regression-report.json"

cd "$PROJECT_DIR"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

# 选择 Python 3.10+
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c "import sys; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
      PYTHON="$candidate"
      break
    fi
  fi
done
if [ -z "$PYTHON" ]; then
  echo "错误: 需要 Python 3.10+"
  exit 1
fi

echo "[regression] Python: $($PYTHON --version)"
echo "[regression] Project: $PROJECT_DIR"
echo "[regression] Base URL: $BASE_URL"

# 启动服务（不使用 --reload，避免多进程干扰）
$PYTHON -m uvicorn clawtutor.web_server:app --host 127.0.0.1 --port "$PORT" >/tmp/clawtutor-regression.log 2>&1 &
SERVER_PID=$!

cleanup() {
  if ps -p "$SERVER_PID" >/dev/null 2>&1; then
    kill "$SERVER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

# 等待服务启动
for i in {1..30}; do
  if curl -sS --max-time 2 "${BASE_URL}/api/status" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if ! curl -sS --max-time 2 "${BASE_URL}/api/status" >/dev/null 2>&1; then
  echo "[regression] 服务未启动，日志如下："
  cat /tmp/clawtutor-regression.log
  exit 1
fi

mkdir -p "${PROJECT_DIR}/data"

set +e
$PYTHON "${PROJECT_DIR}/scripts/regression_api.py" \
  --base-url "$BASE_URL" \
  --out "$REPORT_PATH"
EXIT_CODE=$?
set -e

echo "[regression] report => $REPORT_PATH"
if [ "$EXIT_CODE" -ne 0 ]; then
  echo "[regression] FAILED, server log:"
  cat /tmp/clawtutor-regression.log
  exit "$EXIT_CODE"
fi

echo "[regression] PASSED"
