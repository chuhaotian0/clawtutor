#!/usr/bin/env bash
set -euo pipefail

# CI 版回归命令（面向自动化流水线）
# - 固定使用本地回环地址
# - 默认不重启 gateway
# - 输出结构化 JSON 报告

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${PORT:-18800}"
BASE_URL="${BASE_URL:-http://127.0.0.1:${PORT}}"
GOAL="${GOAL:-请创建一个文本文件并验证内容，若失败给出修复步骤}"
TASK_COUNT="${TASK_COUNT:-1}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-600}"
OUT="${OUT:-${PROJECT_DIR}/data/regression-report-ci.json}"

cd "$PROJECT_DIR"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

# 自动选择 Python 3.10+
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
  echo "ERROR: Python 3.10+ is required"
  exit 1
fi

echo "[ci-regression] Python: $($PYTHON --version)"
echo "[ci-regression] Base URL: $BASE_URL"
echo "[ci-regression] Goal: $GOAL"
echo "[ci-regression] Output: $OUT"

# 复用已有脚本逻辑：若服务未启动则自动拉起并清理
if ! curl -sS --max-time 2 "${BASE_URL}/api/status" >/dev/null 2>&1; then
  echo "[ci-regression] service not ready, bootstrap via run_regression.sh"
  "${PROJECT_DIR}/scripts/run_regression.sh" "$PORT"
  cp "${PROJECT_DIR}/data/regression-report.json" "$OUT"
  echo "[ci-regression] done (bootstrapped)"
  exit 0
fi

# 服务已在运行：直接执行 API 回归
mkdir -p "${PROJECT_DIR}/data"
"$PYTHON" "${PROJECT_DIR}/scripts/regression_api.py" \
  --base-url "$BASE_URL" \
  --goal "$GOAL" \
  --task-count "$TASK_COUNT" \
  --evaluate-timeout "$EVAL_TIMEOUT" \
  --out "$OUT"

echo "[ci-regression] done"
