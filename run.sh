#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

# 自动选择 Python 3.10+
PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" &>/dev/null; then
        ver=$("$candidate" -c "import sys; print(sys.version_info[:2])" 2>/dev/null)
        if "$candidate" -c "import sys; assert sys.version_info >= (3, 10)" 2>/dev/null; then
            PYTHON="$candidate"
            break
        fi
    fi
done
if [ -z "$PYTHON" ]; then
    echo "错误: 需要 Python 3.10+（未找到可用版本）"
    exit 1
fi
echo "使用 Python: $PYTHON ($($PYTHON --version))"

# 检查依赖
$PYTHON -c "import aiohttp, websockets" 2>/dev/null || {
    echo "正在安装依赖..."
    $PYTHON -m pip install -r requirements.txt
}

# 检查 OpenClaw 配置
OPENCLAW_CONFIG_PATH="${OPENCLAW_CONFIG:-$HOME/.openclaw/openclaw.json}"
if [ ! -f "$OPENCLAW_CONFIG_PATH" ]; then
    echo "错误: 未找到 OpenClaw 配置: $OPENCLAW_CONFIG_PATH"
    echo "请先安装并配置 OpenClaw"
    exit 1
fi

# 检查 Ollama
if ! curl -s --max-time 3 "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
    echo "警告: Ollama (127.0.0.1:11434) 无响应，本地模型将不可用"
fi

echo "=== ClawTutor -- OpenClaw 智能训练系统 ==="
echo ""

# 默认参数
GOAL="${CLAWTUTOR_GOAL:-让 OpenClaw 能独立完成一个 Vue 项目搭建并自动修复错误}"
ITERATIONS="${CLAWTUTOR_ITERATIONS:-3}"
EXTRA_ARGS=""

# 解析命令行参数
MODE="cli"
PORT="${CLAWTUTOR_PORT:-8765}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --web)     MODE="web"; shift ;;
        --port)    PORT="$2"; shift 2 ;;
        --dry-run) EXTRA_ARGS="$EXTRA_ARGS --dry-run"; shift ;;
        --no-ws)   EXTRA_ARGS="$EXTRA_ARGS --no-ws";   shift ;;
        --verbose)  EXTRA_ARGS="$EXTRA_ARGS --verbose";  shift ;;
        --goal)    GOAL="$2"; shift 2 ;;
        --iterations) ITERATIONS="$2"; shift 2 ;;
        --config)  EXTRA_ARGS="$EXTRA_ARGS --config $2"; shift 2 ;;
        *) EXTRA_ARGS="$EXTRA_ARGS $1"; shift ;;
    esac
done

if [ "$MODE" = "web" ]; then
    echo "启动 Web 控制面板: http://127.0.0.1:${PORT}"
    exec $PYTHON -m uvicorn clawtutor.web_server:app --host 0.0.0.0 --port "$PORT" --reload
else
    exec $PYTHON -m clawtutor.main \
        --goal "$GOAL" \
        --iterations "$ITERATIONS" \
        $EXTRA_ARGS
fi
