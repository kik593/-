#!/usr/bin/env bash
# ============================================================================
# D2D-Astro Web 应用启动脚本
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv"
PYTHON="$VENV/bin/python3"

RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m'

# 检查虚拟环境
if [ ! -f "$PYTHON" ]; then
    echo -e "${RED}虚拟环境不存在，请先运行 bash train.sh${NC}"
    exit 1
fi

# 检查模型
if [ ! -f checkpoints/best.pth ]; then
    echo -e "${RED}模型文件不存在 (checkpoints/best.pth)，请先运行 bash train.sh${NC}"
    exit 1
fi

# 检查并释放端口
PORT="${PORT:-5090}"
if lsof -ti:"$PORT" >/dev/null 2>&1; then
    echo -e "${CYAN}端口 $PORT 被占用，正在释放...${NC}"
    lsof -ti:"$PORT" | xargs kill -9 2>/dev/null || true
    sleep 1
fi

echo -e "${GREEN}启动 D2D-Astro Web 应用...${NC}"
$PYTHON app.py
