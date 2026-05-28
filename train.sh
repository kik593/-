#!/usr/bin/env bash
# ============================================================================
# D2D-Astro 一键训练脚本
# 自动完成: 虚拟环境检查 → 下载SDSS数据 → 训练模型 → 启动TensorBoard
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

VENV="$ROOT/.venv"
PYTHON="$VENV/bin/python3"
PIP="$VENV/bin/pip"

RED='\033[0;31m'
GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m'

banner() { echo -e "\n${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"; echo -e "${CYAN}$*${NC}"; echo -e "${CYAN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}\n"; }

# ── Step 1: 虚拟环境 ─────────────────────────────────────────────────
banner "Step 1/5: 创建虚拟环境"
if [ ! -f "$PYTHON" ]; then
    python3 -m venv "$VENV"
    echo -e "${GREEN}✓${NC} 虚拟环境已创建"
else
    echo -e "${GREEN}✓${NC} 虚拟环境已存在"
fi

# ── Step 2: 安装依赖 ─────────────────────────────────────────────────
banner "Step 2/5: 安装依赖"
$PIP install -q torch torchvision numpy scikit-image scipy tensorboard Pillow flask requests
echo -e "${GREEN}✓${NC} 依赖安装完成"

# ── Step 3: 下载 SDSS 天文数据 ───────────────────────────────────────
banner "Step 3/5: 下载 SDSS R波段星场数据"
mkdir -p data/train/clean data/test/clean

EXISTING_TRAIN=$(ls data/train/clean/*.npy 2>/dev/null | wc -l || echo 0)
EXISTING_TEST=$(ls data/test/clean/*.npy 2>/dev/null | wc -l || echo 0)

if [ "$EXISTING_TRAIN" -ge 4 ] && [ "$EXISTING_TEST" -ge 30 ]; then
    echo -e "${GREEN}✓${NC} 数据已存在 (train: $EXISTING_TRAIN, test: $EXISTING_TEST)"
else
    echo "正在从 SDSS DR17 SkyServer 下载真实天文图像..."
    $PYTHON download_data.py --num_train 4 --num_test 34 --out_dir data
    echo -e "${GREEN}✓${NC} 数据下载完成"
fi

# ── Step 4: 训练模型 ─────────────────────────────────────────────────
banner "Step 4/5: 训练 D2D-Astro 模型"
mkdir -p checkpoints logs

# 清理旧的 TensorBoard 日志(保留最近3次)
ls -dt logs/*/ 2>/dev/null | tail -n +4 | xargs rm -rf 2>/dev/null || true

# 先启动 TensorBoard
echo "启动 TensorBoard..."
pkill -f "tensorboard --logdir" 2>/dev/null || true
sleep 1
nohup $VENV/bin/tensorboard --logdir=logs --port=6006 --bind_all > /tmp/tensorboard.log 2>&1 &
echo -e "  TensorBoard: ${CYAN}http://localhost:6006${NC}"

echo ""
echo "开始持续训练 (Ctrl+C 停止, 自动保存)..."
echo ""

# 训练 (持续运行，Ctrl+C 退出并自动保存)
$PYTHON -u train_real.py

echo ""
echo -e "${GREEN}✓${NC} 模型保存至 checkpoints/best.pth"

# ── Step 5: 评估 ────────────────────────────────────────────────────
banner "Step 5/5: 测试集评估"
$PYTHON eval_test.py 2>&1 | tail -12

echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}  完成!${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo -e "  TensorBoard:  ${CYAN}http://localhost:6006${NC}"
echo -e "  Web 应用:     ${CYAN}bash start_web.sh${NC}"
echo -e "  模型文件:     ${CYAN}checkpoints/best.pth${NC}"
echo ""
