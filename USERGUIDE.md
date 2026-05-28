# D2D-Astro 用户指南

少样本场景下天文图像背景噪声消除系统

---

## 1. 环境要求

| 依赖 | 最低版本 | 说明 |
|------|----------|------|
| Python | 3.9+ | |
| PyTorch | 2.0+ | CPU 可运行，GPU 更快 |
| 内存 | 4GB+ | 模型加载需 ~350MB |
| 磁盘 | 500MB | 含数据 + 模型权重 |

**操作系统**: macOS / Linux / Windows 均可。

---

## 2. 快速开始

### 方式一：一键训练 + 使用（推荐）

```bash
# 1. 训练模型（下载数据 → 训练 → 启动 TensorBoard）
bash train.sh

# 2. 启动 Web 应用
bash start_web.sh
```

浏览器打开 `http://localhost:5090`，上传天文图像即可去噪。

### 方式二：仅使用已有模型

```bash
# 安装依赖
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy scikit-image scipy Pillow flask

# 启动 Web 应用
PORT=5090 .venv/bin/python3 app.py
```

---

## 3. Web 应用使用

### 界面说明

| 区域 | 功能 |
|------|------|
| 上传区 | 点击或拖拽上传天文图像 |
| 左侧卡片 | 原始图像（INPUT） |
| 右侧卡片 | 去噪结果（OUTPUT）+ **导出 PNG** 按钮 |
| 指标栏 | PSNR (dB) + 图像尺寸 |
| 加载动画 | 显示处理阶段（Stage 1 → Stage 2） |

### 上传要求

- 格式：PNG / JPEG
- 最大：32MB
- 建议尺寸：640×640 或更小（大会自动处理但更慢）
- 图像类型：天文星场图像效果最佳

### 导出结果

处理完成后，点击结果卡片右上角的 **"导出 PNG"** 按钮，浏览器自动下载 `原文件名_denoised.png`。

---

## 4. TensorBoard 监控

启动训练时 `train.sh` 会自动启动 TensorBoard。

### 手动启动

```bash
# 查看所有训练日志
.venv/bin/tensorboard --logdir=logs --port=6006 --bind_all

# 查看指定运行的日志
.venv/bin/tensorboard --logdir=logs/20260528_145744 --port=6006
```

浏览器打开 `http://localhost:6006`。

### 监控指标

| 图表 | 含义 |
|------|------|
| `train/loss` | 训练损失曲线，应持续下降 |
| `train/lr` | 学习率，余弦退火 1e-4 → 0 |
| `val/psnr` | 验证集 PSNR，越高越好 |
| `val/ssim` | 验证集 SSIM，越接近 1 越好 |

### 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--logdir` | `logs` | 日志目录 |
| `--port` | `6006` | 访问端口 |
| `--bind_all` | — | 允许局域网访问 |
| `--reload_interval` | `30` | 数据刷新间隔（秒） |

macOS 用户注意：如果 6006 端口被占用，换一个端口 `--port=6007`。

---

## 5. API 接口

### POST /api/denoise

**curl 示例**:
```bash
curl -X POST -F "image=@star_field.png" http://localhost:5090/api/denoise
```

**响应**:
```json
{
  "original_b64": "iVBORw0KGgo...",
  "denoised_b64": "iVBORw0KGgo...",
  "psnr": 35.54,
  "original_shape": [640, 640]
}
```

### Python 调用

```python
import requests, base64, io
from PIL import Image

resp = requests.post("http://localhost:5090/api/denoise",
                     files={"image": open("star.png", "rb")})
data = resp.json()

# 保存去噪图像
img_bytes = base64.b64decode(data["denoised_b64"])
Image.open(io.BytesIO(img_bytes)).save("denoised.png")
```

---

## 6. 命令行工具

### 训练

```bash
.venv/bin/python3 train_real.py          # 简化版（推荐，直接训）
.venv/bin/python3 main.py --mode train   # 完整版（需 DataLoader 数据布局）
```

### 评估

```bash
.venv/bin/python3 eval_test.py
# 输出: PSNR, SSIM 统计 + Top 5 / Bottom 5
```

### 生成合成数据

```bash
.venv/bin/python3 main.py --mode generate --num_pairs 100 --output_dir data/synthetic
```

---

## 7. 常见问题

### Web 应用启动失败

**端口被占用**（macOS AirPlay 默认占 5000）:
```bash
PORT=5090 .venv/bin/python3 app.py
```

**模型文件缺失**:
确认 `checkpoints/best.pth` 存在，或先运行 `bash train.sh` 训练。

### 处理速度慢

640×640 图像在 CPU 上约 12-15 秒。有 NVIDIA GPU 会自动加速至 1 秒以内。

### 输出效果不佳

PSNR < 30 dB 时说明输入图像噪声特征与训练数据（SDSS R 波段）差异较大。可考虑用自有数据微调：修改 `train_real.py` 中的数据路径。

### TensorBoard 无数据

确认 `logs/` 目录下有子目录（每次训练生成一个时间戳目录）。训练脚本 `train_real.py` 不写 TensorBoard 日志（只有 `trainer.py` 才写），如需 TensorBoard 监控，使用 `main.py --mode train`。

---

## 8. 模型信息

| 项目 | 值 |
|------|-----|
| 训练数据 | 4 张真实 SDSS R 波段星场图像 |
| 测试数据 | 34 张未见星场 |
| 训练迭代 | 2000 |
| 批量大小 | 1（全图） |
| Patch 大小 | 128×128 |
| 优化器 | Adam, lr=1e-4 |
| 学习率调度 | CosineAnnealing → 0 |
| 损失函数 | WeightedL1Loss (α=10.0) |
| 测试 PSNR | 34.32 ± 0.91 dB |
| 测试 SSIM | 0.813 ± ? |

---

## 9. 启动脚本参考

**train.sh** — 一键训练，包含 5 个步骤：
1. 创建 Python 虚拟环境
2. 安装依赖
3. 从 SDSS 下载天文数据（如已存在则跳过）
4. 训练 2000 iterations
5. 评估并启动 TensorBoard

**start_web.sh** — 启动 Web 应用：
```bash
#!/usr/bin/env bash
cd "$(dirname "$0")"
lsof -ti:5090 | xargs kill -9 2>/dev/null || true
sleep 1
.venv/bin/python3 app.py
```
