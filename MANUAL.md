# D2D-Astro 操作手册

少样本场景下天文图像背景噪声消除系统 · Web 应用版

---

## 1. 环境要求

| 依赖 | 版本要求 |
|------|----------|
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.0 |
| Flask | ≥ 3.0 |
| NumPy, Pillow, scipy | 最新稳定版 |

**硬件**: CPU 即可运行（Apple Silicon 约 1-2 秒/张），CUDA GPU 会更快。

---

## 2. 安装

```bash
# 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install torch torchvision numpy scikit-image scipy Pillow flask
```

---

## 3. 启动服务

```bash
# 默认端口 5090
.venv/bin/python3 app.py

# 指定端口
PORT=8080 .venv/bin/python3 app.py
```

启动成功后会输出：
```
Loading D2D-Astro model...
  Loaded checkpoint (iter 2000)
  Device: cpu, Ready.

  D2D-Astro Web App
  http://localhost:5090
```

浏览器打开 `http://localhost:5090` 即可使用。

---

## 4. 界面说明

### 上传区域

页面中央的虚线框区域。两种上传方式：

- **点击上传**：点击区域，选择本地图像文件
- **拖拽上传**：将图像文件拖拽到区域内

支持的格式：PNG、JPEG、FITS

### 处理状态

上传后显示加载动画，D2D-Astro 执行两阶段处理：
1. **Stage 1** — FFAnet 跨域基线噪声消除（去除弥漫性背景噪声、系统噪声）
2. **Stage 2** — AMDnet 精化（去除宇宙射线、卫星轨迹等局部高亮噪声和残余伪影）

### 结果展示

处理完成后显示：
- **左侧卡片** — 原始图像（标记为 INPUT）
- **右侧卡片** — 去噪结果（标记为 OUTPUT）
- **下方指标** — PSNR 值（dB）、图像尺寸

---

## 5. API 接口

### POST /api/denoise

上传图像并获取去噪结果。

**请求**：`multipart/form-data`

| 字段 | 类型 | 说明 |
|------|------|------|
| image | file | 待处理的图像文件 |

**成功响应** (200)：

```json
{
  "original_b64": "iVBORw0KGgo...",
  "denoised_b64": "iVBORw0KGgo...",
  "psnr": 35.54,
  "original_shape": [640, 640]
}
```

| 字段 | 说明 |
|------|------|
| original_b64 | 原始图像 base64 编码（PNG） |
| denoised_b64 | 去噪图像 base64 编码（PNG） |
| psnr | 峰值信噪比（dB），值越高去噪效果越明显 |
| original_shape | 原始图像尺寸 [高, 宽] |

**错误响应** (400/500)：

```json
{"error": "错误描述"}
```

### cURL 示例

```bash
curl -X POST -F "image=@star_field.png" http://localhost:5090/api/denoise
```

### Python 调用示例

```python
import requests, base64, io
from PIL import Image

resp = requests.post("http://localhost:5090/api/denoise",
                     files={"image": open("star.png", "rb")})
data = resp.json()

# 解码去噪图像
denoised_bytes = base64.b64decode(data["denoised_b64"])
denoised_img = Image.open(io.BytesIO(denoised_bytes))
denoised_img.save("denoised.png")

print(f"PSNR: {data['psnr']} dB")
```

---

## 6. 模型信息

| 项目 | 说明 |
|------|------|
| 架构 | D2D-Astro 两阶段框架 |
| Stage 1 | FFAnet（冻结），跨域知识迁移 |
| Stage 2 | AMDnet（训练），残差精化 |
| 训练数据 | 4 张真实 SDSS R 波段星场图像 |
| 训练策略 | 少样本级联迁移学习 |
| 测试表现 | PSNR 34.32 ± 0.91 dB, SSIM 0.813（34 张未见图像） |
| 检查点 | `checkpoints/best.pth`（~171MB） |

---

## 7. 常见问题

### Q: 端口被占用

macOS AirPlay Receiver 默认占用 5000 端口。指定其他端口：
```bash
PORT=5090 .venv/bin/python3 app.py
```

### Q: 处理速度慢

模型在 CPU 上运行约 1-2 秒/张（640×640 图像）。如果有 CUDA GPU，修改 `app.py` 中的 device 逻辑将自动使用 GPU。

### Q: 上传失败

- 确认文件格式为 PNG/JPEG
- 文件大小不超过 32MB
- 检查服务是否正常运行：`curl http://localhost:5090`

### Q: 输出图像看起来和输入差不多

PSNR 值较低（< 30 dB）时说明图像中噪声成分较少，或噪声类型与训练数据分布差异较大。这是少样本学习的局限性。

---

## 8. 目录结构

```
photode/
├── app.py              # Web 应用入口
├── checkpoints/
│   └── best.pth        # 训练好的模型权重
├── src/
│   ├── d2d.py          # D2D 两阶段框架
│   ├── ffanet.py       # Stage 1: FFAnet
│   ├── amdnet.py       # Stage 2: AMDnet
│   ├── amff.py         # AMFF 多尺度特征融合模块
│   ├── data_utils.py   # 数据加载与噪声模拟
│   ├── trainer.py      # 训练器
│   └── pretrained.py   # 预训练权重处理
├── data/               # 数据集
├── train_real.py       # 训练脚本
├── eval_test.py        # 测试脚本
└── download_data.py    # SDSS 数据下载
```
