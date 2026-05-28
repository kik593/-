# D2D-Astro: 少样本场景下天文图像的背景噪声消除系统

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

大学生创新训练计划项目（四川大学）。针对 R 波段天文观测图像中**标注数据极度稀缺**及**复杂背景下微弱星点难以提取**的难题，提出 D2D-Astro 两阶段去噪框架。

**核心创新**：建立星图去噪与通用去雾之间的理论映射，通过跨域知识迁移突破少样本瓶颈；设计 AMFF 多尺度特征融合模块，在解耦抑制异构复合噪声的同时实现微弱星体的高保真恢复。

---

## 架构

```
Noisy Image ──▶ Stage 1 (FFAnet, 冻结) ──▶ Stage 2 (AMDnet, 训练) ──▶ Clean Image
                 跨域基线噪声消除                 残差精化 + 高亮噪声去除
```

- **Stage 1**: FFA-Net，RESIDE 去雾预训练 → 零样本消除弥漫性基线噪声（828K 参数）
- **Stage 2**: AMDnet + AMFF 多尺度融合，4 对标注数据训练（13.96M 参数）
- **损失函数**: Weighted L1 Loss，星点像素权重 ×11，强制模型关注微弱星体

---

## 快速开始

### 一键训练 + 使用

```bash
git clone https://github.com/YOUR_USERNAME/D2D-Astro.git
cd D2D-Astro
bash train.sh      # 下载 SDSS 数据 → 训练 → TensorBoard → 评估
bash start_web.sh  # 启动 Web 应用 (http://localhost:5090)
```

### Web 应用

拖拽上传天文图像，实时查看去噪前后对比，导出 PNG 结果。

```
http://localhost:5090
```

### API

```bash
curl -X POST -F "image=@star.png" http://localhost:5090/api/denoise
```

返回原始图像 + 去噪图像的 base64 编码及 PSNR。

---

## 项目结构

```
photode/
├── train.sh                # 一键训练（环境→数据→训练→TensorBoard）
├── start_web.sh            # 启动 Web 应用
├── app.py                  # Flask Web 应用（上传→去噪→导出）
├── train_real.py           # 持续训练脚本（支持断点续训）
├── eval_test.py            # 测试集 PSNR/SSIM 评估
├── download_data.py        # SDSS DR17 天文数据下载
├── main.py                 # CLI（train/eval/generate）
├── src/
│   ├── d2d.py              # D2D 两阶段框架 + WeightedL1Loss
│   ├── ffanet.py           # Stage 1: FFA-Net 去雾网络
│   ├── amdnet.py           # Stage 2: AMDnet 精化网络
│   ├── amff.py             # AMFF 多尺度特征融合模块
│   ├── data_utils.py       # 数据加载 + 天文退化仿真
│   ├── trainer.py          # Trainer + TensorBoard + 评估
│   └── pretrained.py       # FFAnet 预训练权重下载与适配
├── DEVELOPER.md            # 开发者文档（API 参考）
├── USERGUIDE.md            # 用户指南（含 TensorBoard）
├── MANUAL.md               # 操作手册
└── requirements.txt
```

---

## 噪声模型

```
I(x,y) = Poisson(Y·C) + B_smooth + N_readout + CosmicRays + SatelliteTrails
```

| 噪声类型 | 说明 | 参数 |
|---------|------|------|
| 泊松散粒噪声 | 信号依赖 | `poisson_scale=100` |
| 基线噪声 | 缓变背景（高斯平滑 σ=8） | `baseline_noise_std=0.05` |
| 读出噪声 | 加性高斯 | `readout_noise_std=0.005` |
| 宇宙射线 | 稀疏高亮像素（0.1%） | `cosmic_ray_intensity=0.8` |
| 卫星轨迹 | 对角线亮纹（30% 概率） | 随机 |

---

## 训练配置

| 参数 | 值 |
|------|-----|
| 训练数据 | 4 张 SDSS R 波段星场（640×640） |
| 测试数据 | 34 张未见星场 |
| 优化器 | Adam, lr=1e-4 |
| 学习率调度 | CosineAnnealingWarmRestarts (T₀=2000) |
| 损失函数 | WeightedL1Loss (α=10.0) |
| Patch 大小 | 128×128 |
| 设备 | CUDA GPU 自动检测，回退 CPU |

---

## TensorBoard

训练时自动启动，`http://localhost:6006` 实时查看 `train/loss` 和 `train/lr`。

---

## 文档

| 文档 | 面向 |
|------|------|
| [DEVELOPER.md](DEVELOPER.md) | 开发者：文件/函数/类 API 参考 |
| [USERGUIDE.md](USERGUIDE.md) | 用户：安装、使用、TensorBoard、FAQ |
| [MANUAL.md](MANUAL.md) | 操作手册：Web 应用使用说明 |

---

## 依赖

```
torch>=2.0, numpy, scikit-image, scipy, tensorboard, Pillow, Flask, requests, astropy
```

或 `pip install -r requirements.txt`。

---

## 许可证

MIT License
