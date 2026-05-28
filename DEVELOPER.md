# D2D-Astro 开发者文档

少样本场景下天文图像背景噪声消除系统

---

## 目录结构

```
photode/
├── train.sh                # 一键训练脚本（下载数据→训练→评估→TensorBoard）
├── start_web.sh            # 启动 Web 应用
├── download_data.py        # SDSS DR17 天文数据下载
├── train_real.py           # 简化训练脚本（无 DataLoader，直接训）
├── eval_test.py            # 测试集评估脚本
├── app.py                  # Flask Web 应用
├── main.py                 # CLI 入口（train / eval / generate 模式）
├── src/
│   ├── d2d.py              # D2D 两阶段框架 + WeightedL1Loss
│   ├── ffanet.py           # Stage 1: FFA-Net 去雾网络
│   ├── amdnet.py           # Stage 2: AMDnet 精化网络
│   ├── amff.py             # AMFF 多尺度特征融合模块
│   ├── data_utils.py       # 数据加载、噪声模拟
│   ├── trainer.py          # Trainer 训练器 + MetricsTracker
│   └── pretrained.py       # FFAnet 预训练权重下载与适配
├── checkpoints/
│   └── best.pth            # 训练好的模型权重
├── data/
│   ├── train/clean/        # 训练数据（4 张 SDSS R 波段星场）
│   └── test/clean/         # 测试数据（34 张）
└── logs/                   # TensorBoard 日志
```

---

## 文件与函数说明

### `src/d2d.py` — D2D 两阶段框架

| 类/函数 | 说明 |
|----------|------|
| `WeightedL1Loss(alpha, star_threshold)` | 加权 L1 损失，星点像素权重 `1+alpha`，背景像素权重 1 |
| `WeightedL1Loss._compute_weight_map(gt)` | 从 ground truth 构建像素级权重图 |
| `WeightedL1Loss.forward(pred, target)` | 计算加权 L1 loss |
| `D2D(ffanet_channels, amdnet_base_channels, freeze_stage1)` | 两阶段框架，stage1=FFAnet, stage2=AMDnet |
| `D2D.forward(x)` | 完整前向：stage1(x) → stage2 → residual subtraction |
| `D2D.forward_stage1(x)` | 仅执行 Stage 1（跨域基线噪声去除） |
| `D2D.forward_stage2(intermediate)` | 仅执行 Stage 2（残差精化） |
| `D2D.get_trainable_parameters()` | 返回可训练参数（通常仅 stage2） |

### `src/ffanet.py` — Stage 1: FFA-Net

| 类/函数 | 说明 |
|----------|------|
| `ChannelAttention(channels, reduction)` | 通道注意力（SE 风格） |
| `SpatialAttention(channels, kernel_size)` | 空间注意力 |
| `FeatureAttention(channels)` | 特征注意力 = CA + SA + 残差 |
| `BasicBlock(channels)` | 基本块：局部残差 + FA |
| `GroupBlock(channels, num_blocks)` | 组块：多个 BasicBlock + 全局残差 |
| `FFAnet(in_channels, mid_channels)` | FFA-Net 主体：浅层特征提取 → 组架构 → 尾部重构 |

### `src/amff.py` — AMFF 多尺度特征融合

| 类 | 说明 |
|-----|------|
| `BoundaryPathway(in_channels, out_channels)` | BP 路径：上采样→卷积→池化，锐化星点边界 |
| `AMFF(in_channels, out_channels)` | 4 通路并行 + MFM 双融合（concat fusion + sum fusion） |
| `DownBlock(in_channels, out_channels)` | 编码器下采样块：AMFF + MaxPool |
| `UpBlock(in_channels, skip_channels, out_channels)` | 解码器上采样块：转置卷积 → AMFF + 跳跃连接 |

### `src/amdnet.py` — Stage 2: AMDnet

| 类/函数 | 说明 |
|----------|------|
| `AMDnet(in_channels, base_channels)` | U-Net 变体，标准卷积替换为 AMFF 模块 |
| `AMDnet.forward(x)` | 预测噪声残差（非直接预测干净图像） |
| `AMDnet.denoise(x)` | 便捷方法：`x - self.forward(x)` |

### `src/data_utils.py` — 数据加载与噪声模拟

| 函数/类 | 说明 |
|----------|------|
| `_load_image(path)` | 加载 FITS/PNG/NPY 图像 → float32 [H, W] |
| `simulate_observation(clean, ...)` | 天文观测退化模拟：泊松 + 基线 + 读出 + 宇宙射线 + 卫星轨迹 |
| `StarDenoiseDataset(data_dir, mode, patch_size, stride, synthetic, augmentation)` | 少样本数据集类，支持配对/合成/数据增强 |
| `StarDenoiseDataset._apply_augmentation(clean, noisy)` | 几何增强：90° 倍数旋转 + 水平翻转 |
| `StarDenoiseDataset._extract_patch(*images)` | 随机裁剪 patch |
| `StarDenoiseDataset.__getitem__(idx)` | 返回 `{"noisy", "clean", "filename"}` |
| `create_dataloaders(data_dir, batch_size, patch_size, num_workers, synthetic)` | 创建训练/测试 DataLoader |

### `src/trainer.py` — 训练器

| 类/函数 | 说明 |
|----------|------|
| `Trainer(d2d, device, log_dir, ckpt_dir)` | 少样本训练器，Adam+CosineAnnealing+WeightedL1Loss+TensorBoard |
| `Trainer.train(train_loader, num_iters, val_loader, val_every, save_every)` | 训练循环：冻结 stage1，训练 stage2 |
| `Trainer.evaluate(loader, max_samples)` | 计算 PSNR/SSIM，返回 dict |
| `Trainer._save_checkpoint(filename, iteration, metrics)` | 保存检查点（stage1/2 state + optimizer） |
| `MetricsTracker.evaluate_detailed(d2d, loader, device, noise_types)` | 按噪声类型分组评估 |

### `src/pretrained.py` — 预训练权重

| 函数 | 说明 |
|------|------|
| `get_ffanet_pretrained(in_channels, mid_channels, cache_dir)` | 获取 FFAnet 预训练权重（本地→下载→随机） |
| `load_ffanet_with_adaptation(ffanet, state_dict)` | 加载权重并适配通道数（3→1 或 1→3） |
| `create_d2d_with_pretrained(in_channels, ...)` | 一步创建带预训练权重的 D2D 实例 |

### 根目录脚本

| 文件 | 说明 |
|------|------|
| `train.sh` | 一键训练：环境检查→数据下载→训练→TensorBoard |
| `start_web.sh` | 启动 Flask Web 应用 |
| `download_data.py` | 从 SDSS DR17 SkyServer 下载 R 波段星场图像 |
| `train_real.py` | 直接训练脚本（绕过 DataLoader，4 张图内存加载） |
| `eval_test.py` | 测试集评估（PSNR/SSIM 统计） |
| `app.py` | Flask Web 应用（上传→去噪→导出） |
| `main.py` | CLI 入口，支持 train/eval/generate 三种模式 |

---

## 架构设计要点

### 为什么用两阶段？

| 阶段 | 网络 | 职责 | 参数量 | 训练? |
|------|------|------|--------|-------|
| Stage 1 | FFAnet | 跨域知识迁移，去除弥漫性基线噪声 | 828K | 冻结 |
| Stage 2 | AMDnet | 残差精化，去除局部高亮噪声+伪影 | 13.96M | 训练 |

- Stage 1 用 RESIDE 去雾数据集预训练，雾霾与天文基线噪声在数学上相似（低频、弥漫）
- Stage 2 只需学习 Stage 1 输出的残差，分布比原始噪声稀疏得多 → 少样本可训

### 为什么用 Weighted L1 Loss？

天文图像中星点像素占比 < 1%。不加权时，模型会优化占绝对多数的背景像素而忽略星点。加权后星点像素 loss 放大 11 倍（`1 + alpha=10`），强制模型关注星点恢复。

### 噪声模拟模型

```
I(x,y) = Poisson(Y·C) + B_smooth + N_readout + CR + ST
```
- `Poisson`: 信号相关散粒噪声
- `B_smooth`: 高斯平滑基线（σ=8 模拟缓变背景）
- `N_readout`: 加性高斯读出噪声
- `CR`: 稀疏高亮像素（宇宙射线）
- `ST`: 对角线亮纹（卫星轨迹，30% 概率）

---

## 训练流程

```
1. 下载 SDSS R 波段星场图像（JPEG cutout → float32 grayscale）
2. simulate_observation() 生成 noisy counterpart
3. 冻结 FFAnet，随机初始化 AMDnet
4. 2000 iterations，随机 patch (128×128)，批量大小 2
5. Adam lr=1e-4，CosineAnnealing → 0
6. 每 100 iter 评估 loss，保存 best.pth
```

---

## 添加新功能

- **新噪声类型**: 在 `simulate_observation()` 中添加
- **新模型架构**: 在 `src/` 下新建模块，更新 `D2D.__init__()`
- **新数据源**: 在 `download_data.py` 中添加下载函数
- **新评价指标**: 在 `Trainer.evaluate()` 中添加
