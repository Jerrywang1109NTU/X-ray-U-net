# 模型训练命令快速参考 / Model Training Commands Quick Reference

## 四种模型架构对比 / Four Model Architectures

| 模型 | 特点 | 参数量 | 适用场景 |
|------|------|--------|---------|
| **UNet** | 经典U型结构 | 最少 | 通用分割任务 |
| **UNet++** | 嵌套U型结构，多尺度特征融合 | 较多 | 复杂边界分割 |
| **Attention UNet** | 带注意力机制，聚焦关键区域 | 中等 | 目标尺寸变化大的场景 |
| **Boundary UNet** | 专门的边界检测分支 | 中等 | **细线/边界分割（推荐）** |

---

## 使用 train_wire.py 训练四种模型

### 1️⃣ Boundary UNet（推荐用于细线分割）

```bash
# 标准配置
python train_wire.py \
    --model boundary_unet \
    --img_size 768 \
    --epochs 300 \
    --batch_size 4 \
    --lr 4e-4

# 优化配置（更好的细线检测）
python train_wire.py \
    --model boundary_unet \
    --img_size 768 \
    --epochs 300 \
    --batch_size 4 \
    --lr 4e-4 \
    --tversky_weight 0.5 \
    --focal_weight 0.3 \
    --bce_weight 0.1 \
    --boundary_weight 0.1 \
    --pos_weight 50.0
```

### 2️⃣ UNet++ 模型

```bash
# 标准配置
python train_wire.py \
    --model unetplusplus \
    --img_size 768 \
    --epochs 300 \
    --batch_size 4 \
    --lr 4e-4

# 降低批次大小（如果显存不足）
python train_wire.py \
    --model unetplusplus \
    --img_size 512 \
    --batch_size 2 \
    --lr 3e-4 \
    --epochs 300
```

### 3️⃣ Attention UNet 模型

```bash
# 标准配置
python train_wire.py \
    --model attention_unet \
    --img_size 768 \
    --epochs 300 \
    --batch_size 4 \
    --lr 4e-4

# 高分辨率训练
python train_wire.py \
    --model attention_unet \
    --img_size 1024 \
    --batch_size 2 \
    --lr 5e-4 \
    --epochs 250
```

### 4️⃣ 基础 UNet 模型

```bash
# 标准配置
python train_wire.py \
    --model unet \
    --img_size 768 \
    --epochs 300 \
    --batch_size 4 \
    --lr 4e-4

# 启用双线性插值（减少参数量）
python train_wire.py \
    --model unet \
    --bilinear \
    --img_size 768 \
    --batch_size 8 \
    --lr 5e-4 \
    --epochs 300
```

---

## 多GPU训练 ⭐（推荐）

`train_multi_gpu.py` **现已支持所有4种模型**！

### 使用快捷脚本（最简单）

```bash
# Boundary UNet（推荐用于细线分割）
bash train_4gpu.sh boundary_unet

# UNet++
bash train_4gpu.sh unetplusplus

# Attention UNet
bash train_4gpu.sh attention_unet

# 基础 UNet
bash train_4gpu.sh
```

### 手动运行（更灵活）

```bash
# 设置使用4个GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 1. Boundary UNet（推荐）
python train_multi_gpu.py \
    --model boundary_unet \
    --img_size 768 \
    --epochs 150 \
    --batch_size 8 \
    --lr 5e-4 \
    --num_workers 4

# 2. UNet++
python train_multi_gpu.py \
    --model unetplusplus \
    --img_size 768 \
    --epochs 150 \
    --batch_size 8 \
    --lr 5e-4 \
    --num_workers 4

# 3. Attention UNet
python train_multi_gpu.py \
    --model attention_unet \
    --img_size 768 \
    --epochs 150 \
    --batch_size 8 \
    --lr 5e-4 \
    --num_workers 4

# 4. 基础 UNet
python train_multi_gpu.py \
    --model unet \
    --img_size 512 \
    --epochs 150 \
    --batch_size 12 \
    --lr 5e-4 \
    --num_workers 4

# 使用2个GPU
export CUDA_VISIBLE_DEVICES=0,1
python train_multi_gpu.py \
    --model boundary_unet \
    --img_size 768 \
    --epochs 150 \
    --batch_size 8 \
    --lr 5e-4
```

---

## 预测命令（所有模型通用）

### 使用 predict_wire.py

```bash
# Boundary UNet 测试集评估
python predict_wire.py \
    --checkpoint checkpoints/xxx/best_dice.pth \
    --model boundary_unet \
    --test_mode \
    --data_dir data \
    --img_size 768 \
    --visualize

# UNet++ 批量预测
python predict_wire.py \
    --checkpoint checkpoints/xxx/best_dice.pth \
    --model unetplusplus \
    --input data/images \
    --img_size 768 \
    --visualize

# Attention UNet 单张图像预测
python predict_wire.py \
    --checkpoint checkpoints/xxx/best_dice.pth \
    --model attention_unet \
    --input path/to/image.png \
    --img_size 768 \
    --visualize
```

### 使用快捷脚本

```bash
# 测试集评估（自动使用最新的 best_dice.pth）
bash predict_test.sh

# 批量预测目录
bash predict_images.sh data/images

# 预测单张图像
bash predict_images.sh path/to/image.png
```

---

## 常见参数说明

### 训练参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--model` | 模型类型 | `boundary_unet` (细线分割) |
| `--img_size` | 图像尺寸 | 768 (高质量), 512 (平衡) |
| `--batch_size` | 批次大小 | 4-8 (取决于GPU显存) |
| `--lr` | 学习率 | 4e-4 (wire模型), 5e-4 (multi-gpu) |
| `--epochs` | 训练轮数 | 300 (wire模型), 150 (multi-gpu) |
| `--optimizer` | 优化器 | `adamw` (推荐) |
| `--scheduler` | 学习率调度器 | `cosine` (推荐) |

### 损失函数权重（train_wire.py 专用）

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--tversky_weight` | Tversky损失权重 | 0.5 |
| `--focal_weight` | Focal Tversky损失权重 | 0.3 |
| `--bce_weight` | BCE损失权重 | 0.1 |
| `--boundary_weight` | 边界损失权重 | 0.1 (仅boundary_unet) |
| `--pos_weight` | 正样本权重 | 50.0 (细线分割) |

### 预测参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `--checkpoint` | 模型检查点路径 | `checkpoints/xxx/best_dice.pth` |
| `--model` | 模型类型（必须与训练时一致） | - |
| `--threshold` | 二值化阈值 | 0.5 |
| `--visualize` | 生成可视化结果 | 建议开启 |
| `--morphology` | 形态学后处理 | 可选 |

---

## 性能对比建议

基于您的数据集（细线分割任务）：

1. **最佳性能**: `Boundary UNet` + 768x768 + Tversky Loss
2. **次优选择**: `UNet++` + 768x768 + Focal Loss
3. **平衡选择**: `Attention UNet` + 512x512
4. **快速基线**: `UNet` + 512x512

---

## 训练监控

所有训练脚本都支持 TensorBoard：

```bash
# 启动 TensorBoard
tensorboard --logdir runs --port 6006

# 在浏览器打开
http://localhost:6006
```

查看内容：
- 训练/验证损失曲线
- IoU、Dice、Precision、Recall 等指标
- 学习率变化
- 训练时间统计

---

## 常见问题

### 1. 显存不足怎么办？

```bash
# 减小图像尺寸
--img_size 512

# 减小批次大小
--batch_size 2

# 对于 UNet，启用双线性插值
--bilinear
```

### 2. 如何选择模型？

- **细线/边界清晰**: Boundary UNet
- **复杂形状**: UNet++
- **目标大小变化大**: Attention UNet
- **快速测试**: 基础 UNet

### 3. 训练不收敛怎么办？

```bash
# 降低学习率
--lr 1e-4

# 使用 plateau 调度器
--scheduler plateau --patience 15

# 增加早停耐心值
--early_stopping 50
```

### 4. 如何恢复训练？

目前脚本不直接支持恢复训练，但您可以：
1. 修改脚本加载 checkpoint 的 optimizer 状态
2. 或者从头开始训练，使用较小的学习率微调

