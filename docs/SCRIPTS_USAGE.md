# 脚本使用指南 / Scripts Usage Guide

本文档列出了项目中所有脚本及其运行命令。

## 训练脚本对比 / Training Scripts Comparison

| 脚本 | 支持模型 | 多GPU | 推荐场景 |
|------|---------|-------|---------|
| `train.py` | UNet | ❌ | 快速测试基础 UNet |
| `train_optimized.py` | UNet | ❌ | 单GPU优化训练 |
| `train_wire.py` | UNet, UNet++, Attention UNet, Boundary UNet | ❌ | 单GPU细线分割任务 |
| `train_multi_gpu.py` | **UNet, UNet++, Attention UNet, Boundary UNet** | ✅ | **多GPU加速训练（推荐）** |

**选择建议**:
- 🎯 **细线分割 + 多GPU加速（推荐）** → 使用 `train_multi_gpu.py --model boundary_unet` 或 `bash train_4gpu.sh boundary_unet`
- 🚀 **多GPU训练** → 使用 `train_multi_gpu.py` 或 `train_4gpu.sh`（支持所有4种模型）
- 💻 **单GPU训练** → 使用 `train_wire.py`（支持所有4种模型）
- 🧪 **快速测试** → 使用 `train.py`

---

## 训练脚本 / Training Scripts

### 1. `train.py` - 基础训练脚本
**功能**: UNet 基础训练
```bash
python train.py --data_dir data --img_size 256 --epochs 100 --batch_size 4 --lr 1e-4
```

### 2. `train_optimized.py` - 优化版训练脚本
**功能**: 带有高级功能和参数调优选项的训练
```bash
python train_optimized.py --data_dir data --img_size 256 --epochs 200 --batch_size 8 --lr 3e-4
```

### 3. `train_wire.py` - 细线分割专用训练脚本
**功能**: 针对细线分割的专用训练，支持 4 种模型架构和高级损失函数

**支持的模型**:
- `unet`: 基础 UNet 模型
- `unetplusplus`: UNet++ 模型（嵌套U型结构）
- `attention_unet`: Attention UNet（带注意力机制）
- `boundary_unet`: Boundary UNet（带边界检测，推荐用于细线分割）

```bash
# 1. Boundary UNet（推荐）
python train_wire.py --model boundary_unet --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4

# 2. UNet++ 模型
python train_wire.py --model unetplusplus --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4

# 3. Attention UNet 模型
python train_wire.py --model attention_unet --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4

# 4. 基础 UNet 模型
python train_wire.py --model unet --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4
```

### 4. `train_multi_gpu.py` - 多GPU训练脚本 ⭐
**功能**: 支持多GPU并行训练（优化用于4x RTX A5000）

**支持的模型**: UNet, UNet++, Attention UNet, Boundary UNet（所有4种模型）

```bash
# 1. Boundary UNet（推荐用于细线分割）
python train_multi_gpu.py --model boundary_unet --img_size 768 --epochs 150 --batch_size 8 --lr 5e-4

# 2. UNet++ 模型
python train_multi_gpu.py --model unetplusplus --img_size 768 --epochs 150 --batch_size 8 --lr 5e-4

# 3. Attention UNet 模型
python train_multi_gpu.py --model attention_unet --img_size 768 --epochs 150 --batch_size 8 --lr 5e-4

# 4. 基础 UNet 模型
python train_multi_gpu.py --model unet --img_size 512 --epochs 150 --batch_size 12 --lr 5e-4

# 自定义损失权重
python train_multi_gpu.py --model boundary_unet --bce_weight 0.2 --dice_weight 0.6 --focal_weight 0.2

# 启用早停
python train_multi_gpu.py --model boundary_unet --early_stopping 30 --epochs 300
```

或使用快捷脚本:
```bash
bash train_4gpu.sh                    # 使用默认 UNet 模型
bash train_4gpu.sh boundary_unet      # 使用 Boundary UNet 模型
bash train_4gpu.sh unetplusplus       # 使用 UNet++ 模型
bash train_4gpu.sh attention_unet     # 使用 Attention UNet 模型
```

---

## 预测脚本 / Prediction Scripts

### 1. `predict.py` - 基础预测脚本
**功能**: UNet 模型预测

测试集评估:
```bash
python predict.py --checkpoint checkpoints/xxx/best_dice.pth --test_mode --data_dir data --visualize
```

批量预测:
```bash
python predict.py --checkpoint checkpoints/xxx/best_dice.pth --input data/images --visualize
```

### 2. `predict_wire.py` - 细线分割预测脚本
**功能**: 支持 UNet++, Attention UNet, Boundary UNet

测试集评估:
```bash
python predict_wire.py --checkpoint checkpoints/xxx/best_dice.pth --model boundary_unet --test_mode --data_dir data --img_size 768 --visualize
```

批量预测:
```bash
python predict_wire.py --checkpoint checkpoints/xxx/best_dice.pth --model boundary_unet --input data/images --img_size 768 --visualize
```

### 3. `predict_multigpu.py` - 增强版预测脚本
**功能**: 兼容多GPU训练的模型和高级架构

测试集评估:
```bash
python predict_multigpu.py --checkpoint checkpoints/xxx/best_dice.pth --model_type boundary_unet --test_mode --data_dir data --img_size 768 --visualize
```

批量预测:
```bash
python predict_multigpu.py --checkpoint checkpoints/xxx/best_dice.pth --model_type boundary_unet --input data/images --img_size 768 --visualize
```

或使用快捷脚本:
```bash
bash predict_test.sh                    # 测试集评估
bash predict_images.sh data/images      # 批量预测目录
bash predict_images.sh data/images/1.png  # 单张图像预测
```

---

## 工具脚本 / Utility Scripts

### 1. `verify_setup.py` - 验证环境配置
**功能**: 验证虚拟环境和GPU配置
```bash
python verify_setup.py
```

### 2. `test_multi_gpu.py` - 多GPU配置测试
**功能**: 在全面训练前验证多GPU配置
```bash
python test_multi_gpu.py
```

### 3. `analyze_data.py` - 数据集分析
**功能**: 分析数据集质量和潜在问题
```bash
python analyze_data.py
```

---

## 常用命令示例 / Common Command Examples

### 快速开始训练
```bash
# 单GPU训练
python train.py --data_dir data --img_size 256 --epochs 100 --batch_size 4

# 4-GPU训练（推荐）
bash train_4gpu.sh
```

### 评估模型
```bash
# 在测试集上评估
bash predict_test.sh

# 或手动指定
python predict_multigpu.py \
    --checkpoint checkpoints/wire_boundary_unet_20251103_211231/best_dice.pth \
    --model_type boundary_unet \
    --test_mode \
    --data_dir data \
    --img_size 768 \
    --visualize
```

### 预测新图像
```bash
# 批量预测整个目录
bash predict_images.sh data/images

# 预测单张图像
bash predict_images.sh path/to/image.png
```

---

## 参数说明 / Parameter Descriptions

### 训练参数
- `--data_dir`: 数据目录路径
- `--img_size`: 图像尺寸（256, 512, 768等）
- `--epochs`: 训练轮数
- `--batch_size`: 批次大小
- `--lr`: 学习率
- `--model`: 模型类型（unet, unetplusplus, attention_unet, boundary_unet）

### 预测参数
- `--checkpoint`: 模型检查点路径
- `--model_type` / `--model`: 模型类型
- `--test_mode`: 测试集评估模式
- `--input`: 输入图像或目录路径
- `--visualize`: 生成可视化结果
- `--threshold`: 二值化阈值（0-1）

---

## 注意事项 / Notes

1. 所有Python脚本都支持 `--help` 参数查看完整选项:
   ```bash
   python train.py --help
   ```

2. 运行前请确保已激活虚拟环境:
   ```bash
   source venv/bin/activate
   ```

3. 多GPU训练需要设置 `CUDA_VISIBLE_DEVICES`:
   ```bash
   export CUDA_VISIBLE_DEVICES=0,1,2,3
   ```

4. Shell脚本需要执行权限:
   ```bash
   chmod +x *.sh
   ```

