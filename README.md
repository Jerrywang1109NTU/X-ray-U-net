# U-NET++ 细线分割项目

深度学习图像分割项目，支持4种模型架构（UNet, UNet++, Attention UNet, Boundary UNet），优化用于细线分割任务。

## 📁 项目结构

```
U-NET++/
├── docs/              # 📚 详细文档
├── runs/              # 运行结果
│   ├── train/        # 训练checkpoint
│   ├── pred/         # 预测结果
│   └── logs/         # TensorBoard日志
├── data/              # 数据集
├── checkpoints/       # 旧版checkpoint（向后兼容）
└── [训练/预测脚本]
```

## 🚀 快速开始

### 训练模型
```bash
# 多GPU训练（推荐）
bash train_4gpu.sh boundary_unet

# 单GPU训练
python train_wire.py --model boundary_unet --img_size 768 --epochs 300
```

### 预测
```bash
# 测试集评估
bash predict_test.sh

# 批量预测
bash predict_images.sh data/images
```

## 📚 完整文档

所有详细文档位于 `docs/` 目录：

- **[项目结构说明](docs/PROJECT_STRUCTURE.md)** - 完整的项目文件结构
- **[模型命令参考](docs/MODEL_COMMANDS.md)** - 所有4种模型的详细命令和参数
- **[脚本使用指南](docs/SCRIPTS_USAGE.md)** - 脚本对比和使用说明
- **[完整README](docs/README.md)** - 详细的项目介绍

## 🎯 支持的模型

| 模型 | 特点 | 推荐场景 |
|------|------|---------|
| UNet | 经典U型结构 | 通用分割 |
| UNet++ | 嵌套U型，多尺度 | 复杂边界 |
| Attention UNet | 注意力机制 | 目标大小变化大 |
| Boundary UNet | 边界检测 | **细线分割（推荐）** |

## ⚙️ 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (GPU训练)

查看 `requirements.txt` 了解完整依赖。

## 📊 新的目录结构

从本版本开始，所有运行结果统一管理：

- **训练checkpoint**: `runs/train/`
- **预测结果**: `runs/pred/`
- **TensorBoard日志**: `runs/logs/`
- **文档**: `docs/`

旧的 `checkpoints/` 和 `predictions/` 目录仍然兼容。

## 💡 主要脚本

| 脚本 | 功能 |
|------|------|
| `train_wire.py` | 单GPU训练 |
| `train_multi_gpu.py` | 多GPU训练 |
| `train_4gpu.sh` | 4-GPU快捷脚本 |
| `predict_wire.py` | 预测脚本 |
| `predict_multigpu.py` | 多GPU兼容预测 |
| `predict_test.sh` | 测试集评估 |
| `predict_images.sh` | 批量预测 |

---

更多详细信息请查看 `docs/` 目录中的文档。

