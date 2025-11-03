# 项目结构说明 / Project Structure

## 📁 目录结构

```
U-NET++/
├── 📂 data/                          # 数据集目录
│   ├── images/                       # 原始图像 (44张)
│   ├── masks/                        # 标注掩码 (44张)
│   ├── train.txt                     # 训练集列表
│   ├── val.txt                       # 验证集列表
│   └── test.txt                      # 测试集列表
│
├── 📂 runs/                          # 运行结果（新）⭐
│   ├── train/                        # 训练checkpoint
│   │   ├── wire_*/                   # Wire训练结果
│   │   └── multi_gpu_*/              # Multi-GPU训练结果
│   ├── pred/                         # 预测结果
│   │   ├── wire_*/                   # Wire预测结果
│   │   └── multigpu_*/               # Multi-GPU预测结果
│   └── logs/                         # TensorBoard日志
│       ├── wire_*/                   # Wire训练日志
│       └── multi_gpu_*/              # Multi-GPU训练日志
│
├── 📂 checkpoints/                   # 旧版checkpoint（兼容）
│   ├── wire_boundary_unet_*/         # Boundary UNet 模型
│   └── multi_gpu_unet_*/             # Multi-GPU UNet 模型
│
├── 📂 predictions/                   # 旧版预测结果（兼容）
│   └── test_eval_*/                  # 测试集评估结果
│
├── 📂 docs/                          # 📚 文档目录（新）⭐
│   ├── README.md                     # 详细项目文档
│   ├── MODEL_COMMANDS.md             # 模型命令参考
│   ├── SCRIPTS_USAGE.md              # 脚本使用指南
│   └── PROJECT_STRUCTURE.md          # 本文件
│
├── 🐍 训练脚本 / Training Scripts
│   ├── train_wire.py                 # 单GPU训练（支持4种模型）
│   ├── train_multi_gpu.py            # 多GPU训练（支持4种模型）⭐
│   └── train_4gpu.sh                 # 4-GPU训练快捷脚本
│
├── 🔍 预测脚本 / Prediction Scripts
│   ├── predict_wire.py               # 预测脚本（支持4种模型）
│   ├── predict_multigpu.py           # 增强预测（兼容多GPU模型）
│   ├── predict_test.sh               # 测试集评估快捷脚本
│   └── predict_images.sh             # 批量预测快捷脚本
│
├── 🧩 核心模块 / Core Modules
│   ├── model.py                      # UNet 模型定义
│   ├── model_advanced.py             # 高级模型（UNet++, Attention, Boundary）
│   └── dataset.py                    # 数据加载器
│
├── 📚 文档 / Documentation
│   ├── README.md                     # 项目主文档
│   ├── MODEL_COMMANDS.md             # 模型命令快速参考 ⭐
│   ├── SCRIPTS_USAGE.md              # 脚本使用指南 ⭐
│   └── PROJECT_STRUCTURE.md          # 本文件
│
└── ⚙️ 配置 / Configuration
    └── requirements.txt              # Python 依赖包
```

## 🎯 核心文件说明

### 训练脚本

| 文件 | 功能 | 推荐场景 |
|------|------|---------|
| `train_wire.py` | 单GPU训练，支持4种模型 | 单GPU环境 |
| `train_multi_gpu.py` | 多GPU训练，支持4种模型 | 多GPU环境（推荐） |
| `train_4gpu.sh` | 快捷启动脚本 | 快速训练 |

### 预测脚本

| 文件 | 功能 | 推荐场景 |
|------|------|---------|
| `predict_wire.py` | 完整预测功能 | 通用预测 |
| `predict_multigpu.py` | 兼容多GPU训练的模型 | 使用多GPU训练的模型 |
| `predict_test.sh` | 测试集评估 | 模型评估 |
| `predict_images.sh` | 批量预测 | 生产环境 |

### 模型定义

| 文件 | 内容 |
|------|------|
| `model.py` | UNet 基础模型 |
| `model_advanced.py` | UNet++, Attention UNet, Boundary UNet |
| `dataset.py` | 数据加载和预处理 |

## 🚀 快速使用

### 训练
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

## 📊 数据集信息

- **总图像数**: 44 张
- **图像尺寸**: 变化（建议训练时resize到512或768）
- **任务**: 细线分割
- **分割类别**: 二分类（线/背景）

## 🗂️ 训练结果

### 目录说明

**新版本（推荐）**:
- 训练checkpoint: `runs/train/`
- 预测结果: `runs/pred/`
- TensorBoard日志: `runs/logs/`
- 文档: `docs/`

**旧版本（向后兼容）**:
- 训练checkpoint: `checkpoints/`
- 预测结果: `predictions/`
- TensorBoard日志: `runs/`

所有脚本会优先使用新位置，同时保持对旧位置的兼容。

### 已有模型（旧位置）

1. **Boundary UNet** (`checkpoints/wire_boundary_unet_20251103_211231/`)
   - 训练轮数: 100 epochs
   - 保存的检查点: best_dice.pth, best_iou.pth, best_loss.pth

2. **Multi-GPU UNet** (`checkpoints/multi_gpu_unet_20251103_215559/`)
   - 训练轮数: 140 epochs
   - 保存的检查点: best_dice.pth, best_loss.pth

## 📖 文档说明

所有文档位于 `docs/` 目录：

- **README.md**: 项目整体介绍和快速开始（详细版）
- **MODEL_COMMANDS.md**: 所有4种模型的详细命令和参数说明
- **SCRIPTS_USAGE.md**: 脚本使用指南和对比
- **PROJECT_STRUCTURE.md**: 项目文件结构说明（本文件）

根目录的 `README.md` 是简化版，指向 `docs/` 目录获取详细信息。

## 🔧 环境要求

查看 `requirements.txt` 了解完整依赖列表。

主要依赖：
- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (GPU训练)
- torchvision
- numpy, PIL, matplotlib, tqdm

## 💡 使用建议

1. **新手**: 从 `bash train_4gpu.sh boundary_unet` 开始
2. **有经验**: 直接使用 `train_multi_gpu.py` 自定义参数
3. **调试**: 使用 `train_wire.py` 单GPU训练
4. **生产**: 使用 shell 脚本批量处理

## 📝 注意事项

- ✅ 所有数据、模型、预测结果都已保留
- ✅ 新的目录结构更加清晰和统一
- ✅ 保持对旧目录的向后兼容
- ✅ 所有文档统一放在 `docs/` 目录
- ✅ 虚拟环境 `venv/` 保持不变

## 🔄 目录结构变更

| 内容 | 旧位置 | 新位置 |
|------|--------|--------|
| 训练checkpoint | `checkpoints/` | `runs/train/` ⭐ |
| 预测结果 | `predictions/` | `runs/pred/` ⭐ |
| TensorBoard日志 | `runs/` | `runs/logs/` ⭐ |
| 文档 | 根目录 | `docs/` ⭐ |

---

更多详细信息请查看：
- 模型命令: `docs/MODEL_COMMANDS.md`
- 脚本使用: `docs/SCRIPTS_USAGE.md`
- 详细README: `docs/README.md`

