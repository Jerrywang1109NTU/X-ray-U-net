# 目录结构重构说明 / Directory Restructure Guide

## 📋 变更概述

为了更好地管理项目文件，我们重新组织了目录结构，使其更加清晰和规范。

## 🔄 主要变更

### 1. 训练Checkpoint位置

**之前**: `checkpoints/`
```
checkpoints/
├── wire_boundary_unet_20251103_211231/
└── multi_gpu_unet_20251103_215559/
```

**现在**: `runs/train/`
```
runs/train/
├── wire_boundary_unet_20251103_211231/
│   ├── best_dice.pth
│   ├── best_iou.pth
│   ├── best_loss.pth
│   └── config.txt
└── multi_gpu_unet_20251103_215559/
    ├── best_dice.pth
    ├── best_loss.pth
    └── config.txt
```

### 2. 预测结果位置

**之前**: `predictions/` (根目录)
```
predictions/
├── test_eval_20251103_213229/
└── predictions_20251103_220359/
```

**现在**: `runs/pred/`
```
runs/pred/
├── wire_test_20251103_213229/
├── wire_20251103_220359/
├── multigpu_test_20251103_213229/
└── multigpu_20251103_220359/
```

### 3. TensorBoard日志位置

**之前**: `runs/` (直接在根目录下)
```
runs/
├── wire_boundary_unet_20251103_211231/
└── multi_gpu_20251103_215559/
```

**现在**: `runs/logs/`
```
runs/logs/
├── wire_boundary_unet_20251103_211231/
└── multi_gpu_unet_20251103_215559/
```

### 4. 文档位置

**之前**: 根目录
```
U-NET++/
├── README.md
├── MODEL_COMMANDS.md
├── SCRIPTS_USAGE.md
└── PROJECT_STRUCTURE.md
```

**现在**: `docs/`
```
U-NET++/
├── README.md (简化版，指向docs/)
└── docs/
    ├── README.md (详细版)
    ├── MODEL_COMMANDS.md
    ├── SCRIPTS_USAGE.md
    ├── PROJECT_STRUCTURE.md
    └── DIRECTORY_RESTRUCTURE.md (本文件)
```

## 📁 新的统一目录结构

```
U-NET++/
├── runs/                    # 所有运行结果 ⭐
│   ├── train/              # 训练checkpoint
│   │   ├── wire_*/
│   │   └── multi_gpu_*/
│   ├── pred/               # 预测结果
│   │   ├── wire_*/
│   │   └── multigpu_*/
│   └── logs/               # TensorBoard日志
│       ├── wire_*/
│       └── multi_gpu_*/
│
├── docs/                   # 所有文档 ⭐
│   ├── README.md
│   ├── MODEL_COMMANDS.md
│   ├── SCRIPTS_USAGE.md
│   ├── PROJECT_STRUCTURE.md
│   └── DIRECTORY_RESTRUCTURE.md
│
├── data/                   # 数据集（不变）
│   ├── images/
│   ├── masks/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
│
├── checkpoints/            # 旧版checkpoint（向后兼容）
├── predictions/            # 旧版预测（向后兼容）
│
└── [训练/预测脚本]
```

## 🔧 代码修改

### 训练脚本

#### `train_wire.py`
```python
# 之前
save_dir = os.path.join('checkpoints', f'wire_{args.model}_{timestamp}')
writer = SummaryWriter(os.path.join('runs', f'wire_{args.model}_{timestamp}'))

# 现在
save_dir = os.path.join('runs', 'train', f'wire_{args.model}_{timestamp}')
writer = SummaryWriter(os.path.join('runs', 'logs', f'wire_{args.model}_{timestamp}'))
```

#### `train_multi_gpu.py`
```python
# 之前
save_dir = os.path.join('checkpoints', f'multi_gpu_{args.model}_{timestamp}')
writer = SummaryWriter(os.path.join('runs', f'multi_gpu_{args.model}_{timestamp}'))

# 现在
save_dir = os.path.join('runs', 'train', f'multi_gpu_{args.model}_{timestamp}')
writer = SummaryWriter(os.path.join('runs', 'logs', f'multi_gpu_{args.model}_{timestamp}'))
```

### 预测脚本

#### `predict_wire.py`
```python
# 批量预测
# 之前
args.output_dir = f'predictions_wire_{timestamp}'

# 现在
args.output_dir = os.path.join('runs', 'pred', f'wire_{timestamp}')

# 测试集评估
# 之前
output_dir = os.path.join(args.output_dir, 'test_predictions')

# 现在
output_dir = os.path.join('runs', 'pred', f'wire_test_{timestamp}')
```

#### `predict_multigpu.py`
```python
# 批量预测
# 之前
args.output_dir = f'predictions_{timestamp}'

# 现在
args.output_dir = os.path.join('runs', 'pred', f'multigpu_{timestamp}')

# 测试集评估
# 之前
output_dir = os.path.join(args.output_dir or 'predictions', f'test_eval_{timestamp}')

# 现在
output_dir = os.path.join('runs', 'pred', f'multigpu_test_{timestamp}')
```

### Shell脚本

#### `predict_test.sh` 和 `predict_images.sh`
```bash
# 之前
CHECKPOINT=$(find checkpoints -name "best_dice.pth" -type f | sort -r | head -1)

# 现在（向后兼容）
CHECKPOINT=$(find runs/train -name "best_dice.pth" -type f 2>/dev/null | sort -r | head -1)
if [ -z "$CHECKPOINT" ]; then
    CHECKPOINT=$(find checkpoints -name "best_dice.pth" -type f 2>/dev/null | sort -r | head -1)
fi
```

## ✅ 向后兼容性

所有脚本都保持对旧目录的兼容：

1. **Shell脚本**会先查找新位置 (`runs/train/`)，如果没找到再查找旧位置 (`checkpoints/`)
2. **旧的checkpoint和预测结果**仍然可用
3. **不需要手动迁移**旧文件，新训练会自动使用新位置

## 🎯 优势

### 1. 更清晰的组织
- 所有运行结果集中在 `runs/` 目录
- 文档集中在 `docs/` 目录
- 根目录更简洁

### 2. 更好的管理
- 训练/预测/日志分开存放
- 易于备份和清理
- 便于版本控制

### 3. 标准化
- 遵循深度学习项目常见结构
- 与TensorBoard等工具集成更好
- 更专业的项目布局

## 📊 TensorBoard使用

### 之前
```bash
tensorboard --logdir runs --port 6006
```
查看所有日志（包含训练和其他）

### 现在
```bash
# 只查看训练日志（推荐）
tensorboard --logdir runs/logs --port 6006

# 或者分别查看
tensorboard --logdir runs/logs/wire_* --port 6006    # Wire训练
tensorboard --logdir runs/logs/multi_gpu_* --port 6006  # Multi-GPU训练
```

## 🗑️ 清理旧文件（可选）

如果您确认不再需要旧位置的文件，可以清理：

```bash
# ⚠️ 注意：确认备份后再执行！

# 移动旧checkpoint到新位置
mv checkpoints/wire_* runs/train/
mv checkpoints/multi_gpu_* runs/train/

# 移动旧预测结果
mv predictions/* runs/pred/

# 删除空目录
rmdir checkpoints predictions

# 移动旧TensorBoard日志
find runs -maxdepth 1 -type d -name "wire_*" -exec mv {} runs/logs/ \;
find runs -maxdepth 1 -type d -name "multi_gpu_*" -exec mv {} runs/logs/ \;
```

## 📝 迁移检查清单

- [x] 修改 `train_wire.py` 中的路径
- [x] 修改 `train_multi_gpu.py` 中的路径
- [x] 修改 `predict_wire.py` 中的路径
- [x] 修改 `predict_multigpu.py` 中的路径
- [x] 修改 `predict_test.sh` 中的checkpoint查找
- [x] 修改 `predict_images.sh` 中的checkpoint查找
- [x] 移动文档到 `docs/` 目录
- [x] 创建新的根目录 `README.md`
- [x] 更新所有文档中的路径引用
- [x] 验证Python脚本语法
- [x] 保持向后兼容性

## 🚀 后续使用

### 新训练
```bash
# 自动使用新目录结构
bash train_4gpu.sh boundary_unet
# checkpoint保存到: runs/train/multi_gpu_boundary_unet_*/
# 日志保存到: runs/logs/multi_gpu_boundary_unet_*/
```

### 新预测
```bash
# 自动从新位置查找checkpoint并保存结果
bash predict_test.sh
# 结果保存到: runs/pred/multigpu_test_*/
```

### 查看文档
```bash
# 所有文档在docs/目录
ls docs/
cat docs/README.md
cat docs/MODEL_COMMANDS.md
```

## 💡 建议

1. **新项目从现在开始**会自动使用新结构
2. **旧结果保持不变**，仍然可用
3. **逐步迁移**旧文件（可选）
4. **定期清理** `runs/` 目录中不需要的结果

---

更多信息请查看：
- [项目结构](PROJECT_STRUCTURE.md)
- [脚本使用指南](SCRIPTS_USAGE.md)
- [模型命令参考](MODEL_COMMANDS.md)

