# 评估功能使用说明

## 📁 文件结构

```
U-NET++/
├── evaluate_predictions.py    # 评估脚本（与训练脚本同级）
├── eval_all.sh                # 批量评估脚本
├── eval_quick.sh              # 快速评估脚本
├── train_multi_gpu.py         # 训练脚本
├── predict_multi_gpu.py       # 预测脚本（带推理时间统计）
└── runs/
    ├── train/                 # 训练结果
    ├── pred/                  # 预测结果
    └── eval/                  # 评估结果（自动生成）
        ├── eval_xxx.txt       # 评估报告
        └── eval_xxx.json      # 评估数据
```

## 🚀 快速使用

### 1. 评估单个预测结果

```bash
# 激活虚拟环境
source venv/bin/activate

# 评估
python evaluate_predictions.py \
    --pred_dir runs/pred/multi_gpu_boundary_unet_test_20251104_024614 \
    --gt_dir data/masks
```

### 2. 快速评估（自动补全路径）

```bash
# 查看可用的预测目录
bash eval_quick.sh

# 评估指定目录
bash eval_quick.sh multi_gpu_boundary_unet_test_20251104_024614
```

### 3. 批量评估所有预测结果

```bash
bash eval_all.sh
```

## 📊 评估指标

评估脚本会计算以下指标（基于白色像素重合度）：

- **IoU**: 交并比（最重要的重合度指标）
- **Dice**: Dice系数（对小目标敏感）
- **Precision**: 精确率（少误报）
- **Recall**: 召回率（少漏检）
- **Accuracy**: 总体准确率
- **F1 Score**: 精确率和召回率的调和平均
- **Specificity**: 特异性

## 📁 输出结果

评估结果自动保存在 `runs/eval/` 目录：

```
runs/eval/
├── eval_multi_gpu_unet_xxx_20251104_xxx.txt     # 文本报告
└── eval_multi_gpu_unet_xxx_20251104_xxx.json    # JSON数据
```

## ⏱️ 推理时间统计

使用 `predict_multi_gpu.py` 进行预测时，会自动统计网络推理时间：

```bash
python predict_multi_gpu.py \
    --checkpoint runs/train/xxx/best_dice.pth \
    --model_type boundary_unet \
    --test_mode \
    --img_size 768
```

输出会包含：
- 平均推理时间（毫秒/张）
- FPS（每秒处理帧数）
- 最小/最大时间
- 标准差

**注意**: 推理时间只包括网络前向传播，不包括预处理和后处理。

## 📖 完整文档

更详细的使用说明请查看：
- `EVALUATION_GUIDE.md` - 完整评估功能指南
- `UPDATES_SUMMARY.md` - 功能更新总结

## 💡 常见用法

### 完整工作流程

```bash
# 1. 训练模型
python train_multi_gpu.py --model boundary_unet --img_size 768 --epochs 150

# 2. 测试集预测（带推理时间）
python predict_multi_gpu.py \
    --checkpoint runs/train/xxx/best_dice.pth \
    --model_type boundary_unet \
    --test_mode \
    --img_size 768 \
    --visualize

# 3. 评估预测结果
bash eval_quick.sh <pred_dir_name>
```

### 参数说明

#### evaluate_predictions.py 参数

- `--pred_dir`: 预测结果目录（必需）
- `--gt_dir`: Ground truth目录（默认: data/masks）
- `--threshold`: 二值化阈值（默认: 127）
- `--detailed`: 显示每张图片的详细结果

#### 示例

```bash
# 基本用法
python evaluate_predictions.py --pred_dir runs/pred/xxx

# 自定义阈值和详细输出
python evaluate_predictions.py \
    --pred_dir runs/pred/xxx \
    --gt_dir data/masks \
    --threshold 127 \
    --detailed
```

## ✅ 特点

1. **简化结构**: 评估脚本与训练脚本同级，更易于访问
2. **自动排除**: 自动排除 comparison 文件
3. **灵活匹配**: 自动处理各种文件命名格式
4. **详细报告**: TXT + JSON 双格式输出
5. **推理时间**: 精确测量网络性能

---

**更新时间**: 2025-11-04  
**状态**: ✅ 可用

