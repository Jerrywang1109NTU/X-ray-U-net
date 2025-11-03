# 评估功能使用指南 / Evaluation Guide

## ✅ 完成的功能

### 1. 独立评估脚本
位置: `evaluate_predictions.py` (项目根目录)

**功能特点:**
- ✅ 读取 `runs/pred` 中指定路径下的 mask
- ✅ 自动排除 comparison 文件
- ✅ 根据白色部分重合度计算准确率
- ✅ 支持多种评估指标（IoU, Dice, Precision, Recall, Accuracy, F1, Specificity）
- ✅ 生成详细报告（TXT + JSON格式）

### 2. 推理时间统计
在 `predict_multi_gpu.py` 中添加：
- ✅ 计算网络前向传播时间（不包括预处理和后处理）
- ✅ 使用 CUDA 同步确保准确计时
- ✅ 输出平均时间、标准差、最小/最大时间、FPS
- ✅ 保存到评估报告中

---

## 📖 使用方法

### 方法 1: 评估单个预测结果

```bash
# 激活虚拟环境
source venv/bin/activate

# 评估指定的预测结果
python evaluate_predictions.py \
    --pred_dir runs/pred/multi_gpu_boundary_unet_test_20251104_024614 \
    --gt_dir data/masks

# 使用自定义阈值
python evaluate_predictions.py \
    --pred_dir runs/pred/multi_gpu_unet_test_20251104_024558 \
    --gt_dir data/masks \
    --threshold 127

# 显示每张图片的详细结果
python evaluate_predictions.py \
    --pred_dir runs/pred/multi_gpu_attention_unet_20251104_023129 \
    --gt_dir data/masks \
    --detailed
```

### 方法 2: 批量评估所有预测结果

```bash
# 使用快捷脚本（会自动激活虚拟环境）
bash eval_all.sh
```

### 方法 3: 预测时带推理时间统计

```bash
source venv/bin/activate

# 在测试集上预测（会自动输出推理时间）
python predict_multi_gpu.py \
    --checkpoint runs/train/multi_gpu_boundary_unet_20251104_023745/best_dice.pth \
    --model_type boundary_unet \
    --test_mode \
    --input data/images \
    --img_size 768 \
    --visualize
```

---

## 📊 评估指标说明

### 重合度指标（最重要）

#### 1. **IoU (Intersection over Union)** - 交并比
- **定义**: TP / (TP + FP + FN)
- **含义**: 预测区域与真实区域的重合比例
- **范围**: 0-1，越高越好
- **推荐**: 这是最核心的重合度指标

#### 2. **Dice Coefficient** - Dice系数
- **定义**: 2×TP / (2×TP + FP + FN)
- **含义**: 另一个重合度指标，对小目标更敏感
- **范围**: 0-1，越高越好

### 其他指标

#### 3. **Precision** - 精确率
- 预测为白色的像素中，正确的比例
- 高 Precision = 少误报

#### 4. **Recall** - 召回率
- 真实白色像素中，被正确预测的比例
- 高 Recall = 少漏检

#### 5. **Accuracy** - 准确率
- 所有像素（黑+白）的总体正确率

#### 6. **F1 Score**
- Precision 和 Recall 的调和平均

#### 7. **Specificity**
- 黑色像素的正确识别率

---

## 📁 输出文件

### 评估输出 (runs/eval/)

1. **文本报告**: `eval_<pred_dir>_<timestamp>.txt`
```
======================================================================
预测结果评估报告 / PREDICTION EVALUATION REPORT
======================================================================
评估时间: 2025-11-04 02:56:11
预测目录: runs/pred/multi_gpu_boundary_unet_test_20251104_024614
成功评估: 14 张图片

平均指标:
----------------------------------------------------------------------
IOU         : 0.3453 ± 0.0166  (min: 0.3181, max: 0.3857)
DICE        : 0.5131 ± 0.0182  (min: 0.4827, max: 0.5567)
...
```

2. **JSON数据**: `eval_<pred_dir>_<timestamp>.json`
```json
{
  "evaluation_time": "2025-11-04 02:56:11",
  "prediction_directory": "runs/pred/...",
  "average_metrics": {...},
  "detailed_results": [...]
}
```

### 预测输出 (runs/pred/<model_name>_<timestamp>/)

```
runs/pred/multi_gpu_boundary_unet_test_20251104_024614/
├── masks/                     # 二值化mask
│   ├── 1_pred.png
│   ├── 2_pred.png
│   └── ...
├── probability_maps/          # (可选) 概率图
├── visualizations/            # (可选，--visualize) 可视化
└── evaluation_results.txt     # (test_mode) 评估报告
```

---

## ⏱️ 推理时间统计

`predict_multi_gpu.py` 现在会自动输出：

```
Inference Time Statistics (Network Only):
  - Total images: 14
  - Average time: 45.32 ms/image
  - Std dev: 2.15 ms
  - Min time: 42.18 ms
  - Max time: 51.23 ms
  - FPS: 22.06
```

**重要说明:**
- ✅ 只统计网络前向传播时间
- ✅ 不包括图像预处理（resize, normalize）
- ✅ 不包括后处理（sigmoid, threshold, resize back）
- ✅ 使用 `torch.cuda.synchronize()` 确保GPU操作完成后再计时

---

## 🔍 完整工作流程示例

### 步骤 1: 训练模型
```bash
python train_multi_gpu.py --model boundary_unet --img_size 768 --epochs 150 --batch_size 8
```

### 步骤 2: 在测试集上预测（带推理时间）
```bash
python predict_multi_gpu.py \
    --checkpoint runs/train/multi_gpu_boundary_unet_20251104_023745/best_dice.pth \
    --model_type boundary_unet \
    --test_mode \
    --input data/images \
    --img_size 768 \
    --visualize
```

输出:
- 预测masks
- 可视化结果
- 初步评估报告
- **推理时间统计** ⭐

### 步骤 3: 详细评估（可选）
```bash
python evaluate_predictions.py \
    --pred_dir runs/pred/multi_gpu_boundary_unet_test_<timestamp> \
    --gt_dir data/masks \
    --detailed
```

输出:
- 详细的评估报告
- JSON格式数据
- 每张图片的详细指标

---

## 📝 注意事项

### 文件名匹配
评估脚本支持多种命名格式：
- `xxx_pred.png` → 匹配 `xxx.png`
- `xxx_mask.png` → 匹配 `xxx.png`
- `xxx.png` → 匹配 `xxx.png`

### 尺寸匹配
如果预测和真实标签尺寸不同，脚本会自动resize预测结果。

### 阈值选择
- 默认阈值: 127 (0-255范围)
- 可根据需要调整
- 影响二值化结果

### 虚拟环境
记得激活虚拟环境：
```bash
source venv/bin/activate
```

或使用提供的脚本（会自动激活）。

---

## 🎯 快速参考

| 任务 | 命令 |
|------|------|
| 评估单个结果 | `python evaluate_predictions.py --pred_dir <path> --gt_dir data/masks` |
| 快速评估 | `bash eval_quick.sh <pred_dir_name>` |
| 批量评估 | `bash eval_all.sh` |
| 带推理时间的预测 | `python predict_multi_gpu.py --checkpoint <path> --model_type <type> --test_mode --img_size <size>` |

---

## ✨ 主要改进

1. ✅ **独立评估脚本**: 可以随时重新评估已有的预测结果
2. ✅ **推理时间统计**: 精确测量网络性能
3. ✅ **灵活的文件匹配**: 自动处理各种命名格式
4. ✅ **详细的报告**: TXT + JSON双格式
5. ✅ **批量处理**: 一键评估所有预测结果

---

生成时间: 2025-11-04
作者: AI Assistant

