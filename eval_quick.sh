#!/bin/bash
# 快速评估指定预测结果
# Quick evaluation for specified prediction directory

# 激活虚拟环境
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# 检查参数
if [ $# -eq 0 ]; then
    echo "使用方法 / Usage:"
    echo "  bash eval_quick.sh <pred_dir_name>"
    echo ""
    echo "示例 / Examples:"
    echo "  bash eval_quick.sh multi_gpu_boundary_unet_test_20251104_024614"
    echo "  bash eval_quick.sh multi_gpu_unet_test_20251104_024558"
    echo ""
    echo "可用的预测目录 / Available prediction directories:"
    find runs/pred -maxdepth 1 -type d -name "multi_gpu_*" 2>/dev/null | sed 's|runs/pred/||' | sort | nl
    exit 1
fi

PRED_DIR_NAME="$1"
PRED_DIR="runs/pred/$PRED_DIR_NAME"

# 检查目录是否存在
if [ ! -d "$PRED_DIR" ]; then
    echo "❌ 预测目录不存在: $PRED_DIR"
    echo ""
    echo "可用的预测目录:"
    find runs/pred -maxdepth 1 -type d -name "multi_gpu_*" 2>/dev/null | sed 's|runs/pred/||' | sort | nl
    exit 1
fi

# 运行评估
echo "========================================"
echo "评估预测结果"
echo "========================================"
echo "预测目录: $PRED_DIR"
echo ""

python evaluate_predictions.py \
    --pred_dir "$PRED_DIR" \
    --gt_dir data/masks \
    --threshold 127 \
    --detailed

echo ""
echo "✓ 评估完成！"
echo "详细报告已保存在 runs/eval/ 目录"

