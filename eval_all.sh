#!/bin/bash
# 批量评估所有预测结果脚本
# Batch evaluation script for all predictions

# 激活虚拟环境（如果存在）
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo "========================================"
echo "批量评估预测结果 / Batch Evaluation"
echo "========================================"

# 查找所有预测目录
PRED_DIRS=$(find runs/pred -maxdepth 1 -type d -name "multi_gpu_*" 2>/dev/null | sort)

if [ -z "$PRED_DIRS" ]; then
    echo "❌ 未找到预测结果目录"
    exit 1
fi

echo "找到以下预测目录:"
echo "$PRED_DIRS" | nl
echo ""

# 询问是否继续
read -p "是否评估所有目录? (y/n): " CONFIRM
if [ "$CONFIRM" != "y" ] && [ "$CONFIRM" != "Y" ]; then
    echo "已取消"
    exit 0
fi

# 逐个评估
for DIR in $PRED_DIRS; do
    echo ""
    echo "========================================"
    echo "评估: $DIR"
    echo "========================================"
    python evaluate_predictions.py \
        --pred_dir "$DIR" \
        --gt_dir data/masks \
        --threshold 127
done

echo ""
echo "========================================"
echo "✓ 所有评估完成!"
echo "========================================"
echo "结果保存在: runs/eval/"

