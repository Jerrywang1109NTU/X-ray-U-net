#!/usr/bin/env python3
"""
评估预测结果脚本 / Prediction Evaluation Script
Evaluate prediction results by comparing with ground truth masks
根据白色像素重合度计算准确率（IoU, Dice, Precision, Recall等）

运行命令 / Run Commands:
# 评估各个模型的测试集预测结果 / Evaluate test set predictions for each model:

boundary_unet:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_boundary_unet_test_20251104_035051 --gt_dir data/masks --threshold 127 --detailed

attention_unet:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_attention_unet_test_20251104_024540 --gt_dir data/masks --threshold 127 --detailed

unet:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_unet_test_20251104_024558 --gt_dir data/masks --threshold 127 --detailed

unetplusplus:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_unetplusplus_test_20251104_024632 --gt_dir data/masks --threshold 127 --detailed


# 批量预测结果评估 / Batch prediction evaluation:

boundary_unet:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_boundary_unet_20251104_035051 --gt_dir data/masks

attention_unet:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_attention_unet_20251104_000728 --gt_dir data/masks

unet:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_unet_20251103_215559 --gt_dir data/masks

unetplusplus:
python evaluate_predictions.py --pred_dir runs/pred/multi_gpu_unetplusplus_20251104_000647 --gt_dir data/masks


# 或使用快捷脚本 / Or use shortcut scripts:
bash eval_quick.sh multi_gpu_boundary_unet_test_20251104_024614     # 快速评估单个结果
bash eval_all.sh                                                     # 批量评估所有预测结果

# 参数说明 / Parameter options:
# --pred_dir:  预测结果目录 / Prediction directory (required)
# --gt_dir:    Ground truth目录 / Ground truth directory (default: data/masks)
# --threshold: 二值化阈值 / Binarization threshold (default: 127)
# --detailed:  显示每张图片的详细结果 / Show detailed results for each image
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
import json
from datetime import datetime


def load_mask(mask_path, threshold=127):
    """
    加载mask并二值化
    Load mask and binarize
    """
    mask = Image.open(mask_path).convert('L')
    mask_np = (np.array(mask) > threshold).astype(np.uint8)
    return mask_np


def calculate_metrics(pred_mask, gt_mask):
    """
    计算评估指标
    Calculate evaluation metrics based on white pixel overlap
    
    Args:
        pred_mask: 预测mask (0/1 binary)
        gt_mask: 真实mask (0/1 binary)
    
    Returns:
        dict: 包含各种指标
    """
    # Flatten arrays
    pred_flat = pred_mask.flatten()
    gt_flat = gt_mask.flatten()
    
    # Calculate confusion matrix components
    tp = np.sum((pred_flat == 1) & (gt_flat == 1))  # True Positive (白色重合)
    fp = np.sum((pred_flat == 1) & (gt_flat == 0))  # False Positive (错误预测为白色)
    fn = np.sum((pred_flat == 0) & (gt_flat == 1))  # False Negative (漏检的白色)
    tn = np.sum((pred_flat == 0) & (gt_flat == 0))  # True Negative (正确的黑色)
    
    # Calculate metrics
    epsilon = 1e-8
    
    # IoU (Intersection over Union) - 重合度的核心指标
    iou = tp / (tp + fp + fn + epsilon)
    
    # Dice Coefficient - 另一个重合度指标
    dice = (2 * tp) / (2 * tp + fp + fn + epsilon)
    
    # Precision - 预测为白色的像素中，有多少是正确的
    precision = tp / (tp + fp + epsilon)
    
    # Recall (Sensitivity) - 真实白色像素中，有多少被正确预测
    recall = tp / (tp + fn + epsilon)
    
    # Accuracy - 总体准确率
    accuracy = (tp + tn) / (tp + tn + fp + fn + epsilon)
    
    # F1 Score
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)
    
    # Specificity - 黑色像素的正确率
    specificity = tn / (tn + fp + epsilon)
    
    return {
        'iou': float(iou),
        'dice': float(dice),
        'precision': float(precision),
        'recall': float(recall),
        'accuracy': float(accuracy),
        'f1': float(f1),
        'specificity': float(specificity),
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn)
    }


def evaluate_predictions(pred_dir, gt_dir, threshold=127, detailed=False):
    """
    评估预测结果
    Evaluate predictions against ground truth
    
    Args:
        pred_dir: 预测结果目录
        gt_dir: ground truth mask目录
        threshold: 二值化阈值
        detailed: 是否输出每张图片的详细结果
    """
    print(f"\n{'='*70}")
    print("预测结果评估 / PREDICTION EVALUATION")
    print(f"{'='*70}")
    print(f"预测目录 / Prediction directory: {pred_dir}")
    print(f"真实标签目录 / Ground truth directory: {gt_dir}")
    print(f"二值化阈值 / Threshold: {threshold}")
    print(f"{'='*70}\n")
    
    # 查找所有预测的mask文件
    pred_files = []
    valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp'}
    
    # 检查是否有masks子目录
    masks_subdir = os.path.join(pred_dir, 'masks')
    if os.path.exists(masks_subdir):
        search_dir = masks_subdir
        print(f"在masks子目录中查找预测结果...")
    else:
        search_dir = pred_dir
        print(f"在根目录中查找预测结果...")
    
    for f in os.listdir(search_dir):
        ext = os.path.splitext(f.lower())[1]
        # 排除comparison文件
        if ext in valid_extensions and 'comparison' not in f.lower():
            pred_files.append(f)
    
    pred_files.sort()
    
    if len(pred_files) == 0:
        print(f"❌ 在 {search_dir} 中未找到预测mask文件!")
        return
    
    print(f"找到 {len(pred_files)} 个预测文件\n")
    
    # 存储所有图片的指标
    all_metrics = []
    missing_gt = []
    error_files = []
    
    # 逐个评估
    for pred_file in tqdm(pred_files, desc='评估中'):
        try:
            # 加载预测mask
            pred_path = os.path.join(search_dir, pred_file)
            pred_mask = load_mask(pred_path, threshold)
            
            # 推断ground truth文件名
            # 处理各种命名格式: xxx_mask.png, xxx_pred.png, xxx.png
            gt_filename = pred_file
            for suffix in ['_mask', '_pred', '_prediction']:
                gt_filename = gt_filename.replace(suffix, '')
            
            # 尝试多种ground truth路径
            gt_paths = [
                os.path.join(gt_dir, gt_filename),
                os.path.join(gt_dir, os.path.splitext(pred_file)[0] + '.png'),
                os.path.join(gt_dir, pred_file)
            ]
            
            gt_path = None
            for path in gt_paths:
                if os.path.exists(path):
                    gt_path = path
                    break
            
            if gt_path is None:
                missing_gt.append(pred_file)
                continue
            
            # 加载ground truth mask
            gt_mask = load_mask(gt_path, threshold)
            
            # 检查尺寸是否匹配
            if pred_mask.shape != gt_mask.shape:
                # 尝试resize预测mask到ground truth的尺寸
                pred_mask_pil = Image.fromarray((pred_mask * 255).astype(np.uint8))
                pred_mask_pil = pred_mask_pil.resize((gt_mask.shape[1], gt_mask.shape[0]), Image.NEAREST)
                pred_mask = (np.array(pred_mask_pil) > 127).astype(np.uint8)
            
            # 计算指标
            metrics = calculate_metrics(pred_mask, gt_mask)
            metrics['filename'] = pred_file
            all_metrics.append(metrics)
            
        except Exception as e:
            error_files.append((pred_file, str(e)))
            continue
    
    # 计算统计信息
    if len(all_metrics) == 0:
        print("\n❌ 没有成功评估的图片!")
        return
    
    print(f"\n\n{'='*70}")
    print("评估结果 / EVALUATION RESULTS")
    print(f"{'='*70}")
    print(f"成功评估: {len(all_metrics)} 张图片")
    if missing_gt:
        print(f"缺少Ground Truth: {len(missing_gt)} 张图片")
    if error_files:
        print(f"处理错误: {len(error_files)} 张图片")
    print(f"{'='*70}\n")
    
    # 计算平均指标
    metric_names = ['iou', 'dice', 'precision', 'recall', 'accuracy', 'f1', 'specificity']
    
    print("平均指标 / Average Metrics:")
    print("-" * 70)
    avg_metrics = {}
    for metric_name in metric_names:
        values = [m[metric_name] for m in all_metrics]
        mean_val = np.mean(values)
        std_val = np.std(values)
        min_val = np.min(values)
        max_val = np.max(values)
        avg_metrics[metric_name] = {
            'mean': mean_val,
            'std': std_val,
            'min': min_val,
            'max': max_val
        }
        
        print(f"{metric_name.upper():12s}: {mean_val:.4f} ± {std_val:.4f}  "
              f"(min: {min_val:.4f}, max: {max_val:.4f})")
    
    print(f"{'='*70}\n")
    
    # 输出详细结果
    if detailed:
        print("\n详细结果 / Detailed Results:")
        print("-" * 70)
        print(f"{'文件名':<30} {'IoU':>8} {'Dice':>8} {'Precision':>10} {'Recall':>8}")
        print("-" * 70)
        # 按Dice系数排序
        all_metrics_sorted = sorted(all_metrics, key=lambda x: x['dice'], reverse=True)
        for m in all_metrics_sorted:
            print(f"{m['filename']:<30} {m['iou']:>8.4f} {m['dice']:>8.4f} "
                  f"{m['precision']:>10.4f} {m['recall']:>8.4f}")
        print(f"{'='*70}\n")
    
    # 保存结果到文件
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    eval_dir = 'runs/eval'
    os.makedirs(eval_dir, exist_ok=True)
    
    # 生成简短的预测目录名
    pred_dir_name = os.path.basename(os.path.normpath(pred_dir))
    results_file = os.path.join(eval_dir, f'eval_{pred_dir_name}_{timestamp}.txt')
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("预测结果评估报告 / PREDICTION EVALUATION REPORT\n")
        f.write("="*70 + "\n")
        f.write(f"评估时间 / Evaluation time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"预测目录 / Prediction directory: {pred_dir}\n")
        f.write(f"真实标签目录 / Ground truth directory: {gt_dir}\n")
        f.write(f"成功评估 / Successfully evaluated: {len(all_metrics)} images\n")
        f.write(f"二值化阈值 / Threshold: {threshold}\n")
        f.write("="*70 + "\n\n")
        
        f.write("平均指标 / Average Metrics:\n")
        f.write("-"*70 + "\n")
        for metric_name in metric_names:
            stats = avg_metrics[metric_name]
            f.write(f"{metric_name.upper():12s}: {stats['mean']:.4f} ± {stats['std']:.4f}  "
                   f"(min: {stats['min']:.4f}, max: {stats['max']:.4f})\n")
        f.write("="*70 + "\n\n")
        
        # 详细结果
        f.write("详细结果 / Detailed Results:\n")
        f.write("-"*70 + "\n")
        f.write(f"{'文件名':<30} {'IoU':>8} {'Dice':>8} {'Precision':>10} {'Recall':>8}\n")
        f.write("-"*70 + "\n")
        for m in sorted(all_metrics, key=lambda x: x['dice'], reverse=True):
            f.write(f"{m['filename']:<30} {m['iou']:>8.4f} {m['dice']:>8.4f} "
                   f"{m['precision']:>10.4f} {m['recall']:>8.4f}\n")
        
        if missing_gt:
            f.write("\n\n缺少Ground Truth的文件:\n")
            for fname in missing_gt:
                f.write(f"  - {fname}\n")
        
        if error_files:
            f.write("\n\n处理错误的文件:\n")
            for fname, err in error_files:
                f.write(f"  - {fname}: {err}\n")
    
    # 保存JSON格式
    json_file = os.path.join(eval_dir, f'eval_{pred_dir_name}_{timestamp}.json')
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump({
            'evaluation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'prediction_directory': pred_dir,
            'ground_truth_directory': gt_dir,
            'threshold': threshold,
            'num_evaluated': len(all_metrics),
            'num_missing_gt': len(missing_gt),
            'num_errors': len(error_files),
            'average_metrics': avg_metrics,
            'detailed_results': all_metrics
        }, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 评估报告已保存:")
    print(f"  - 文本报告: {results_file}")
    print(f"  - JSON数据: {json_file}\n")
    
    return avg_metrics, all_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='评估预测结果 / Evaluate Prediction Results')
    
    parser.add_argument('--pred_dir', type=str, required=True,
                       help='预测结果目录 / Prediction directory (e.g., runs/pred/multi_gpu_unet_xxx)')
    parser.add_argument('--gt_dir', type=str, default='data/masks',
                       help='Ground truth masks目录 / Ground truth directory (default: data/masks)')
    parser.add_argument('--threshold', type=int, default=127,
                       help='二值化阈值 / Binarization threshold (default: 127)')
    parser.add_argument('--detailed', action='store_true',
                       help='输出每张图片的详细结果 / Show detailed results for each image')
    
    args = parser.parse_args()
    
    # 检查目录是否存在
    if not os.path.exists(args.pred_dir):
        print(f"❌ 预测目录不存在: {args.pred_dir}")
        sys.exit(1)
    
    if not os.path.exists(args.gt_dir):
        print(f"❌ Ground truth目录不存在: {args.gt_dir}")
        sys.exit(1)
    
    # 运行评估
    evaluate_predictions(args.pred_dir, args.gt_dir, args.threshold, args.detailed)

