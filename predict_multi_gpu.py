#!/usr/bin/env python3
"""
Enhanced Prediction Script
Compatible with multi-GPU trained models and advanced architectures

运行命令 / Run Command:
# 测试集评估 / Test set evaluation:
attention_unet:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_attention_unet_20251104_000728/best_dice.pth --model_type attention_unet --test_mode --input data/images --img_size 768 --visualize

unet:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_unet_20251103_215559/best_dice.pth --model_type unet --input data/images --test_mode --img_size 512 --visualize

boundary_unet:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_boundary_unet_20251104_023745/best_dice.pth --model_type boundary_unet --input data/images --test_mode --img_size 768 --visualize

unetplusplus:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_unetplusplus_20251104_000647/best_dice.pth --model_type unetplusplus --input data/images --test_mode --img_size 768 --visualize


# 批量预测 / Batch prediction:
attention_unet:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_attention_unet_20251104_000728/best_dice.pth --model_type attention_unet --input data/images --img_size 768 --visualize

unet:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_unet_20251103_215559/best_dice.pth --model_type unet --input data/images --img_size 512 --visualize

boundary_unet:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_boundary_unet_20251104_023745/best_dice.pth --model_type boundary_unet --input data/images --img_size 768 --visualize

unetplusplus:
python predict_multi_gpu.py --checkpoint runs/train/multi_gpu_unetplusplus_20251104_000647/best_dice.pth --model_type unetplusplus --input data/images --img_size 768 --visualize

或使用脚本 / Or use scripts:
bash predict_test.sh      # 测试集评估
bash predict_images.sh data/images  # 批量预测
"""
import os
import torch
import numpy as np
from PIL import Image
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime
import time

from model import UNet
try:
    from model_advanced import UNetPlusPlus, AttentionUNet, BoundaryUNet
    ADVANCED_MODELS = True
except:
    ADVANCED_MODELS = False


def load_model(checkpoint_path, model_type='unet', device='cuda'):
    """
    Load trained model (compatible with DataParallel models)
    """
    print(f"Loading model from: {checkpoint_path}")
    
    # Create model
    if model_type == 'unet':
        model = UNet(n_channels=3, n_classes=1, bilinear=False)
    elif model_type == 'unetplusplus' and ADVANCED_MODELS:
        model = UNetPlusPlus(in_channels=3, n_classes=1, deep_supervision=False)
    elif model_type == 'attention_unet' and ADVANCED_MODELS:
        model = AttentionUNet(in_channels=3, n_classes=1)
    elif model_type == 'boundary_unet' and ADVANCED_MODELS:
        model = BoundaryUNet(in_channels=3, n_classes=1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model_state_dict']
    
    # Handle DataParallel models (remove 'module.' prefix)
    if list(state_dict.keys())[0].startswith('module.'):
        print("  Detected DataParallel model, removing 'module.' prefix...")
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    print(f"✓ Model loaded successfully!")
    if 'epoch' in checkpoint:
        print(f"  Epoch: {checkpoint['epoch']}")
    if 'num_gpus' in checkpoint:
        print(f"  Trained with: {checkpoint['num_gpus']} GPU(s)")
    if 'val_metrics' in checkpoint:
        metrics = checkpoint['val_metrics']
        print(f"  Validation Metrics:")
        for k, v in metrics.items():
            print(f"    {k.capitalize()}: {v:.4f}")
    
    return model


def preprocess_image(image_path, img_size=(512, 512)):
    """Preprocess input image"""
    image = Image.open(image_path).convert('RGB')
    original_size = image.size  # (width, height)
    
    # Resize
    image_resized = image.resize(img_size, Image.BILINEAR)
    
    # Convert to numpy array and normalize
    image_np = np.array(image_resized) / 255.0
    
    # Convert to tensor (CHW format)
    image_tensor = torch.from_numpy(image_np.transpose((2, 0, 1))).float()
    image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
    
    return image_tensor, image, original_size


def postprocess_mask(output, original_size, threshold=0.5):
    """Postprocess prediction output"""
    # Handle boundary_unet output (returns tuple)
    if isinstance(output, tuple):
        output = output[0]  # Use segmentation output
    
    # Apply sigmoid and binarize
    mask_prob = torch.sigmoid(output).squeeze().cpu().numpy()
    mask_binary = (mask_prob > threshold).astype(np.uint8) * 255
    
    # Resize to original size
    mask_pil = Image.fromarray(mask_binary, mode='L')
    mask_original = mask_pil.resize(original_size, Image.NEAREST)
    
    # Also return probability map resized
    mask_prob_uint8 = (mask_prob * 255).astype(np.uint8)
    mask_prob_pil = Image.fromarray(mask_prob_uint8, mode='L')
    mask_prob_original = mask_prob_pil.resize(original_size, Image.BILINEAR)
    
    return mask_prob, mask_original, mask_prob_original


def predict_single_image(model, image_path, device, img_size=(512, 512), threshold=0.5):
    """Predict single image"""
    # Preprocess
    image_tensor, original_image, original_size = preprocess_image(image_path, img_size)
    image_tensor = image_tensor.to(device)
    
    # Predict (measure inference time only)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    start_time = time.time()
    
    with torch.no_grad():
        output = model(image_tensor)
    
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    inference_time = time.time() - start_time
    
    # Postprocess
    mask_prob, mask_binary, mask_prob_original = postprocess_mask(output, original_size, threshold)
    
    return original_image, mask_prob, mask_binary, mask_prob_original, inference_time


def visualize_prediction(image, mask_prob, mask_binary, save_path=None, show_overlay=True):
    """Visualize prediction results"""
    if show_overlay:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=14)
    axes[0].axis('off')
    
    # Prediction mask (probability map)
    im1 = axes[1].imshow(mask_prob, cmap='hot', vmin=0, vmax=1)
    axes[1].set_title('Probability Map', fontsize=14)
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    
    # Binary mask
    axes[2].imshow(mask_binary, cmap='gray')
    axes[2].set_title('Binary Prediction', fontsize=14)
    axes[2].axis('off')
    
    # Overlay
    if show_overlay:
        overlay = np.array(image).copy()
        mask_binary_np = np.array(mask_binary) > 127
        overlay[mask_binary_np] = overlay[mask_binary_np] * 0.5 + np.array([255, 0, 0]) * 0.5
        axes[3].imshow(overlay.astype(np.uint8))
        axes[3].set_title('Overlay (Red)', fontsize=14)
        axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    else:
        plt.show()
    
    plt.close()


def predict_batch(args):
    """Batch prediction on images or directory"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    
    # Load model
    model = load_model(args.checkpoint, args.model_type, device)
    
    # Create output directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.output_dir is None:
        args.output_dir = os.path.join('runs', 'pred', f'multi_gpu_{args.model_type}_{timestamp}')
    
    os.makedirs(args.output_dir, exist_ok=True)
    masks_dir = os.path.join(args.output_dir, 'masks')
    prob_dir = os.path.join(args.output_dir, 'probability_maps')
    viz_dir = os.path.join(args.output_dir, 'visualizations')
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(prob_dir, exist_ok=True)
    if args.visualize:
        os.makedirs(viz_dir, exist_ok=True)
    
    # Get input image list
    if os.path.isfile(args.input):
        # Single image
        image_paths = [args.input]
    elif os.path.isdir(args.input):
        # All images in directory
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
        image_paths = [
            os.path.join(args.input, f) 
            for f in os.listdir(args.input)
            if os.path.splitext(f.lower())[1] in valid_extensions
        ]
        image_paths.sort()
    else:
        raise ValueError(f"Invalid input path: {args.input}")
    
    if len(image_paths) == 0:
        print("❌ No image files found!")
        return
    
    print(f"\n{'='*60}")
    print(f"Found {len(image_paths)} images")
    print(f"Image size: {args.img_size}×{args.img_size}")
    print(f"Threshold: {args.threshold}")
    print(f"{'='*60}\n")
    
    # Batch prediction
    inference_times = []
    for img_path in tqdm(image_paths, desc='Predicting'):
        try:
            # Predict
            original_image, mask_prob, mask_binary, mask_prob_original, inference_time = predict_single_image(
                model, img_path, device,
                img_size=(args.img_size, args.img_size),
                threshold=args.threshold
            )
            inference_times.append(inference_time)
            
            # Save masks
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            
            # Binary mask
            mask_save_path = os.path.join(masks_dir, f'{img_name}_mask.png')
            mask_binary.save(mask_save_path)
            
            # Probability map
            prob_save_path = os.path.join(prob_dir, f'{img_name}_prob.png')
            mask_prob_original.save(prob_save_path)
            
            # Save visualization
            if args.visualize:
                viz_save_path = os.path.join(viz_dir, f'{img_name}_viz.png')
                visualize_prediction(original_image, mask_prob, mask_binary, viz_save_path)
        
        except Exception as e:
            print(f"❌ Error processing {img_path}: {str(e)}")
            continue
    
    print(f"\n{'='*60}")
    print(f"✓ Prediction completed!")
    print(f"{'='*60}")
    print(f"Results saved in: {args.output_dir}")
    print(f"  - Binary masks: {masks_dir}")
    print(f"  - Probability maps: {prob_dir}")
    if args.visualize:
        print(f"  - Visualizations: {viz_dir}")
    print(f"{'='*60}")
    
    # Inference time statistics
    if inference_times:
        print(f"\nInference Time Statistics (Network Only):")
        print(f"  - Total images: {len(inference_times)}")
        print(f"  - Average time: {np.mean(inference_times)*1000:.2f} ms/image")
        print(f"  - Std dev: {np.std(inference_times)*1000:.2f} ms")
        print(f"  - Min time: {np.min(inference_times)*1000:.2f} ms")
        print(f"  - Max time: {np.max(inference_times)*1000:.2f} ms")
        print(f"  - FPS: {1.0/np.mean(inference_times):.2f}")
        print(f"{'='*60}\n")


def predict_test_set(args):
    """Predict and evaluate on test set"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    
    # Load model
    model = load_model(args.checkpoint, args.model_type, device)
    
    # Read test set IDs
    test_file = os.path.join(args.data_dir, 'test.txt')
    if not os.path.exists(test_file):
        print(f"❌ Test file not found: {test_file}")
        return
    
    with open(test_file, 'r') as f:
        test_ids = [line.strip() for line in f if line.strip()]
    
    print(f"\nTest set: {len(test_ids)} images")
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join('runs', 'pred', f'multi_gpu_{args.model_type}_test_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate metrics
    metrics_dict = {
        'iou': [],
        'dice': [],
        'precision': [],
        'recall': [],
        'accuracy': []
    }
    
    inference_times = []
    
    print(f"\n{'='*60}")
    print("Starting test set evaluation...")
    print(f"{'='*60}\n")
    
    for img_id in tqdm(test_ids, desc='Evaluating'):
        # Paths
        img_path = os.path.join(args.data_dir, 'images', f'{img_id}.png')
        gt_mask_path = os.path.join(args.data_dir, 'masks', f'{img_id}.png')
        
        if not os.path.exists(img_path) or not os.path.exists(gt_mask_path):
            print(f"⚠ Skipping {img_id}: file not found")
            continue
        
        # Predict
        original_image, pred_prob, pred_mask_binary, pred_prob_original, inference_time = predict_single_image(
            model, img_path, device,
            img_size=(args.img_size, args.img_size),
            threshold=args.threshold
        )
        inference_times.append(inference_time)
        
        # Load ground truth mask
        gt_mask = Image.open(gt_mask_path).convert('L')
        gt_mask_np = (np.array(gt_mask) > 127).astype(float)
        pred_mask_np = (np.array(pred_mask_binary) > 127).astype(float)
        
        # Calculate metrics
        tp = (gt_mask_np * pred_mask_np).sum()
        fp = ((1 - gt_mask_np) * pred_mask_np).sum()
        fn = (gt_mask_np * (1 - pred_mask_np)).sum()
        tn = ((1 - gt_mask_np) * (1 - pred_mask_np)).sum()
        
        iou = tp / (tp + fp + fn + 1e-8)
        dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
        
        metrics_dict['iou'].append(iou)
        metrics_dict['dice'].append(dice)
        metrics_dict['precision'].append(precision)
        metrics_dict['recall'].append(recall)
        metrics_dict['accuracy'].append(accuracy)
        
        # Save prediction mask
        pred_mask_binary.save(os.path.join(output_dir, f'{img_id}_pred.png'))
        
        # Visualize comparison
        if args.visualize:
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image', fontsize=12)
            axes[0].axis('off')
            
            axes[1].imshow(gt_mask, cmap='gray')
            axes[1].set_title('Ground Truth', fontsize=12)
            axes[1].axis('off')
            
            axes[2].imshow(pred_mask_binary, cmap='gray')
            axes[2].set_title(f'Prediction\nDice: {dice:.3f} | IoU: {iou:.3f}', fontsize=12)
            axes[2].axis('off')
            
            # Overlay comparison
            overlay = np.array(original_image).copy()
            # Green: True Positive, Red: False Positive, Blue: False Negative
            overlay[gt_mask_np.astype(bool) & pred_mask_np.astype(bool)] = [0, 255, 0]  # TP
            overlay[(~gt_mask_np.astype(bool)) & pred_mask_np.astype(bool)] = [255, 0, 0]  # FP
            overlay[gt_mask_np.astype(bool) & (~pred_mask_np.astype(bool))] = [0, 0, 255]  # FN
            
            axes[3].imshow(overlay)
            axes[3].set_title('Overlay\n(G=TP, R=FP, B=FN)', fontsize=12)
            axes[3].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{img_id}_comparison.png'), 
                       dpi=150, bbox_inches='tight')
            plt.close()
    
    # Calculate statistics
    print(f"\n{'='*60}")
    print("TEST SET EVALUATION RESULTS")
    print(f"{'='*60}")
    for metric_name, values in metrics_dict.items():
        if len(values) > 0:
            mean_val = np.mean(values)
            std_val = np.std(values)
            min_val = np.min(values)
            max_val = np.max(values)
            print(f"{metric_name.upper():12s}: {mean_val:.4f} ± {std_val:.4f}  (min: {min_val:.4f}, max: {max_val:.4f})")
    print(f"{'='*60}")
    
    # Inference time statistics
    if inference_times:
        print(f"\nInference Time Statistics (Network Only):")
        print(f"  - Total images: {len(inference_times)}")
        print(f"  - Average time: {np.mean(inference_times)*1000:.2f} ms/image")
        print(f"  - Std dev: {np.std(inference_times)*1000:.2f} ms")
        print(f"  - Min time: {np.min(inference_times)*1000:.2f} ms")
        print(f"  - Max time: {np.max(inference_times)*1000:.2f} ms")
        print(f"  - FPS: {1.0/np.mean(inference_times):.2f}")
        print(f"{'='*60}")
    
    # Save results to file
    results_file = os.path.join(output_dir, 'evaluation_results.txt')
    with open(results_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("TEST SET EVALUATION RESULTS\n")
        f.write("="*60 + "\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Number of test images: {len(test_ids)}\n")
        f.write(f"Image size: {args.img_size}\n")
        f.write(f"Threshold: {args.threshold}\n")
        f.write("="*60 + "\n\n")
        for metric_name, values in metrics_dict.items():
            if len(values) > 0:
                f.write(f"{metric_name.upper()}:\n")
                f.write(f"  Mean: {np.mean(values):.4f}\n")
                f.write(f"  Std:  {np.std(values):.4f}\n")
                f.write(f"  Min:  {np.min(values):.4f}\n")
                f.write(f"  Max:  {np.max(values):.4f}\n\n")
        
        # Add inference time statistics
        if inference_times:
            f.write("="*60 + "\n")
            f.write("INFERENCE TIME STATISTICS (Network Only)\n")
            f.write("="*60 + "\n")
            f.write(f"Total images: {len(inference_times)}\n")
            f.write(f"Average time: {np.mean(inference_times)*1000:.2f} ms/image\n")
            f.write(f"Std dev: {np.std(inference_times)*1000:.2f} ms\n")
            f.write(f"Min time: {np.min(inference_times)*1000:.2f} ms\n")
            f.write(f"Max time: {np.max(inference_times)*1000:.2f} ms\n")
            f.write(f"FPS: {1.0/np.mean(inference_times):.2f}\n")
            f.write("="*60 + "\n")
    
    print(f"\nResults saved in: {output_dir}")
    print(f"Evaluation report: {results_file}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Enhanced Prediction Script (Multi-GPU Compatible)')
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Model checkpoint path')
    parser.add_argument('--model_type', type=str, default='unet',
                       choices=['unet', 'unetplusplus', 'attention_unet', 'boundary_unet'],
                       help='Model architecture type')
    parser.add_argument('--img_size', type=int, default=512, 
                       help='Image size (should match training size)')
    parser.add_argument('--threshold', type=float, default=0.5, 
                       help='Binarization threshold (0-1)')
    
    # Input/Output
    parser.add_argument('--input', type=str, 
                       help='Input image or directory path')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (auto-generated if not specified)')
    parser.add_argument('--visualize', action='store_true', 
                       help='Generate visualization results')
    
    # Test set evaluation
    parser.add_argument('--test_mode', action='store_true', 
                       help='Evaluate on test set')
    parser.add_argument('--data_dir', type=str, default='data', 
                       help='Data directory (for test mode)')
    
    args = parser.parse_args()
    
    if args.test_mode:
        # Test set evaluation mode
        predict_test_set(args)
    else:
        # Batch prediction mode
        if not args.input:
            parser.error("Batch prediction mode requires --input argument")
        predict_batch(args)

