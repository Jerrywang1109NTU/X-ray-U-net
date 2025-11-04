"""
Prediction Script for Thin Wire Segmentation Models
Supports UNet++, Attention UNet, and Boundary UNet

运行命令 / Run Command:
# 测试集评估 / Test set evaluation:
python predict_wire.py --checkpoint checkpoints/xxx/best_dice.pth --model boundary_unet --test_mode --data_dir data --img_size 768 --visualize

# 批量预测 / Batch prediction:
python predict_wire.py --checkpoint checkpoints/wire_boundary_unet_20251103_211231/best_dice.pth --model boundary_unet --input data/images --img_size 768 --visualize
"""
import os
import torch
import numpy as np
from PIL import Image
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2

from model import UNet
from model_advanced import UNetPlusPlus, AttentionUNet, BoundaryUNet


def load_model(checkpoint_path, model_type, device):
    """Load trained model"""
    # Create model
    if model_type == 'unet':
        model = UNet(n_channels=3, n_classes=1, bilinear=False)
    elif model_type == 'unetplusplus':
        model = UNetPlusPlus(in_channels=3, n_classes=1, deep_supervision=False)
    elif model_type == 'attention_unet':
        model = AttentionUNet(in_channels=3, n_classes=1)
    elif model_type == 'boundary_unet':
        model = BoundaryUNet(in_channels=3, n_classes=1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"  Model type: {model_type}")
    if 'epoch' in checkpoint:
        print(f"  Epoch: {checkpoint['epoch']}")
    if 'val_metrics' in checkpoint:
        metrics = checkpoint['val_metrics']
        print(f"  Val Dice: {metrics['dice']:.4f}")
        print(f"  Val IoU: {metrics['iou']:.4f}")
        if 'recall' in metrics:
            print(f"  Val Recall: {metrics['recall']:.4f}")
    
    return model


def preprocess_image(image_path, img_size=(768, 768)):
    """Preprocess input image"""
    image = Image.open(image_path).convert('RGB')
    original_size = image.size  # (width, height)
    
    # Resize
    image_resized = image.resize(img_size, Image.BILINEAR)
    
    # Convert to numpy and normalize
    image_np = np.array(image_resized) / 255.0
    
    # Convert to tensor (CHW format)
    image_tensor = torch.from_numpy(image_np.transpose((2, 0, 1))).float()
    image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
    
    return image_tensor, image, original_size


def postprocess_mask(output, original_size, threshold=0.5, morphology=False):
    """Postprocess prediction output with optional morphological operations"""
    # Apply sigmoid and binarize
    mask = torch.sigmoid(output).squeeze().cpu().numpy()
    mask_binary = (mask > threshold).astype(np.uint8) * 255
    
    # Morphological post-processing for thin wires
    if morphology:
        # Closing operation to connect broken wires
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel)
        
        # Remove small noise
        mask_binary = cv2.morphologyEx(mask_binary, cv2.MORPH_OPEN, kernel)
    
    # Resize to original size
    mask_pil = Image.fromarray(mask_binary, mode='L')
    mask_original = mask_pil.resize(original_size, Image.NEAREST)
    
    return mask, mask_original


def predict_single_image(model, image_path, device, model_type, img_size=(768, 768), 
                         threshold=0.5, morphology=False):
    """Predict single image"""
    # Preprocess
    image_tensor, original_image, original_size = preprocess_image(image_path, img_size)
    image_tensor = image_tensor.to(device)
    
    # Predict
    with torch.no_grad():
        if model_type == 'boundary_unet':
            seg_output, boundary_output = model(image_tensor)
            output = seg_output
        else:
            output = model(image_tensor)
    
    # Postprocess
    mask, mask_original = postprocess_mask(output, original_size, threshold, morphology)
    
    return original_image, mask, mask_original


def visualize_prediction(image, mask, mask_binary, save_path=None):
    """Visualize prediction results"""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=14)
    axes[0].axis('off')
    
    # Prediction probability
    axes[1].imshow(mask, cmap='hot')
    axes[1].set_title('Prediction Probability', fontsize=14)
    axes[1].axis('off')
    
    # Binary mask
    axes[2].imshow(mask_binary, cmap='gray')
    axes[2].set_title('Binary Mask', fontsize=14)
    axes[2].axis('off')
    
    # Overlay
    overlay = np.array(image).copy()
    mask_np = np.array(mask_binary)
    wire_mask = mask_np > 127
    overlay[wire_mask] = overlay[wire_mask] * 0.5 + np.array([255, 0, 0]) * 0.5  # Red overlay
    axes[3].imshow(overlay.astype(np.uint8))
    axes[3].set_title('Overlay (Red=Wire)', fontsize=14)
    axes[3].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved: {save_path}")
    else:
        plt.show()
    
    plt.close()


def predict_batch(args):
    """Batch prediction"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load model
    print(f"Loading model: {args.checkpoint}")
    model = load_model(args.checkpoint, args.model, device)
    print()
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if not args.output_dir:
        args.output_dir = os.path.join('runs', 'pred', f'wire_{timestamp}')
    
    os.makedirs(args.output_dir, exist_ok=True)
    masks_dir = os.path.join(args.output_dir, 'masks')
    viz_dir = os.path.join(args.output_dir, 'visualizations')
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    
    # Get input image list
    if os.path.isfile(args.input):
        image_paths = [args.input]
    elif os.path.isdir(args.input):
        valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
        image_paths = [
            os.path.join(args.input, f) 
            for f in os.listdir(args.input)
            if os.path.splitext(f.lower())[1] in valid_extensions
        ]
        image_paths.sort()
    else:
        raise ValueError(f"Invalid input path: {args.input}")
    
    if len(image_paths) == 0:
        print("No image files found!")
        return
    
    print(f"Found {len(image_paths)} images")
    print(f"Starting prediction...\n")
    
    # Batch prediction
    for img_path in tqdm(image_paths, desc='Prediction'):
        try:
            # Predict
            original_image, mask, mask_original = predict_single_image(
                model, img_path, device, args.model,
                img_size=(args.img_size, args.img_size),
                threshold=args.threshold,
                morphology=args.morphology
            )
            
            # Save mask
            img_name = os.path.splitext(os.path.basename(img_path))[0]
            mask_save_path = os.path.join(masks_dir, f'{img_name}_mask.png')
            mask_original.save(mask_save_path)
            
            # Save visualization
            if args.visualize:
                viz_save_path = os.path.join(viz_dir, f'{img_name}_viz.png')
                visualize_prediction(original_image, mask, mask_original, viz_save_path)
        
        except Exception as e:
            print(f"Error processing {img_path}: {str(e)}")
            continue
    
    print(f"\nPrediction completed!")
    print(f"Masks saved in: {masks_dir}")
    if args.visualize:
        print(f"Visualizations saved in: {viz_dir}")


def predict_test_set(args):
    """Predict and evaluate on test set"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load model
    print(f"Loading model: {args.checkpoint}")
    model = load_model(args.checkpoint, args.model, device)
    print()
    
    # Read test set IDs
    with open(os.path.join(args.data_dir, 'test.txt'), 'r') as f:
        test_ids = [line.strip() for line in f if line.strip()]
    
    print(f"Test set contains {len(test_ids)} images\n")
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join('runs', 'pred', f'wire_test_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate metrics
    ious = []
    dices = []
    precisions = []
    recalls = []
    
    print("Starting prediction and evaluation...\n")
    
    for img_id in tqdm(test_ids, desc='Test'):
        # Paths
        img_path = os.path.join(args.data_dir, 'images', f'{img_id}.png')
        gt_mask_path = os.path.join(args.data_dir, 'masks', f'{img_id}.png')
        
        # Predict
        original_image, pred_mask, pred_mask_original = predict_single_image(
            model, img_path, device, args.model,
            img_size=(args.img_size, args.img_size),
            threshold=args.threshold,
            morphology=args.morphology
        )
        
        # Load ground truth mask
        gt_mask = Image.open(gt_mask_path).convert('L')
        gt_mask_np = (np.array(gt_mask) > 127).astype(float)
        pred_mask_np = (np.array(pred_mask_original) > 127).astype(float)
        
        # Calculate metrics
        intersection = (gt_mask_np * pred_mask_np).sum()
        union = gt_mask_np.sum() + pred_mask_np.sum() - intersection
        
        iou = intersection / (union + 1e-8)
        dice = (2 * intersection) / (gt_mask_np.sum() + pred_mask_np.sum() + 1e-8)
        
        # Precision and Recall
        tp = intersection
        fp = pred_mask_np.sum() - intersection
        fn = gt_mask_np.sum() - intersection
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        
        ious.append(iou)
        dices.append(dice)
        precisions.append(precision)
        recalls.append(recall)
        
        # Save prediction mask
        pred_mask_original.save(os.path.join(output_dir, f'{img_id}_pred.png'))
        
        # Visualize comparison
        if args.visualize:
            fig, axes = plt.subplots(1, 5, figsize=(25, 5))
            
            axes[0].imshow(original_image)
            axes[0].set_title('Original Image', fontsize=12)
            axes[0].axis('off')
            
            axes[1].imshow(gt_mask, cmap='gray')
            axes[1].set_title('Ground Truth', fontsize=12)
            axes[1].axis('off')
            
            axes[2].imshow(pred_mask_original, cmap='gray')
            axes[2].set_title(f'Prediction\nDice: {dice:.3f}', fontsize=12)
            axes[2].axis('off')
            
            # Difference map
            diff = np.abs(gt_mask_np - pred_mask_np)
            axes[3].imshow(diff, cmap='hot')
            axes[3].set_title('Difference Map', fontsize=12)
            axes[3].axis('off')
            
            # Overlay
            overlay = np.array(original_image).copy()
            overlay[gt_mask_np > 0.5] = overlay[gt_mask_np > 0.5] * 0.5 + np.array([0, 255, 0]) * 0.5  # Green = GT
            overlay[pred_mask_np > 0.5] = overlay[pred_mask_np > 0.5] * 0.5 + np.array([255, 0, 0]) * 0.5  # Red = Pred
            axes[4].imshow(overlay.astype(np.uint8))
            axes[4].set_title('Overlay\n(Green=GT, Red=Pred)', fontsize=12)
            axes[4].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f'{img_id}_comparison.png'), 
                       dpi=150, bbox_inches='tight')
            plt.close()
    
    # Print statistics
    print(f"\n{'='*60}")
    print(f"Test Set Evaluation Results")
    print(f"{'='*60}")
    print(f"Average IoU:       {np.mean(ious):.4f} +/- {np.std(ious):.4f}")
    print(f"Average Dice:      {np.mean(dices):.4f} +/- {np.std(dices):.4f}")
    print(f"Average Precision: {np.mean(precisions):.4f} +/- {np.std(precisions):.4f}")
    print(f"Average Recall:    {np.mean(recalls):.4f} +/- {np.std(recalls):.4f}")
    print(f"Min IoU:  {np.min(ious):.4f}")
    print(f"Max IoU:  {np.max(ious):.4f}")
    print(f"{'='*60}")
    
    print(f"\nResults saved in: {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Wire Segmentation Prediction Script')
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--model', type=str, default='boundary_unet',
                       choices=['unet', 'unetplusplus', 'attention_unet', 'boundary_unet'],
                       help='Model type')
    parser.add_argument('--img_size', type=int, default=768, help='Image size')
    parser.add_argument('--threshold', type=float, default=0.5, help='Binarization threshold')
    
    # Post-processing
    parser.add_argument('--morphology', action='store_true', help='Apply morphological post-processing')
    
    # Input/Output
    parser.add_argument('--input', type=str, help='Input image or directory path')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (auto-generated if not specified)')
    parser.add_argument('--visualize', action='store_true', help='Generate visualization results')
    
    # Test set evaluation
    parser.add_argument('--test_mode', action='store_true', help='Evaluate on test set')
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    
    args = parser.parse_args()
    
    if args.test_mode:
        predict_test_set(args)
    else:
        if not args.input:
            parser.error("Batch prediction mode requires --input argument")
        predict_batch(args)

