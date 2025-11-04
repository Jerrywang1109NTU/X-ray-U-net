"""
Specialized Training Script for Thin Wire Segmentation
Integrates advanced models and loss functions for extreme class imbalance

支持的模型 / Supported Models:
- unet: 基础 UNet 模型
- unetplusplus: UNet++ 模型（嵌套U型结构）
- attention_unet: Attention UNet（带注意力机制）
- boundary_unet: Boundary UNet（带边界检测，推荐用于细线分割）

运行命令 / Run Commands:

# 1. Boundary UNet（推荐用于细线分割）
python train_wire.py --model boundary_unet --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4

# 2. UNet++ 模型
python train_wire.py --model unetplusplus --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4

# 3. Attention UNet 模型
python train_wire.py --model attention_unet --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4

# 4. 基础 UNet 模型
python train_wire.py --model unet --img_size 768 --epochs 300 --batch_size 4 --lr 4e-4

# 自定义损失权重（适用于所有模型）
python train_wire.py --model boundary_unet --tversky_weight 0.5 --focal_weight 0.3 --bce_weight 0.1 --boundary_weight 0.1

# 调整图像尺寸和批次大小
python train_wire.py --model boundary_unet --img_size 512 --batch_size 8 --lr 5e-4

# 使用不同的优化器和调度器
python train_wire.py --model boundary_unet --optimizer adam --scheduler plateau --lr 1e-3
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import argparse
import numpy as np
from datetime import datetime

from model import UNet
from model_advanced import UNetPlusPlus, AttentionUNet, BoundaryUNet
from dataset import get_dataloaders


# ============= Advanced Loss Functions =============

class TverskyLoss(nn.Module):
    """
    Tversky Loss - Better than Dice for imbalanced data
    Paper: https://arxiv.org/abs/1706.05721
    
    alpha: weight of false positives
    beta: weight of false negatives
    For thin wires: beta > alpha (prioritize recall over precision)
    """
    
    def __init__(self, alpha=0.3, beta=0.7, smooth=1.0):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # True Positives, False Positives & False Negatives
        TP = (pred_flat * target_flat).sum()
        FP = ((1 - target_flat) * pred_flat).sum()
        FN = (target_flat * (1 - pred_flat)).sum()
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        
        return 1 - tversky


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss - Combination of Focal and Tversky
    Better for extremely imbalanced data (like 1.67% wires)
    """
    
    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1.0):
        super(FocalTverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        TP = (pred_flat * target_flat).sum()
        FP = ((1 - target_flat) * pred_flat).sum()
        FN = (target_flat * (1 - pred_flat)).sum()
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        focal_tversky = (1 - tversky) ** self.gamma
        
        return focal_tversky


class BoundaryLoss(nn.Module):
    """
    Loss for boundary detection branch
    Helps preserve thin wire connectivity
    """
    
    def __init__(self):
        super(BoundaryLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, pred, target):
        # Extract boundaries using Sobel filter
        target_boundary = self.extract_boundary(target)
        return self.bce(pred, target_boundary)
    
    def extract_boundary(self, mask):
        """Extract boundaries using morphological operations"""
        # Simple boundary extraction using max pooling - average pooling
        kernel_size = 3
        pad = kernel_size // 2
        
        # Dilate
        dilated = F.max_pool2d(mask, kernel_size, stride=1, padding=pad)
        # Erode
        eroded = -F.max_pool2d(-mask, kernel_size, stride=1, padding=pad)
        # Boundary = dilated - eroded
        boundary = dilated - eroded
        
        return boundary


class CombinedWireLoss(nn.Module):
    """
    Combined loss function optimized for thin wire segmentation
    """
    
    def __init__(self, 
                 bce_weight=0.1,
                 tversky_weight=0.5,
                 focal_weight=0.4,
                 boundary_weight=0.0,
                 pos_weight=None):
        super(CombinedWireLoss, self).__init__()
        
        if pos_weight is not None:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        else:
            self.bce = nn.BCEWithLogitsLoss()
        
        self.tversky = TverskyLoss(alpha=0.3, beta=0.7)
        self.focal_tversky = FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=0.75)
        self.boundary = BoundaryLoss() if boundary_weight > 0 else None
        
        self.bce_weight = bce_weight
        self.tversky_weight = tversky_weight
        self.focal_weight = focal_weight
        self.boundary_weight = boundary_weight
    
    def forward(self, pred, target, boundary_pred=None):
        loss = 0
        
        if self.bce_weight > 0:
            loss += self.bce_weight * self.bce(pred, target)
        
        if self.tversky_weight > 0:
            loss += self.tversky_weight * self.tversky(pred, target)
        
        if self.focal_weight > 0:
            loss += self.focal_weight * self.focal_tversky(pred, target)
        
        if self.boundary_weight > 0 and boundary_pred is not None:
            loss += self.boundary_weight * self.boundary(boundary_pred, target)
        
        return loss


def calculate_metrics(pred, target, threshold=0.5):
    """Calculate comprehensive segmentation metrics"""
    pred = torch.sigmoid(pred) > threshold
    target = target > threshold
    
    pred_flat = pred.view(-1).float()
    target_flat = target.view(-1).float()
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    # IoU
    iou = (intersection + 1e-8) / (union + 1e-8)
    
    # Dice
    dice = (2 * intersection + 1e-8) / (pred_flat.sum() + target_flat.sum() + 1e-8)
    
    # Precision, Recall, F1
    tp = intersection
    fp = pred_flat.sum() - intersection
    fn = target_flat.sum() - intersection
    
    precision = (tp + 1e-8) / (tp + fp + 1e-8)
    recall = (tp + 1e-8) / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    # Accuracy
    correct = (pred_flat == target_flat).sum()
    accuracy = correct / pred_flat.numel()
    
    return {
        'iou': iou.item(),
        'dice': dice.item(),
        'precision': precision.item(),
        'recall': recall.item(),
        'f1': f1.item(),
        'accuracy': accuracy.item()
    }


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, args):
    """Train one epoch"""
    model.train()
    
    total_loss = 0
    metrics_sum = {'iou': 0, 'dice': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'accuracy': 0}
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        if args.model == 'boundary_unet':
            seg_output, boundary_output = model(images)
            loss = criterion(seg_output, masks, boundary_output)
            outputs = seg_output
        else:
            outputs = model(images)
            loss = criterion(outputs, masks)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if args.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        
        optimizer.step()
        
        # Calculate metrics
        metrics = calculate_metrics(outputs, masks)
        
        total_loss += loss.item()
        for k, v in metrics.items():
            metrics_sum[k] += v
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{metrics["dice"]:.4f}',
            'recall': f'{metrics["recall"]:.4f}'
        })
    
    # Calculate averages
    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in metrics_sum.items()}
    
    return avg_loss, avg_metrics


def validate(model, dataloader, criterion, device, epoch, args):
    """Validate model"""
    model.eval()
    
    total_loss = 0
    metrics_sum = {'iou': 0, 'dice': 0, 'precision': 0, 'recall': 0, 'f1': 0, 'accuracy': 0}
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            if args.model == 'boundary_unet':
                seg_output, boundary_output = model(images)
                loss = criterion(seg_output, masks, boundary_output)
                outputs = seg_output
            else:
                outputs = model(images)
                loss = criterion(outputs, masks)
            
            metrics = calculate_metrics(outputs, masks)
            
            total_loss += loss.item()
            for k, v in metrics.items():
                metrics_sum[k] += v
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{metrics["dice"]:.4f}',
                'recall': f'{metrics["recall"]:.4f}'
            })
    
    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in metrics_sum.items()}
    
    return avg_loss, avg_metrics


def train(args):
    """Main training function"""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*80}")
    print(f"THIN WIRE SEGMENTATION TRAINING")
    print(f"{'='*80}")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print(f"Model: {args.model.upper()}")
    print(f"Image Size: {args.img_size}x{args.img_size}")
    print(f"{'='*80}\n")
    
    # Create save directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join('runs', 'train', f'wire_{args.model}_{timestamp}')
    os.makedirs(save_dir, exist_ok=True)
    
    # Save configuration
    with open(os.path.join(save_dir, 'config.txt'), 'w') as f:
        for arg, value in sorted(vars(args).items()):
            f.write(f'{arg}: {value}\n')
    
    # TensorBoard
    writer = SummaryWriter(os.path.join('runs', 'logs', f'wire_{args.model}_{timestamp}'))
    
    # Create data loaders
    print("Loading dataset...")
    train_loader, val_loader, _ = get_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        img_size=(args.img_size, args.img_size),
        num_workers=args.num_workers
    )
    
    # Create model
    print(f"Creating {args.model} model...")
    if args.model == 'unet':
        model = UNet(n_channels=3, n_classes=1, bilinear=args.bilinear)
    elif args.model == 'unetplusplus':
        model = UNetPlusPlus(in_channels=3, n_classes=1, deep_supervision=False)
    elif args.model == 'attention_unet':
        model = AttentionUNet(in_channels=3, n_classes=1)
    elif args.model == 'boundary_unet':
        model = BoundaryUNet(in_channels=3, n_classes=1)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Loss function
    criterion = CombinedWireLoss(
        bce_weight=args.bce_weight,
        tversky_weight=args.tversky_weight,
        focal_weight=args.focal_weight,
        boundary_weight=args.boundary_weight if args.model == 'boundary_unet' else 0.0,
        pos_weight=args.pos_weight
    )
    
    # Move pos_weight to device if exists
    if hasattr(criterion.bce, 'pos_weight') and criterion.bce.pos_weight is not None:
        criterion.bce.pos_weight = criterion.bce.pos_weight.to(device)
    
    # Optimizer
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")
    
    # Learning rate scheduler
    if args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )
    elif args.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=args.patience, factor=args.lr_factor
        )
    elif args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.lr_factor
        )
    else:
        scheduler = None
    
    # Training loop
    best_val_loss = float('inf')
    best_val_dice = 0
    best_val_iou = 0
    patience_counter = 0
    
    print(f"Starting training ({args.epochs} epochs)...")
    print(f"Optimizer: {args.optimizer}, LR: {args.lr}, Scheduler: {args.scheduler}")
    print(f"Loss - Tversky: {args.tversky_weight}, Focal: {args.focal_weight}, BCE: {args.bce_weight}")
    if args.model == 'boundary_unet':
        print(f"       Boundary: {args.boundary_weight}")
    if args.pos_weight:
        print(f"Positive Weight: {args.pos_weight}x")
    print("="*80)
    
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args
        )
        
        # Validate
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, epoch, args
        )
        
        # Adjust learning rate
        if scheduler is not None:
            if args.scheduler == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        current_lr = optimizer.param_groups[0]['lr']
        
        # Log to TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        for metric_name in ['iou', 'dice', 'precision', 'recall', 'f1', 'accuracy']:
            writer.add_scalar(f'{metric_name}/train', train_metrics[metric_name], epoch)
            writer.add_scalar(f'{metric_name}/val', val_metrics[metric_name], epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        
        # Print results
        print(f"\nEpoch {epoch}/{args.epochs}:")
        print(f"  Train - Loss: {train_loss:.4f}, Dice: {train_metrics['dice']:.4f}, "
              f"IoU: {train_metrics['iou']:.4f}, Recall: {train_metrics['recall']:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Dice: {val_metrics['dice']:.4f}, "
              f"IoU: {val_metrics['iou']:.4f}, Recall: {val_metrics['recall']:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        # Save best models
        improved = False
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
            }, os.path.join(save_dir, 'best_loss.pth'))
            print(f"  [*] Saved best loss model (val_loss: {val_loss:.4f})")
            improved = True
        
        if val_metrics['dice'] > best_val_dice:
            best_val_dice = val_metrics['dice']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
            }, os.path.join(save_dir, 'best_dice.pth'))
            print(f"  [*] Saved best dice model (val_dice: {val_metrics['dice']:.4f})")
            improved = True
        
        if val_metrics['iou'] > best_val_iou:
            best_val_iou = val_metrics['iou']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
            }, os.path.join(save_dir, 'best_iou.pth'))
        
        # Early stopping
        if args.early_stopping > 0:
            if improved:
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= args.early_stopping:
                print(f"\n[!] Early stopping triggered after {epoch} epochs (no improvement for {args.early_stopping} epochs)")
                break
        
        print("="*80)
        
        # Save checkpoint periodically
        if epoch % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pth'))
    
    # Save final model
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'val_metrics': val_metrics,
    }, os.path.join(save_dir, 'final.pth'))
    
    writer.close()
    
    print(f"\n{'='*80}")
    print(f"Training completed!")
    print(f"{'='*80}")
    print(f"Models saved in: {save_dir}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation Dice: {best_val_dice:.4f}")
    print(f"Best validation IoU:  {best_val_iou:.4f}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Thin Wire Segmentation Training')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--img_size', type=int, default=768, help='Image size')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='boundary_unet',
                       choices=['unet', 'unetplusplus', 'attention_unet', 'boundary_unet'],
                       help='Model architecture')
    parser.add_argument('--bilinear', action='store_true', help='Use bilinear upsampling (UNet only)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=300, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of data loading workers')
    
    # Optimizer parameters
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw', 'sgd'])
    parser.add_argument('--lr', type=float, default=4e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='Gradient clipping')
    
    # Scheduler parameters
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'plateau', 'step', 'none'])
    parser.add_argument('--patience', type=int, default=15, help='Patience for ReduceLROnPlateau')
    parser.add_argument('--lr_factor', type=float, default=0.5, help='LR reduction factor')
    parser.add_argument('--step_size', type=int, default=50, help='Step size for StepLR')
    
    # Loss parameters (optimized for thin wires)
    parser.add_argument('--tversky_weight', type=float, default=0.5, help='Tversky loss weight')
    parser.add_argument('--focal_weight', type=float, default=0.3, help='Focal Tversky loss weight')
    parser.add_argument('--bce_weight', type=float, default=0.1, help='BCE loss weight')
    parser.add_argument('--boundary_weight', type=float, default=0.1, help='Boundary loss weight (boundary_unet only)')
    parser.add_argument('--pos_weight', type=float, default=50.0, help='Positive class weight for BCE')
    
    # Other
    parser.add_argument('--early_stopping', type=int, default=50, help='Early stopping patience (0 to disable)')
    parser.add_argument('--save_interval', type=int, default=25, help='Checkpoint save interval')
    
    args = parser.parse_args()
    
    # Validation
    if args.grad_clip == 0:
        args.grad_clip = None
    if args.scheduler == 'none':
        args.scheduler = None
    
    # Import F for BoundaryLoss
    import torch.nn.functional as F
    
    train(args)

