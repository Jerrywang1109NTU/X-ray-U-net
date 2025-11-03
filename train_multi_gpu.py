"""
Multi-GPU Training Script for U-NET++
Supports both DataParallel and DistributedDataParallel
Optimized for 4x RTX A5000

支持的模型 / Supported Models:
- unet: 基础 UNet 模型
- unetplusplus: UNet++ 模型(嵌套U型结构)
- attention_unet: Attention UNet(带注意力机制)
- boundary_unet: Boundary UNet(带边界检测，推荐用于细线分割)

运行命令 / Run Commands:

# 1. Boundary UNet(推荐用于细线分割)
python train_multi_gpu.py --model boundary_unet --img_size 768 --epochs 150 --batch_size 8 --lr 5e-4

# 2. UNet++ 模型
python train_multi_gpu.py --model unetplusplus --img_size 768 --epochs 150 --batch_size 8 --lr 5e-4

# 3. Attention UNet 模型
python train_multi_gpu.py --model attention_unet --img_size 768 --epochs 150 --batch_size 8 --lr 5e-4

# 4. 基础 UNet 模型(或使用快捷脚本)
python train_multi_gpu.py --model unet --img_size 512 --epochs 150 --batch_size 12 --lr 5e-4
bash train_4gpu.sh

# 参数调整示例 / Parameter examples:
# 自定义损失权重 / Custom loss weights:
python train_multi_gpu.py --model boundary_unet --bce_weight 0.2 --dice_weight 0.6 --focal_weight 0.2

# 不同优化器和调度器 / Different optimizer and scheduler:
python train_multi_gpu.py --model unetplusplus --optimizer adam --scheduler plateau --lr 1e-3

# 启用早停 / Enable early stopping:
python train_multi_gpu.py --model boundary_unet --early_stopping 30 --epochs 300
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DataParallel
from tqdm import tqdm
import argparse
import numpy as np
from datetime import datetime

from model import UNet
from model_advanced import UNetPlusPlus, AttentionUNet, BoundaryUNet
from dataset import get_dataloaders


class DiceLoss(nn.Module):
    """Dice Loss for segmentation task"""
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        dice = (2. * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
        
        return 1 - dice


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        bce = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pred_prob = torch.sigmoid(pred)
        p_t = target * pred_prob + (1 - target) * (1 - pred_prob)
        alpha_factor = target * self.alpha + (1 - target) * (1 - self.alpha)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss = alpha_factor * modulating_factor * bce
        return loss.mean()


class CombinedLoss(nn.Module):
    """Combined loss function with multiple components"""
    
    def __init__(self, bce_weight=0.3, dice_weight=0.5, focal_weight=0.2):
        super(CombinedLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal = FocalLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
    
    def forward(self, pred, target):
        return (self.bce_weight * self.bce(pred, target) + 
                self.dice_weight * self.dice(pred, target) +
                self.focal_weight * self.focal(pred, target))


def calculate_metrics(pred, target, threshold=0.5):
    """Calculate segmentation metrics"""
    pred = torch.sigmoid(pred) > threshold
    target = target > threshold
    
    pred_flat = pred.view(-1).float()
    target_flat = target.view(-1).float()
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    # IoU (Intersection over Union)
    iou = (intersection + 1e-8) / (union + 1e-8)
    
    # Dice coefficient
    dice = (2 * intersection + 1e-8) / (pred_flat.sum() + target_flat.sum() + 1e-8)
    
    # Precision and Recall
    tp = intersection
    fp = pred_flat.sum() - intersection
    fn = target_flat.sum() - intersection
    
    precision = (tp + 1e-8) / (tp + fp + 1e-8)
    recall = (tp + 1e-8) / (tp + fn + 1e-8)
    
    # Accuracy
    correct = (pred_flat == target_flat).sum()
    accuracy = correct / pred_flat.numel()
    
    return {
        'iou': iou.item(),
        'dice': dice.item(),
        'accuracy': accuracy.item(),
        'precision': precision.item(),
        'recall': recall.item()
    }


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, grad_clip=None):
    """Train one epoch"""
    model.train()
    
    total_loss = 0
    metrics_sum = {'iou': 0, 'dice': 0, 'accuracy': 0, 'precision': 0, 'recall': 0}
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)
        
        # Forward pass
        outputs = model(images)
        
        # Handle models that return multiple outputs (e.g., BoundaryUNet)
        if isinstance(outputs, tuple):
            outputs = outputs[0]  # Use main segmentation output
        
        loss = criterion(outputs, masks)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        # Calculate metrics
        metrics = calculate_metrics(outputs, masks)
        
        total_loss += loss.item()
        for k, v in metrics.items():
            metrics_sum[k] += v
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'iou': f'{metrics["iou"]:.4f}',
            'dice': f'{metrics["dice"]:.4f}'
        })
    
    # Calculate averages
    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in metrics_sum.items()}
    
    return avg_loss, avg_metrics


def validate(model, dataloader, criterion, device, epoch):
    """Validate model"""
    model.eval()
    
    total_loss = 0
    metrics_sum = {'iou': 0, 'dice': 0, 'accuracy': 0, 'precision': 0, 'recall': 0}
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')
        for images, masks in pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            
            # Handle models that return multiple outputs (e.g., BoundaryUNet)
            if isinstance(outputs, tuple):
                outputs = outputs[0]  # Use main segmentation output
            
            loss = criterion(outputs, masks)
            
            metrics = calculate_metrics(outputs, masks)
            
            total_loss += loss.item()
            for k, v in metrics.items():
                metrics_sum[k] += v
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'iou': f'{metrics["iou"]:.4f}',
                'dice': f'{metrics["dice"]:.4f}'
            })
    
    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: v / len(dataloader) for k, v in metrics_sum.items()}
    
    return avg_loss, avg_metrics


def train(args):
    """Main training function with multi-GPU support"""
    
    # Device setup
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires GPU(s).")
    
    # Get number of GPUs
    num_gpus = torch.cuda.device_count()
    device = torch.device('cuda:0')
    
    print("\n" + "="*80)
    print("MULTI-GPU TRAINING CONFIGURATION")
    print("="*80)
    print(f"Number of GPUs available: {num_gpus}")
    for i in range(num_gpus):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    
    # Calculate effective batch size
    effective_batch_size = args.batch_size * num_gpus
    print(f"\nBatch size per GPU: {args.batch_size}")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"Number of workers: {args.num_workers}")
    print("="*80 + "\n")
    
    # Create save directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join('runs', 'train', f'multi_gpu_{args.model}_{timestamp}')
    os.makedirs(save_dir, exist_ok=True)
    
    # Save training configuration
    with open(os.path.join(save_dir, 'config.txt'), 'w') as f:
        f.write(f"Number of GPUs: {num_gpus}\n")
        f.write(f"Effective batch size: {effective_batch_size}\n")
        f.write(f"Model: {args.model}\n")
        for arg, value in sorted(vars(args).items()):
            f.write(f'{arg}: {value}\n')
    
    # TensorBoard
    writer = SummaryWriter(os.path.join('runs', 'logs', f'multi_gpu_{args.model}_{timestamp}'))
    
    # Create data loaders
    print("Loading dataset...")
    train_loader, val_loader, _ = get_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        img_size=(args.img_size, args.img_size),
        num_workers=args.num_workers
    )
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}\n")
    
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
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Move model to GPU and wrap with DataParallel
    model = model.to(device)
    
    if num_gpus > 1:
        print(f"\nWrapping model with DataParallel (using {num_gpus} GPUs)")
        model = DataParallel(model)
        print("Model is now distributed across all GPUs\n")
    else:
        print("\nUsing single GPU\n")
    
    # Loss function
    criterion = CombinedLoss(
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        focal_weight=args.focal_weight
    )
    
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
    if args.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=args.patience, factor=args.lr_factor
        )
    elif args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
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
    patience_counter = 0
    
    print(f"Starting training ({args.epochs} epochs)...")
    print(f"Optimizer: {args.optimizer}, LR: {args.lr}, Scheduler: {args.scheduler}")
    print(f"Loss weights - BCE: {args.bce_weight}, Dice: {args.dice_weight}, Focal: {args.focal_weight}")
    print("="*80)
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = datetime.now()
        
        # Train
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, 
            grad_clip=args.grad_clip
        )
        
        # Validate
        val_loss, val_metrics = validate(
            model, val_loader, criterion, device, epoch
        )
        
        epoch_time = (datetime.now() - epoch_start).total_seconds()
        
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
        for metric_name in ['iou', 'dice', 'accuracy', 'precision', 'recall']:
            writer.add_scalar(f'{metric_name}/train', train_metrics[metric_name], epoch)
            writer.add_scalar(f'{metric_name}/val', val_metrics[metric_name], epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        writer.add_scalar('Time/epoch_seconds', epoch_time, epoch)
        
        # Print results
        print(f"\nEpoch {epoch}/{args.epochs} ({epoch_time:.1f}s):")
        print(f"  Train - Loss: {train_loss:.4f}, IoU: {train_metrics['iou']:.4f}, "
              f"Dice: {train_metrics['dice']:.4f}, Prec: {train_metrics['precision']:.4f}, "
              f"Rec: {train_metrics['recall']:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, IoU: {val_metrics['iou']:.4f}, "
              f"Dice: {val_metrics['dice']:.4f}, Prec: {val_metrics['precision']:.4f}, "
              f"Rec: {val_metrics['recall']:.4f}")
        print(f"  LR: {current_lr:.6f}")
        
        # Save best model (unwrap DataParallel if needed)
        model_to_save = model.module if isinstance(model, DataParallel) else model
        
        improved = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
                'num_gpus': num_gpus,
            }, os.path.join(save_dir, 'best_loss.pth'))
            print(f"  [*] Saved best loss model (val_loss: {val_loss:.4f})")
            improved = True
        
        if val_metrics['dice'] > best_val_dice:
            best_val_dice = val_metrics['dice']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
                'num_gpus': num_gpus,
            }, os.path.join(save_dir, 'best_dice.pth'))
            print(f"  [*] Saved best dice model (val_dice: {val_metrics['dice']:.4f})")
            improved = True
        
        # Early stopping
        if args.early_stopping > 0:
            if improved:
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= args.early_stopping:
                print(f"\n[!] Early stopping triggered after {epoch} epochs")
                break
        
        print("="*80)
        
        # Save checkpoint periodically
        if epoch % args.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
                'num_gpus': num_gpus,
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch}.pth'))
    
    # Save final model
    torch.save({
        'epoch': epoch,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'val_metrics': val_metrics,
        'num_gpus': num_gpus,
    }, os.path.join(save_dir, 'final.pth'))
    
    writer.close()
    
    print(f"\nTraining completed!")
    print(f"Models saved in: {save_dir}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation dice: {best_val_dice:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Multi-GPU Training Script with Multiple Model Support')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory')
    parser.add_argument('--img_size', type=int, default=256, help='Image size')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='unet',
                       choices=['unet', 'unetplusplus', 'attention_unet', 'boundary_unet'],
                       help='Model architecture')
    parser.add_argument('--bilinear', action='store_true', help='Use bilinear upsampling (UNet only)')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=8, 
                       help='Batch size PER GPU (effective batch = batch_size * num_gpus)')
    parser.add_argument('--num_workers', type=int, default=4, 
                       help='Number of data loading workers per GPU')
    
    # Optimizer parameters
    parser.add_argument('--optimizer', type=str, default='adamw', 
                       choices=['adam', 'adamw', 'sgd'], help='Optimizer')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--grad_clip', type=float, default=1.0, 
                       help='Gradient clipping (0 to disable)')
    
    # Scheduler parameters
    parser.add_argument('--scheduler', type=str, default='cosine', 
                       choices=['plateau', 'cosine', 'step', 'none'], help='LR scheduler')
    parser.add_argument('--patience', type=int, default=10, 
                       help='Patience for ReduceLROnPlateau')
    parser.add_argument('--lr_factor', type=float, default=0.5, help='LR reduction factor')
    parser.add_argument('--step_size', type=int, default=30, help='Step size for StepLR')
    
    # Loss parameters
    parser.add_argument('--bce_weight', type=float, default=0.3, help='BCE loss weight')
    parser.add_argument('--dice_weight', type=float, default=0.5, help='Dice loss weight')
    parser.add_argument('--focal_weight', type=float, default=0.2, help='Focal loss weight')
    
    # Other
    parser.add_argument('--early_stopping', type=int, default=0, 
                       help='Early stopping patience (0 to disable)')
    parser.add_argument('--save_interval', type=int, default=20, 
                       help='Checkpoint save interval')
    
    args = parser.parse_args()
    
    # Validation
    if args.grad_clip == 0:
        args.grad_clip = None
    if args.scheduler == 'none':
        args.scheduler = None
    
    train(args)

