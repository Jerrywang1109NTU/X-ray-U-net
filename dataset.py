"""
Dataset loading and preprocessing module
"""
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np


class SegmentationDataset(Dataset):
    """
    Image Segmentation Dataset
    """
    
    def __init__(self, data_dir, ids_file, img_size=(256, 256), augment=False):
        """
        Args:
            data_dir: Data directory path
            ids_file: File path containing image IDs
            img_size: Image size (height, width)
            augment: Whether to apply data augmentation
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.augment = augment
        
        # Read image ID list
        with open(ids_file, 'r') as f:
            self.ids = [line.strip() for line in f if line.strip()]
        
        self.images_dir = os.path.join(data_dir, 'images')
        self.masks_dir = os.path.join(data_dir, 'masks')
        
        print(f"Loading dataset: {len(self.ids)} images")
    
    def __len__(self):
        return len(self.ids)
    
    def __getitem__(self, idx):
        img_id = self.ids[idx]
        
        # Load image and mask
        img_path = os.path.join(self.images_dir, f'{img_id}.png')
        mask_path = os.path.join(self.masks_dir, f'{img_id}.png')
        
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # Grayscale
        
        # Resize
        image = image.resize(self.img_size, Image.BILINEAR)
        mask = mask.resize(self.img_size, Image.NEAREST)
        
        # Convert to numpy array
        image = np.array(image)
        mask = np.array(mask)
        
        # Data augmentation
        if self.augment:
            image, mask = self.apply_augmentation(image, mask)
        
        # Convert to tensor
        image = self.to_tensor(image)
        mask = torch.from_numpy(mask).float()
        
        # Normalize mask to [0, 1]
        mask = mask / 255.0
        mask = mask.unsqueeze(0)  # Add channel dimension
        
        return image, mask
    
    def apply_augmentation(self, image, mask):
        """Apply data augmentation"""
        # Random horizontal flip
        if np.random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()
        
        # Random vertical flip
        if np.random.random() > 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()
        
        # Random 90 degree rotation
        if np.random.random() > 0.5:
            k = np.random.randint(1, 4)
            image = np.rot90(image, k).copy()
            mask = np.rot90(mask, k).copy()
        
        return image, mask
    
    def to_tensor(self, image):
        """Convert image to tensor and normalize"""
        # Convert to CHW format
        image = image.transpose((2, 0, 1))
        # Normalize to [0, 1]
        image = image / 255.0
        return torch.from_numpy(image).float()


def get_dataloaders(data_dir, batch_size=4, img_size=(256, 256), num_workers=0):
    """
    Create train, validation and test data loaders
    
    Args:
        data_dir: Data directory
        batch_size: Batch size
        img_size: Image size
        num_workers: Number of data loading threads
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create datasets
    train_dataset = SegmentationDataset(
        data_dir,
        os.path.join(data_dir, 'train.txt'),
        img_size=img_size,
        augment=True  # Use data augmentation for training set
    )
    
    val_dataset = SegmentationDataset(
        data_dir,
        os.path.join(data_dir, 'val.txt'),
        img_size=img_size,
        augment=False
    )
    
    test_dataset = SegmentationDataset(
        data_dir,
        os.path.join(data_dir, 'test.txt'),
        img_size=img_size,
        augment=False
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test data loading
    train_loader, val_loader, test_loader = get_dataloaders('data', batch_size=2)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test loading one batch
    for images, masks in train_loader:
        print(f"\nBatch image shape: {images.shape}")
        print(f"Batch mask shape: {masks.shape}")
        print(f"Image value range: [{images.min():.3f}, {images.max():.3f}]")
        print(f"Mask value range: [{masks.min():.3f}, {masks.max():.3f}]")
        break
