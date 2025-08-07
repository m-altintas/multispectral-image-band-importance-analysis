# %% [markdown]
# # EuroSAT Data Loader
# 
# This module provides PyTorch DataLoaders for the EuroSAT dataset with:
# - Proper train/validation/test splits
# - Data augmentation options
# - Support for 13-band multispectral images
# - Configurable batch sizes and workers

# %%
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns

# %%
class EuroSATDataset(Dataset):
    """
    PyTorch Dataset for EuroSAT multispectral satellite images.
    
    Args:
        data_dir: Directory containing .npz files per class
        transform: Optional transforms to apply
        target_transform: Optional transforms for labels
        load_metadata: Whether to load metadata.json for band info
    """
    
    def __init__(self, 
                 data_dir: str = "./eurosat_npz",
                 transform: Optional[callable] = None,
                 target_transform: Optional[callable] = None,
                 load_metadata: bool = True):
        
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.target_transform = target_transform
        
        # Load metadata if available
        self.metadata = None
        if load_metadata:
            metadata_path = self.data_dir / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
        
        # Load all data
        self.X, self.y, self.class_map = self._load_data()
        
        # Create reverse mapping
        self.id_to_class = {v: k for k, v in self.class_map.items()}
        
    def _load_data(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        """Load all EuroSAT data from .npz files."""
        class_files = sorted(list(self.data_dir.glob("*.npz")))
        
        if not class_files:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")
        
        X_all = []
        y_all = []
        class_map = {}
        
        for i, filepath in enumerate(class_files):
            class_name = filepath.stem
            data = np.load(filepath)
            
            X_all.append(data["X"])
            y_all.append(data["y"])
            class_map[class_name] = int(data["y"][0])
            
            print(f"Loaded {class_name}: {data['X'].shape[0]} samples")
        
        X = np.concatenate(X_all, axis=0)
        y = np.concatenate(y_all, axis=0)
        
        print(f"Total dataset: {X.shape[0]} samples, {X.shape[1]} bands, {X.shape[2]}x{X.shape[3]} pixels")
        print(f"Classes: {list(class_map.keys())}")
        
        return X, y, class_map
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (image, label) where image is a tensor of shape (C, H, W)
        """
        image = self.X[idx]
        label = self.y[idx]
        
        # Convert to tensor with correct format (C, H, W)
        if isinstance(image, np.ndarray):
            # Ensure correct format: (H, W, C) -> (C, H, W)
            if image.ndim == 3 and image.shape[2] == 13:
                image = np.transpose(image, (2, 0, 1))
            image = torch.from_numpy(image).float()
        
        label = torch.tensor(label, dtype=torch.long)
        
        # Apply transforms if available
        if self.transform is not None:
            # Convert back to (H, W, C) for Albumentations
            image_np = image.numpy()
            if image_np.ndim == 3 and image_np.shape[0] == 13:
                image_np = np.transpose(image_np, (1, 2, 0))  # (C, H, W) -> (H, W, C)
            
            # Apply Albumentations transforms
            transformed = self.transform(image=image_np)
            image = transformed['image']
            
            # Convert back to tensor with correct format
            if isinstance(image, np.ndarray):
                if image.ndim == 3 and image.shape[2] == 13:
                    image = np.transpose(image, (2, 0, 1))  # (H, W, C) -> (C, H, W)
                image = torch.from_numpy(image).float()
        
        if self.target_transform:
            label = self.target_transform(label)
        
        return image, label
    
    def get_class_names(self) -> list:
        """Get list of class names in order."""
        return [self.id_to_class[i] for i in range(len(self.id_to_class))]
    
    def get_band_names(self) -> list:
        """Get list of band names if metadata is available."""
        if self.metadata:
            return self.metadata.get("band_names", [])
        return [f"B{i:02d}" for i in range(1, 14)]

# %%
class EuroSATTransforms:
    """Collection of transforms for EuroSAT dataset."""
    
    @staticmethod
    def get_train_transforms(
        image_size: int = 64,
        p_flip: float = 0.5,
        p_rotate: float = 0.5,
        p_color_jitter: float = 0.3,
        p_noise: float = 0.1
    ):
        """
        Get training transforms with data augmentation.
        
        Args:
            image_size: Size to resize images to
            p_flip: Probability of horizontal flip
            p_rotate: Probability of rotation
            p_color_jitter: Probability of color jittering
            p_noise: Probability of adding noise
        """
        transforms_list = []
        
        # Geometric transforms
        if p_flip > 0:
            transforms_list.append(
                A.HorizontalFlip(p=p_flip)
            )
        
        if p_rotate > 0:
            transforms_list.append(
                A.Rotate(limit=15, p=p_rotate)
            )
        
        # Color transforms (applied to each band)
        if p_color_jitter > 0:
            transforms_list.extend([
                A.RandomBrightnessContrast(
                    brightness_limit=0.1,
                    contrast_limit=0.1,
                    p=p_color_jitter
                ),
                A.RandomGamma(gamma_limit=(1.0, 1.1), p=p_color_jitter)
            ])
        
        # Noise
        if p_noise > 0:
            transforms_list.append(
                A.GaussNoise(
                    std_range=(5/255.0, 15/255.0),
                    mean_range=(0.0, 0.0),
                    p=p_noise
                )
            )
        
        return A.Compose(transforms_list)
    
    @staticmethod
    def get_val_transforms():
        """Get validation transforms (only normalization)."""
        return None  # No augmentation for validation
    
    @staticmethod
    def get_simple_transforms():
        """Get simple transforms without augmentation (fallback)."""
        return None  # No augmentation

# %%
def create_eurosat_dataloaders(
    data_dir: str = './eurosat_npz',
    batch_size: int = 32,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    use_augmentation: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    shuffle: bool = True,
    seed: int = 42,
    prefetch_factor: int = 2,
    **kwargs
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Create data loaders for EuroSAT dataset.
    
    Args:
        data_dir: Directory containing the NPZ files
        batch_size: Batch size for data loaders
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        test_split: Fraction of data for testing
        use_augmentation: Whether to use data augmentation for training
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        shuffle: Whether to shuffle the training data
        seed: Random seed for reproducibility
        **kwargs: Additional arguments for transforms
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, metadata)
    """
    # Validate splits
    if abs(train_split + val_split + test_split - 1.0) > 1e-6:
        raise ValueError("Train, validation, and test splits must sum to 1.0")
    
    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create base dataset
    dataset = EuroSATDataset(data_dir=data_dir)
    
    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create transforms
    if use_augmentation:
        train_transforms = EuroSATTransforms.get_train_transforms(**kwargs)
        print("[INFO] Using data augmentation for training")
    else:
        train_transforms = None
        print("[INFO] No data augmentation for training")
    
    val_transforms = EuroSATTransforms.get_val_transforms()
    test_transforms = EuroSATTransforms.get_val_transforms()
    
    # Apply transforms to datasets
    train_dataset.dataset.transform = train_transforms
    val_dataset.dataset.transform = val_transforms
    test_dataset.dataset.transform = test_transforms
    
    # Create data loaders with conditional prefetch_factor
    # prefetch_factor can only be used when num_workers > 0
    train_loader_kwargs = {
        'dataset': train_dataset,
        'batch_size': batch_size,
        'shuffle': shuffle,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': True
    }
    
    val_loader_kwargs = {
        'dataset': val_dataset,
        'batch_size': batch_size,
        'shuffle': False,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': False
    }
    
    test_loader_kwargs = {
        'dataset': test_dataset,
        'batch_size': batch_size,
        'shuffle': False,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': False
    }
    
    # Only add prefetch_factor if num_workers > 0
    if num_workers > 0:
        train_loader_kwargs['prefetch_factor'] = prefetch_factor
        val_loader_kwargs['prefetch_factor'] = prefetch_factor
        test_loader_kwargs['prefetch_factor'] = prefetch_factor
    
    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(**val_loader_kwargs)
    test_loader = DataLoader(**test_loader_kwargs)
    
    # Get metadata
    metadata = {
        'num_classes': len(dataset.class_map),
        'class_names': dataset.get_class_names(),
        'band_names': dataset.get_band_names(),
        'num_bands': len(dataset.get_band_names()),
        'image_size': dataset.X.shape[1:],
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset)
    }
    
    print(f"[INFO] Data loaders created successfully")
    print(f"[INFO] Train: {len(train_dataset)} samples")
    print(f"[INFO] Validation: {len(val_dataset)} samples")
    print(f"[INFO] Test: {len(test_dataset)} samples")
    print(f"[INFO] Classes: {metadata['class_names']}")
    print(f"[INFO] Bands: {metadata['band_names']}")
    
    return train_loader, val_loader, test_loader, metadata

# %%
def visualize_eurosat_sample(
    dataset: EuroSATDataset,
    idx: int = 0,
    show_bands: bool = True,
    max_bands: int = 6
):
    """
    Visualize a EuroSAT sample.
    
    Args:
        dataset: EuroSAT dataset
        idx: Sample index
        show_bands: Whether to show individual bands
        max_bands: Maximum number of bands to show
    """
    image, label = dataset[idx]
    
    # Convert to numpy for visualization
    if isinstance(image, torch.Tensor):
        image = image.numpy()
    
    class_name = dataset.id_to_class[label.item()]
    band_names = dataset.get_band_names()
    
    print(f"Sample {idx}: Class = {class_name} (ID: {label.item()})")
    print(f"Image shape: {image.shape}")
    
    if show_bands and len(band_names) > 0:
        # Show first few bands
        n_bands = min(max_bands, len(band_names))
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i in range(n_bands):
            ax = axes[i]
            band_data = image[i]
            
            im = ax.imshow(band_data, cmap='viridis')
            ax.set_title(f"{band_names[i]}")
            ax.axis('off')
            
            # Add colorbar
            plt.colorbar(im, ax=ax, shrink=0.8)
        
        # Hide unused subplots
        for i in range(n_bands, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f"EuroSAT Sample - Class: {class_name}")
        plt.tight_layout()
        plt.show()
    
    # Show RGB composite (bands 4, 3, 2 for Sentinel-2)
    if len(band_names) >= 4:
        rgb_indices = [3, 2, 1]  # B04, B03, B02
        rgb_image = image[rgb_indices]
        
        # Normalize for visualization
        rgb_image = (rgb_image - rgb_image.min()) / (rgb_image.max() - rgb_image.min())
        
        plt.figure(figsize=(8, 8))
        plt.imshow(np.transpose(rgb_image, (1, 2, 0)))
        plt.title(f"RGB Composite (B04, B03, B02) - Class: {class_name}")
        plt.axis('off')
        plt.show()

# %%
if __name__ == "__main__":
    # Example usage
    print("Testing EuroSAT DataLoader...")
    
    # Create dataloaders
    train_loader, val_loader, test_loader, info = create_eurosat_dataloaders(
        batch_size=16,
        use_augmentation=True
    )
    
    # Test a batch
    for batch_idx, (images, labels) in enumerate(train_loader):
        print(f"Batch {batch_idx}: {images.shape}, {labels.shape}")
        print(f"Labels: {labels}")
        break
    
    # Visualize a sample
    dataset = EuroSATDataset()
    visualize_eurosat_sample(dataset, idx=0) 