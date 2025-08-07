# %% [markdown]
# # EuroSAT Data Loader with Band Selection
# 
# This module provides PyTorch DataLoaders for the EuroSAT dataset with:
# - Band selection capability (train on only specific bands)
# - Proper train/validation/test splits
# - Data augmentation options
# - Support for multispectral images with configurable bands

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
from typing import Tuple, Optional, Dict, Any, List
import matplotlib.pyplot as plt
import seaborn as sns

# %%
class EuroSATBandDataset(Dataset):
    """
    PyTorch Dataset for EuroSAT multispectral satellite images with band selection.
    
    Args:
        data_dir: Directory containing .npz files per class
        selected_bands: List of band indices to use (0-12 for B01-B12)
        transform: Optional transforms to apply
        target_transform: Optional transforms for labels
        load_metadata: Whether to load metadata.json for band info
    """
    
    def __init__(self, 
                 data_dir: str = "./eurosat_npz",
                 selected_bands: List[int] = None,
                 transform: Optional[callable] = None,
                 target_transform: Optional[callable] = None,
                 load_metadata: bool = True):
        
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.target_transform = target_transform
        
        # Set selected bands (default to all bands if None)
        if selected_bands is None:
            self.selected_bands = list(range(13))  # All 13 bands
        else:
            self.selected_bands = selected_bands
        
        # Validate band indices
        if not all(0 <= band < 13 for band in self.selected_bands):
            raise ValueError("Band indices must be between 0 and 12")
        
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
        
        print(f"Dataset initialized with {len(self.selected_bands)} bands: {self.selected_bands}")
        if self.metadata:
            band_names = self.metadata.get("band_names", [])
            selected_band_names = [band_names[i] for i in self.selected_bands]
            print(f"Selected bands: {selected_band_names}")
        
    def _load_data(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        """Load all EuroSAT data from .npz files and select specific bands."""
        class_files = sorted(list(self.data_dir.glob("*.npz")))
        
        if not class_files:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")
        
        X_all = []
        y_all = []
        class_map = {}
        
        for i, filepath in enumerate(class_files):
            class_name = filepath.stem
            data = np.load(filepath)
            
            # Select only the specified bands
            X_class = data["X"][:, self.selected_bands, :, :]
            y_class = data["y"]
            
            X_all.append(X_class)
            y_all.append(y_class)
            class_map[class_name] = int(data["y"][0])
            
            print(f"Loaded {class_name}: {X_class.shape[0]} samples, {X_class.shape[1]} bands")
        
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
            # Data is already in (C, H, W) format from the loading
            # No need to transpose since we loaded it correctly
            image = torch.from_numpy(image).float()
        
        label = torch.tensor(label, dtype=torch.long)
        
        # Apply transforms if available
        if self.transform is not None:
            # Convert back to (H, W, C) for Albumentations
            image_np = image.numpy()
            if image_np.ndim == 3:
                image_np = np.transpose(image_np, (1, 2, 0))  # (C, H, W) -> (H, W, C)
            
            # Apply Albumentations transforms
            transformed = self.transform(image=image_np)
            image = transformed['image']
            
            # Convert back to tensor with correct format
            if isinstance(image, np.ndarray):
                if image.ndim == 3:
                    image = np.transpose(image, (2, 0, 1))  # (H, W, C) -> (C, H, W)
                image = torch.from_numpy(image).float()
        
        if self.target_transform:
            label = self.target_transform(label)
        
        return image, label
    
    def get_class_names(self) -> list:
        """Get list of class names in order."""
        return [self.id_to_class[i] for i in range(len(self.id_to_class))]
    
    def get_band_names(self) -> list:
        """Get list of selected band names if metadata is available."""
        if self.metadata:
            all_band_names = self.metadata.get("band_names", [])
            return [all_band_names[i] for i in self.selected_bands]
        return [f"B{i+1:02d}" for i in self.selected_bands]
    
    def get_num_bands(self) -> int:
        """Get number of selected bands."""
        return len(self.selected_bands)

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
        
        # Normalize to [0, 1] range
        transforms_list.append(
            A.Normalize(
                mean=[0.0] * 13,  # Will be adjusted based on actual bands
                std=[1.0] * 13,
                max_pixel_value=65535.0
            )
        )
        
        transforms_list.append(ToTensorV2())
        
        return A.Compose(transforms_list)
    
    @staticmethod
    def get_val_transforms():
        """Get validation transforms (no augmentation)."""
        return A.Compose([
            A.Normalize(
                mean=[0.0] * 13,  # Will be adjusted based on actual bands
                std=[1.0] * 13,
                max_pixel_value=65535.0
            ),
            ToTensorV2()
        ])
    
    @staticmethod
    def get_simple_transforms():
        """Get simple transforms without normalization."""
        return A.Compose([
            ToTensorV2()
        ])

def create_eurosat_band_dataloaders(
    data_dir: str = './eurosat_npz',
    selected_bands: List[int] = None,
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
    Create data loaders for EuroSAT dataset with band selection.
    
    Args:
        data_dir: Directory containing the NPZ files
        selected_bands: List of band indices to use (0-12 for B01-B12)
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
    
    # Create base dataset with band selection
    dataset = EuroSATBandDataset(data_dir=data_dir, selected_bands=selected_bands)
    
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
    
    # Add prefetch_factor if num_workers > 0
    if num_workers > 0:
        train_loader_kwargs['prefetch_factor'] = prefetch_factor
        val_loader_kwargs['prefetch_factor'] = prefetch_factor
        test_loader_kwargs['prefetch_factor'] = prefetch_factor
    
    # Create data loaders
    train_loader = DataLoader(**train_loader_kwargs)
    val_loader = DataLoader(**val_loader_kwargs)
    test_loader = DataLoader(**test_loader_kwargs)
    
    # Prepare metadata
    metadata = {
        'class_names': dataset.get_class_names(),
        'band_names': dataset.get_band_names(),
        'selected_bands': dataset.selected_bands,
        'num_bands': dataset.get_num_bands(),
        'num_classes': len(dataset.get_class_names()),
        'total_samples': total_size,
        'train_samples': train_size,
        'val_samples': val_size,
        'test_samples': test_size
    }
    
    print(f"\nData loaders created:")
    print(f"  Training: {len(train_loader)} batches")
    print(f"  Validation: {len(val_loader)} batches")
    print(f"  Test: {len(test_loader)} batches")
    print(f"  Bands: {metadata['band_names']}")
    print(f"  Classes: {metadata['class_names']}")
    
    return train_loader, val_loader, test_loader, metadata

def visualize_eurosat_band_sample(
    dataset: EuroSATBandDataset,
    idx: int = 0,
    show_bands: bool = True,
    max_bands: int = 6
):
    """
    Visualize a sample from the EuroSAT dataset with selected bands.
    
    Args:
        dataset: EuroSATBandDataset instance
        idx: Index of the sample to visualize
        show_bands: Whether to show individual bands
        max_bands: Maximum number of bands to show
    """
    image, label = dataset[idx]
    
    # Convert to numpy for visualization
    if isinstance(image, torch.Tensor):
        image = image.numpy()
    
    # Ensure correct format for visualization
    if image.ndim == 3 and image.shape[0] <= image.shape[1]:
        # (C, H, W) format
        pass
    else:
        # (H, W, C) format
        image = np.transpose(image, (1, 2, 0))
    
    class_name = dataset.get_class_names()[label]
    band_names = dataset.get_band_names()
    
    print(f"Sample {idx}: {class_name}")
    print(f"Image shape: {image.shape}")
    print(f"Bands: {band_names}")
    
    if show_bands and image.shape[2] > 1:
        # Show individual bands
        num_bands = min(image.shape[2], max_bands)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i in range(num_bands):
            if i < len(band_names):
                band_name = band_names[i]
            else:
                band_name = f"Band {i}"
            
            axes[i].imshow(image[:, :, i], cmap='gray')
            axes[i].set_title(f"{band_name}")
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(num_bands, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle(f"Sample {idx}: {class_name} - Selected Bands")
        plt.tight_layout()
        plt.show()
    
    # Show RGB composite if we have at least 3 bands
    if image.shape[2] >= 3:
        # Create RGB composite (using first 3 bands)
        rgb_composite = image[:, :, :3]
        
        # Normalize for visualization
        rgb_composite = (rgb_composite - rgb_composite.min()) / (rgb_composite.max() - rgb_composite.min())
        
        plt.figure(figsize=(8, 8))
        plt.imshow(rgb_composite)
        plt.title(f"Sample {idx}: {class_name} - RGB Composite (Bands {band_names[:3]})")
        plt.axis('off')
        plt.show()

# %%
if __name__ == "__main__":
    # Example usage
    print("Testing EuroSAT Band Data Loader...")
    
    # Test with different band selections
    band_configs = [
        ([0, 1, 2], "RGB (B01, B02, B03)"),
        ([3, 4, 5], "NIR (B04, B05, B06)"),
        ([0, 1, 2, 3, 4, 5], "RGB + NIR (6 bands)"),
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "All bands (13 bands)")
    ]
    
    for selected_bands, description in band_configs:
        print(f"\n{'='*50}")
        print(f"Testing: {description}")
        print(f"Selected bands: {selected_bands}")
        
        try:
            # Create dataset
            dataset = EuroSATBandDataset(
                data_dir="./eurosat_npz",
                selected_bands=selected_bands
            )
            
            # Test data loading
            image, label = dataset[0]
            print(f"Sample shape: {image.shape}")
            print(f"Label: {label}")
            print(f"Class: {dataset.get_class_names()[label]}")
            print(f"Band names: {dataset.get_band_names()}")
            
            # Create data loaders
            train_loader, val_loader, test_loader, metadata = create_eurosat_band_dataloaders(
                data_dir="./eurosat_npz",
                selected_bands=selected_bands,
                batch_size=4,
                use_augmentation=False
            )
            
            # Test batch loading
            for batch_idx, (images, labels) in enumerate(train_loader):
                print(f"Batch {batch_idx}: {images.shape}, {labels.shape}")
                break
            
            print("✓ Success!")
            
        except Exception as e:
            print(f"✗ Error: {e}")
    
    print(f"\n{'='*50}")
    print("Testing completed!") 