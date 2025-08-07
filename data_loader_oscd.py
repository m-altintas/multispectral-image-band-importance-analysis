# %% [markdown]
# # OSCD Data Loader
# 
# This module provides PyTorch DataLoaders for the OSCD dataset with:
# - Support for image pairs (before/after) for change detection
# - Proper train/validation/test splits
# - Data augmentation options
# - Binary change detection labels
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
from typing import Tuple, Optional, Dict, Any, List
import matplotlib.pyplot as plt
import seaborn as sns

# %%
class OSCDDataset(Dataset):
    """
    PyTorch Dataset for OSCD multispectral satellite image pairs.
    
    Args:
        data_dir: Directory containing .npz files per city
        transform: Optional transforms to apply
        target_transform: Optional transforms for labels
        load_metadata: Whether to load metadata.json for band info
        max_samples_per_city: Maximum samples to load per city (None for all)
        city_filter: Optional list of city names to filter for (e.g., for train/val/test splits)
    """
    
    def __init__(self, 
                 data_dir: str = "./oscd_npz",
                 transform: Optional[callable] = None,
                 target_transform: Optional[callable] = None,
                 load_metadata: bool = True,
                 max_samples_per_city: Optional[int] = None,
                 city_filter: Optional[List[str]] = None):
        
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.target_transform = target_transform
        self.max_samples_per_city = max_samples_per_city
        self.city_filter = city_filter
        
        # Load metadata if available
        self.metadata = None
        if load_metadata:
            metadata_path = self.data_dir / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
        
        # Load all data
        self.X, self.y, self.city_map = self._load_data()
        
    def _load_data(self) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, int]]:
        """Load all OSCD data from .npz files."""
        city_files = sorted(list(self.data_dir.glob("*.npz")))
        
        if not city_files:
            raise FileNotFoundError(f"No .npz files found in {self.data_dir}")
        
        X_all = []
        y_all = []
        city_map = {}
        
        for i, filepath in enumerate(city_files):
            city_name = filepath.stem
            
            # Apply city filter if specified
            if self.city_filter and city_name not in self.city_filter:
                continue

            data = np.load(filepath)
            
            X = data["X"]  # Shape: (N, 2, 13, H, W)
            y = data["y"]  # Shape: (N, H, W) or (N,)
            
            # Limit samples if specified
            if self.max_samples_per_city is not None:
                max_samples = min(self.max_samples_per_city, len(X))
                X = X[:max_samples]
                y = y[:max_samples]
            
            X_all.append(X)
            y_all.append(y)
            city_map[city_name] = i
            
            print(f"Loaded {city_name}: {X.shape[0]} samples, shape: {X.shape}")
        
        print(f"Total cities: {len(city_map)}")
        print(f"Total samples: {sum(len(x) for x in X_all)}")
        
        return X_all, y_all, city_map
    
    def __len__(self) -> int:
        return sum(len(x) for x in self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample."""
        # Find which city and sample index
        city_idx = 0
        sample_idx = idx
        
        for city_data in self.X:
            if sample_idx < len(city_data):
                break
            sample_idx -= len(city_data)
            city_idx += 1
        
        # Get the sample
        # OSCD data structure: X is (N, 13, H, W) where N=2 samples per city
        # We need to create image pairs from consecutive samples
        if sample_idx < len(self.X[city_idx]) - 1:
            # Use current sample and next sample as before/after pair
            before_img = self.X[city_idx][sample_idx]      # Shape: (13, H, W)
            after_img = self.X[city_idx][sample_idx + 1]   # Shape: (13, H, W)
            label = self.y[city_idx]                       # Shape: (H, W) - 2D mask
        else:
            # For the last sample, use the previous sample as before
            before_img = self.X[city_idx][sample_idx - 1]  # Shape: (13, H, W)
            after_img = self.X[city_idx][sample_idx]       # Shape: (13, H, W)
            label = self.y[city_idx]                       # Shape: (H, W) - 2D mask
        
        # Convert to numpy for Albumentations
        before_img = before_img.astype(np.float32)
        after_img = after_img.astype(np.float32)
        
        # Convert label to torch tensor
        if label.ndim == 0:  # Scalar label
            label = torch.tensor(label, dtype=torch.long)
        else:  # Image label
            label = torch.from_numpy(label).float()
            
        # Process label for change detection
        # OSCD labels: 1 = no change, 2 = change
        # Label format: (2, H) - 1D array per row, not 2D mask
        if label.ndim == 2:  # (2, H) format
            # Count pixels with value 2 (change) vs total pixels
            change_pixels = (label == 2).float().sum()
            total_pixels = label.numel()
            change_ratio = change_pixels / total_pixels
            # Convert to binary: if >0.01% pixels show change, consider it changed
            # (Very low threshold since changes are extremely sparse)
            binary_label = 1.0 if change_ratio > 0.0001 else 0.0
        else:  # Scalar or 1D
            # If any pixel has value 2, it's a change
            binary_label = 1.0 if (label == 2).any() else 0.0
            
        # Convert binary label to tensor
        binary_label = torch.tensor(binary_label, dtype=torch.float32)
        
        # Apply transforms
        if self.transform:
            # Transpose to (H, W, 13) for Albumentations
            before_img = np.transpose(before_img, (1, 2, 0))  # (H, W, 13)
            after_img = np.transpose(after_img, (1, 2, 0))    # (H, W, 13)
            
            # Apply transforms
            transformed_before = self.transform(image=before_img)['image']
            transformed_after = self.transform(image=after_img)['image']
            
            # ToTensorV2 already gives us (C, H, W) format
            image_pair = torch.stack([transformed_before, transformed_after], dim=0)
        else:
            # No transforms - convert numpy arrays to torch tensors
            before_tensor = torch.from_numpy(before_img).float()
            after_tensor = torch.from_numpy(after_img).float()
            image_pair = torch.stack([before_tensor, after_tensor], dim=0)
            
        if self.target_transform:
            binary_label = self.target_transform(binary_label)
            
        return image_pair, binary_label
    
    def get_city_names(self) -> list:
        """Get list of city names in order."""
        return list(self.city_map.keys())
    
    def get_band_names(self) -> list:
        """Get list of band names if metadata is available."""
        if self.metadata:
            return self.metadata.get("band_names", [])
        return [f"B{i:02d}" for i in range(1, 14)]
    
    def get_sample_shape(self) -> Tuple[int, int, int, int]:
        """Get shape of a single sample (2, 13, H, W)."""
        if self.X:
            return self.X[0].shape[1:]  # Remove batch dimension
        return (2, 13, 64, 64)  # Default

# %%
class OSCDTransforms:
    """Collection of transforms for OSCD dataset."""
    
    @staticmethod
    def get_train_transforms(
        p_flip: float = 0.5,
        p_rotate: float = 0.5,
        p_color_jitter: float = 0.3,
        p_noise: float = 0.1,
        target_size: int = 64
    ):
        """
        Get training transforms with data augmentation.
        
        Args:
            p_flip: Probability of horizontal flip
            p_rotate: Probability of rotation
            p_color_jitter: Probability of color jittering
            p_noise: Probability of adding noise
            target_size: Target image size (default: 64 for ViT)
        """
        transforms_list = []
        
        # Resize to target size first
        transforms_list.append(
            A.Resize(target_size, target_size)
        )
        
        # Geometric transforms (applied to both images in pair)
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
                A.GaussNoise(var_limit=(5.0, 15.0), p=p_noise)
            )
        
        # Normalization and tensor conversion
        transforms_list.append(ToTensorV2())
        
        return A.Compose(transforms_list)
    
    @staticmethod
    def get_val_transforms(target_size: int = 64):
        """Get validation transforms (only resizing and normalization)."""
        return A.Compose([
            A.Resize(target_size, target_size),
            ToTensorV2()
        ])

# %%
def custom_collate_fn(batch):
    """Custom collate function to handle variable-sized images."""
    # Separate image pairs and labels
    image_pairs = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    # Return as lists since we can't batch different sizes
    return image_pairs, labels

def create_oscd_dataloaders(
    data_dir: str = "./oscd_npz",
    batch_size: int = 16,
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 4,
    seed: int = 42,
    use_augmentation: bool = True,
    max_samples_per_city: Optional[int] = None,
    target_size: int = 64,
    **augmentation_kwargs
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Create train/val/test dataloaders for OSCD.
    
    Args:
        data_dir: Directory containing OSCD .npz files
        batch_size: Batch size for all dataloaders
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        test_split: Fraction of data for testing
        num_workers: Number of workers for data loading
        seed: Random seed for reproducibility
        use_augmentation: Whether to use data augmentation
        max_samples_per_city: Maximum samples per city
        target_size: Target image size for resizing
        **augmentation_kwargs: Additional arguments for augmentation
    
    Returns:
        train_loader, val_loader, test_loader, dataset_info
    """
    
    # Set random seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create dataset
    dataset = OSCDDataset(
        data_dir=data_dir,
        max_samples_per_city=max_samples_per_city
    )
    
    # Split cities instead of individual samples to prevent data leakage
    city_names = dataset.get_city_names()
    num_cities = len(city_names)
    
    # Shuffle cities
    np.random.shuffle(city_names)
    
    # Calculate split sizes
    train_cities = int(train_split * num_cities)
    val_cities = int(val_split * num_cities)
    test_cities = num_cities - train_cities - val_cities
    
    train_city_names = city_names[:train_cities]
    val_city_names = city_names[train_cities:train_cities + val_cities]
    test_city_names = city_names[train_cities + val_cities:]
    
    print(f"City splits:")
    print(f"  Train cities: {train_city_names}")
    print(f"  Val cities: {val_city_names}")
    print(f"  Test cities: {test_city_names}")
    
    # Create separate datasets for each split
    train_dataset = OSCDDataset(
        data_dir=data_dir,
        max_samples_per_city=max_samples_per_city,
        city_filter=train_city_names
    )
    
    val_dataset = OSCDDataset(
        data_dir=data_dir,
        max_samples_per_city=max_samples_per_city,
        city_filter=val_city_names
    )
    
    test_dataset = OSCDDataset(
        data_dir=data_dir,
        max_samples_per_city=max_samples_per_city,
        city_filter=test_city_names
    )
    
    # Apply transforms
    if use_augmentation:
        train_transforms = OSCDTransforms.get_train_transforms(target_size=target_size, **augmentation_kwargs)
        val_transforms = OSCDTransforms.get_val_transforms(target_size=target_size)
        
        train_dataset.transform = train_transforms
        val_dataset.transform = val_transforms
        test_dataset.transform = val_transforms
    
    # Create dataloaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    
    # Prepare dataset info
    dataset_info = {
        "num_cities": len(dataset.city_map),
        "city_names": dataset.get_city_names(),
        "band_names": dataset.get_band_names(),
        "sample_shape": (2, 13, target_size, target_size) if use_augmentation else dataset.get_sample_shape(),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "train_cities": train_city_names,
        "val_cities": val_city_names,
        "test_cities": test_city_names,
        "metadata": dataset.metadata,
        "target_size": target_size
    }
    
    print(f"Dataset splits: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    print(f"Cities: {dataset_info['city_names']}")
    print(f"Bands: {dataset_info['band_names']}")
    print(f"Sample shape: {dataset_info['sample_shape']}")
    print(f"Target size: {target_size}x{target_size}")
    print(f"Transforms applied: {use_augmentation}")
    
    return train_loader, val_loader, test_loader, dataset_info

# %%
def visualize_oscd_sample(
    dataset: OSCDDataset,
    idx: int = 0,
    show_bands: bool = True,
    max_bands: int = 4
):
    """
    Visualize an OSCD sample.
    
    Args:
        dataset: OSCD dataset
        idx: Sample index
        show_bands: Whether to show individual bands
        max_bands: Maximum number of bands to show
    """
    image_pair, label = dataset[idx]
    
    # Convert to numpy for visualization
    if isinstance(image_pair, torch.Tensor):
        image_pair = image_pair.numpy()
    if isinstance(label, torch.Tensor):
        label = label.numpy()
    
    band_names = dataset.get_band_names()
    
    print(f"Sample {idx}: Image pair shape: {image_pair.shape}")
    print(f"Label shape: {label.shape}")
    
    # Debug: Print more details about the data structure
    print(f"Image pair type: {type(image_pair)}")
    print(f"Label type: {type(label)}")
    if hasattr(image_pair, 'shape'):
        print(f"Image pair dimensions: {image_pair.ndim}")
    if hasattr(label, 'shape'):
        print(f"Label dimensions: {label.ndim}")
    
    # Handle different data structures
    if image_pair.ndim == 3:  # (13, H, W) - single image
        # This is a single image, not a pair
        single_image = image_pair
        image_height, image_width = single_image.shape[1], single_image.shape[2]
        
        # Create subplot layout based on what we want to show
        if show_bands:
            # Show RGB + individual bands + label
            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        else:
            # Show just RGB + label
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes = axes.reshape(1, -1)  # Make it 2D for consistency
        
        # Show RGB composite
        if len(band_names) >= 4:
            rgb_indices = [3, 2, 1]  # B04, B03, B02
            rgb_image = single_image[rgb_indices]  # Shape: (3, H, W)
            rgb_image = (rgb_image - rgb_image.min()) / (rgb_image.max() - rgb_image.min())
            
            axes[0, 0].imshow(np.transpose(rgb_image, (1, 2, 0)))
            axes[0, 0].set_title("RGB Composite (B04, B03, B02)")
            axes[0, 0].axis('off')
        
        # Show label
        if label.ndim == 1:  # 1D label (change percentage or scalar)
            axes[0, 1].text(0.5, 0.5, f"Change: {label[0] if len(label) > 0 else 'N/A'}", 
                           ha='center', va='center', transform=axes[0, 1].transAxes, fontsize=12)
            axes[0, 1].set_title("Change Label (1D)")
            axes[0, 1].axis('off')
        elif label.ndim == 2:  # 2D label (change mask)
            axes[0, 1].imshow(label, cmap='Reds')
            axes[0, 1].set_title("Change Label (2D)")
            axes[0, 1].axis('off')
        else:  # Scalar label
            axes[0, 1].text(0.5, 0.5, f"Change: {label}", 
                           ha='center', va='center', transform=axes[0, 1].transAxes, fontsize=12)
            axes[0, 1].set_title("Change Label (Scalar)")
            axes[0, 1].axis('off')
        
        # Show individual bands if requested
        if show_bands and len(band_names) > 0:
            n_bands = min(max_bands, len(band_names))
            
            for i in range(n_bands):
                if i < 2:  # First two bands go in second row
                    ax = axes[1, i]
                else:  # Additional bands go in remaining slots
                    ax = axes[1, i + 1]
                
                band_data = single_image[i]
                
                im = ax.imshow(band_data, cmap='viridis')
                ax.set_title(f"{band_names[i]}")
                ax.axis('off')
                
                plt.colorbar(im, ax=ax, shrink=0.8)
            
            # Hide unused subplots
            for i in range(n_bands + 1, 4):
                axes[1, i].axis('off')
    
    elif image_pair.ndim == 4:  # (2, 13, H, W) - image pair
        # This is a proper image pair
        before_image = image_pair[0]  # Shape: (13, H, W)
        after_image = image_pair[1]   # Shape: (13, H, W)
        
        # Create subplot layout
        if show_bands:
            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        else:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            axes = axes.reshape(1, -1)  # Make it 2D for consistency
        
        # Show RGB composites
        if len(band_names) >= 4:
            rgb_indices = [3, 2, 1]  # B04, B03, B02
            
            # Before image
            before_rgb = before_image[rgb_indices]
            before_rgb = (before_rgb - before_rgb.min()) / (before_rgb.max() - before_rgb.min())
            axes[0, 0].imshow(np.transpose(before_rgb, (1, 2, 0)))
            axes[0, 0].set_title("Before Image (RGB)")
            axes[0, 0].axis('off')
            
            # After image
            after_rgb = after_image[rgb_indices]
            after_rgb = (after_rgb - after_rgb.min()) / (after_rgb.max() - after_rgb.min())
            axes[0, 1].imshow(np.transpose(after_rgb, (1, 2, 0)))
            axes[0, 1].set_title("After Image (RGB)")
            axes[0, 1].axis('off')
            
            # Difference image
            diff_rgb = np.abs(after_rgb - before_rgb)
            axes[0, 2].imshow(np.transpose(diff_rgb, (1, 2, 0)), cmap='hot')
            axes[0, 2].set_title("Difference (RGB)")
            axes[0, 2].axis('off')
        
        # Show label
        if label.ndim == 1:  # 1D label
            axes[0, 3].text(0.5, 0.5, f"Change: {label[0] if len(label) > 0 else 'N/A'}", 
                           ha='center', va='center', transform=axes[0, 3].transAxes, fontsize=12)
            axes[0, 3].set_title("Change Label (1D)")
            axes[0, 3].axis('off')
        elif label.ndim == 2:  # 2D label
            axes[0, 3].imshow(label, cmap='Reds')
            axes[0, 3].set_title("Change Label (2D)")
            axes[0, 3].axis('off')
        else:  # Scalar label
            axes[0, 3].text(0.5, 0.5, f"Change: {label}", 
                           ha='center', va='center', transform=axes[0, 3].transAxes, fontsize=12)
            axes[0, 3].set_title("Change Label (Scalar)")
            axes[0, 3].axis('off')
        
        # Show individual bands if requested
        if show_bands and len(band_names) > 0:
            n_bands = min(max_bands, len(band_names))
            
            for i in range(n_bands):
                ax = axes[1, i]
                band_data = before_image[i]
                
                im = ax.imshow(band_data, cmap='viridis')
                ax.set_title(f"Before - {band_names[i]}")
                ax.axis('off')
                
                plt.colorbar(im, ax=ax, shrink=0.8)
    
    else:
        # Unknown data structure
        print(f"Warning: Unknown image pair structure with {image_pair.ndim} dimensions")
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.text(0.5, 0.5, f"Unknown data structure\nShape: {image_pair.shape}", 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title("Data Structure Error")
        ax.axis('off')
    
    plt.suptitle("OSCD Sample - Image and Change Detection")
    plt.tight_layout()
    plt.show()

# %%
def analyze_oscd_dataset(dataset: OSCDDataset):
    """Analyze the OSCD dataset statistics."""
    print("=== OSCD Dataset Analysis ===")
    
    # Count samples per city
    city_counts = {}
    for i, city_data in enumerate(dataset.X):
        city_name = dataset.get_city_names()[i]
        city_counts[city_name] = len(city_data)
    
    print(f"Total samples: {len(dataset)}")
    print(f"Number of cities: {len(city_counts)}")
    print("\nSamples per city:")
    for city, count in sorted(city_counts.items()):
        print(f"  {city}: {count}")
    
    # Analyze labels
    if dataset.y:
        all_labels = []
        for city_labels in dataset.y:
            if city_labels.ndim == 0:  # Scalar labels
                all_labels.extend(city_labels.flatten())
            else:  # Image labels
                all_labels.extend(city_labels.flatten())
        
        all_labels = np.array(all_labels)
        unique_labels, counts = np.unique(all_labels, return_counts=True)
        
        print(f"\nLabel distribution:")
        for label, count in zip(unique_labels, counts):
            percentage = (count / len(all_labels)) * 100
            print(f"  Label {label}: {count} ({percentage:.1f}%)")
    
    # Show sample shapes
    if dataset.X:
        sample_shape = dataset.get_sample_shape()
        print(f"\nSample shape: {sample_shape}")
        print(f"Band names: {dataset.get_band_names()}")

# %%
if __name__ == "__main__":
    # Example usage
    print("Testing OSCD DataLoader...")
    
    # Create dataloaders
    train_loader, val_loader, test_loader, info = create_oscd_dataloaders(
        batch_size=8,
        use_augmentation=True,
        max_samples_per_city=100  # Limit for testing
    )
    
    # Test a batch
    for batch_idx, (image_pairs, labels) in enumerate(train_loader):
        print(f"Batch {batch_idx}: {image_pairs.shape}, {labels.shape}")
        print(f"Labels: {labels}")
        break
    
    # Analyze dataset
    dataset = OSCDDataset(max_samples_per_city=100)
    analyze_oscd_dataset(dataset)
    
    # Visualize a sample
    visualize_oscd_sample(dataset, idx=0) 