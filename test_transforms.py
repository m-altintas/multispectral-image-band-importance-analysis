# %% [markdown]
# # Test Transforms
# 
# This script tests if transforms are being applied correctly.

# %%
import torch
import numpy as np
from pathlib import Path
import sys

# Add current directory to path for imports
sys.path.append('.')

from data_loader_oscd import OSCDDataset, OSCDTransforms

# %%
def test_transforms():
    """Test if transforms are being applied."""
    print("=" * 50)
    print("TESTING TRANSFORMS")
    print("=" * 50)
    
    # Create dataset without transforms
    dataset_no_transform = OSCDDataset(
        data_dir="./oscd_npz",
        max_samples_per_city=2
    )
    
    # Create dataset with transforms
    transforms = OSCDTransforms.get_train_transforms(target_size=64)
    dataset_with_transform = OSCDDataset(
        data_dir="./oscd_npz",
        max_samples_per_city=2,
        transform=transforms
    )
    
    print(f"Dataset without transforms: {len(dataset_no_transform)} samples")
    print(f"Dataset with transforms: {len(dataset_with_transform)} samples")
    
    # Get first sample from each
    if len(dataset_no_transform) > 0:
        img_pair_no, label_no = dataset_no_transform[0]
        print(f"\nWithout transforms:")
        print(f"  image_pair shape: {img_pair_no.shape}")
        print(f"  label shape: {label_no.shape}")
    
    if len(dataset_with_transform) > 0:
        img_pair_with, label_with = dataset_with_transform[0]
        print(f"\nWith transforms:")
        print(f"  image_pair shape: {img_pair_with.shape}")
        print(f"  label shape: {label_with.shape}")
    
    # Test the transform directly
    print(f"\nTesting transform directly:")
    if len(dataset_no_transform) > 0:
        # Get raw data
        raw_img_pair = dataset_no_transform.X[0][0]  # First sample from first city
        print(f"  Raw image shape: {raw_img_pair.shape}")
        
        # Apply transform manually
        # Need to handle the image pair format
        before_img = raw_img_pair  # (13, H, W)
        after_img = dataset_no_transform.X[0][1]  # (13, H, W)
        
        # Transpose for Albumentations
        before_img = np.transpose(before_img, (1, 2, 0))  # (H, W, 13)
        after_img = np.transpose(after_img, (1, 2, 0))    # (H, W, 13)
        
        # Apply transforms
        transformed_before = transforms(image=before_img)['image']
        transformed_after = transforms(image=after_img)['image']
        
        # Stack
        transformed_pair = torch.stack([transformed_before, transformed_after], dim=0)
        print(f"  Transformed pair shape: {transformed_pair.shape}")

# %%
if __name__ == "__main__":
    test_transforms() 