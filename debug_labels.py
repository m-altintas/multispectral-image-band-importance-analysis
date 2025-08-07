# %% [markdown]
# # Debug OSCD Labels
# 
# This script investigates the actual label values in the OSCD dataset.

# %%
import torch
import numpy as np
from pathlib import Path
import sys

# Add current directory to path for imports
sys.path.append('.')

from data_loader_oscd import OSCDDataset

# %%
def debug_raw_labels():
    """Debug the raw label values."""
    print("=" * 60)
    print("DEBUGGING RAW LABELS")
    print("=" * 60)
    
    # Create dataset
    dataset = OSCDDataset(
        data_dir="./oscd_npz",
        max_samples_per_city=5
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Debug raw labels
    for i in range(min(5, len(dataset))):
        # Get raw data
        city_idx = 0
        sample_idx = i
        
        for city_data in dataset.X:
            if sample_idx < len(city_data):
                break
            sample_idx -= len(city_data)
            city_idx += 1
        
        # Get raw label
        raw_label = dataset.y[city_idx]
        
        print(f"\nSample {i}:")
        print(f"  City index: {city_idx}")
        print(f"  Sample index: {sample_idx}")
        print(f"  Raw label shape: {raw_label.shape}")
        print(f"  Raw label dtype: {raw_label.dtype}")
        print(f"  Raw label unique values: {np.unique(raw_label)}")
        print(f"  Raw label min/max: {raw_label.min()}/{raw_label.max()}")
        
        # Show some sample values
        if raw_label.ndim == 2:
            print(f"  Sample values (top-left 5x5):")
            print(raw_label[:5, :5])
        
        # Test our processing logic
        if raw_label.ndim == 2:  # 2D mask
            change_pixels = (raw_label == 2).sum()
            total_pixels = raw_label.size
            change_ratio = change_pixels / total_pixels
            binary_label = 1.0 if change_ratio > 0.1 else 0.0
            print(f"  Change pixels: {change_pixels}")
            print(f"  Total pixels: {total_pixels}")
            print(f"  Change ratio: {change_ratio:.4f}")
            print(f"  Binary label: {binary_label}")
        else:  # Scalar or 1D
            has_change = (raw_label == 2).any()
            binary_label = 1.0 if has_change else 0.0
            print(f"  Has change (value 2): {has_change}")
            print(f"  Binary label: {binary_label}")

# %%
def debug_dataset_output():
    """Debug what the dataset actually returns."""
    print("\n" + "=" * 60)
    print("DEBUGGING DATASET OUTPUT")
    print("=" * 60)
    
    # Create dataset
    dataset = OSCDDataset(
        data_dir="./oscd_npz",
        max_samples_per_city=5
    )
    
    for i in range(min(5, len(dataset))):
        image_pair, binary_label = dataset[i]
        
        print(f"\nSample {i}:")
        print(f"  Image pair shape: {image_pair.shape}")
        print(f"  Binary label shape: {binary_label.shape}")
        print(f"  Binary label value: {binary_label.item()}")
        print(f"  Binary label type: {type(binary_label)}")

# %%
def main():
    """Run all debug functions."""
    debug_raw_labels()
    debug_dataset_output()
    
    print("\n" + "=" * 60)
    print("DEBUG SUMMARY")
    print("=" * 60)
    print("This will help us understand:")
    print("1. What the raw labels actually contain")
    print("2. How our processing logic works")
    print("3. Why all labels might be 0.0")
    print("=" * 60)

# %%
if __name__ == "__main__":
    main() 