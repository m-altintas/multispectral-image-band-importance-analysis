# %% [markdown]
# # Test Label Fix
# 
# Quick test to verify the label processing fix.

# %%
import torch
import numpy as np
from pathlib import Path
import sys

# Add current directory to path for imports
sys.path.append('.')

from data_loader_oscd import OSCDDataset

# %%
def test_fixed_labels():
    """Test the fixed label processing."""
    print("=" * 60)
    print("TESTING FIXED LABEL PROCESSING")
    print("=" * 60)
    
    # Create dataset
    dataset = OSCDDataset(
        data_dir="./oscd_npz",
        max_samples_per_city=5
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Test label processing
    binary_labels = []
    
    for i in range(min(10, len(dataset))):
        image_pair, binary_label = dataset[i]
        # Handle the case where binary_label might be a tensor with multiple elements
        if binary_label.numel() > 1:
            binary_label = binary_label.mean()
        binary_labels.append(binary_label.item())
        print(f"Sample {i}: binary_label={binary_label.item()}")
    
    # Analyze distribution
    unique_labels = np.unique(binary_labels)
    label_counts = np.bincount([int(x) for x in binary_labels])
    
    print(f"\nBinary label distribution:")
    print(f"  Unique values: {unique_labels}")
    print(f"  Counts: {label_counts}")
    if len(label_counts) == 1:
        print(f"  All labels are: {label_counts[0]} (no diversity)")
    else:
        print(f"  Balance: {label_counts[0]} no-change, {label_counts[1]} change")
    
    if len(unique_labels) == 1:
        print("⚠️  WARNING: All labels are the same!")
    else:
        print("✅ Good: Labels have diversity!")
        print(f"✅ Found {label_counts[1]} change samples out of {len(binary_labels)} total")

# %%
if __name__ == "__main__":
    test_fixed_labels() 