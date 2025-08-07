# %% [markdown]
# # Quick Test - Verify Label Fix
# 
# Simple test to verify the label processing fix is working.

# %%
import torch
import numpy as np
import sys
sys.path.append('.')

from data_loader_oscd import OSCDDataset

# %%
# Create dataset
dataset = OSCDDataset(data_dir="./oscd_npz", max_samples_per_city=5)

print("Testing first 5 samples:")
for i in range(5):
    image_pair, binary_label = dataset[i]
    print(f"Sample {i}: binary_label={binary_label.item()}")

print("\nTesting with different threshold...")

# Test with even lower threshold
def test_lower_threshold():
    """Test with a very low threshold to see if we can get any changes."""
    # Create a simple test with the raw data
    raw_label = dataset.y[0]  # Get first city's label
    print(f"Raw label shape: {raw_label.shape}")
    print(f"Raw label unique values: {np.unique(raw_label)}")
    
    # Test different thresholds
    thresholds = [0.001, 0.0001, 0.00001, 0.000001]
    
    for threshold in thresholds:
        change_pixels = (raw_label == 2).sum()
        total_pixels = raw_label.size
        change_ratio = change_pixels / total_pixels
        binary_label = 1.0 if change_ratio > threshold else 0.0
        print(f"Threshold {threshold}: change_ratio={change_ratio:.6f}, binary={binary_label}")

test_lower_threshold() 