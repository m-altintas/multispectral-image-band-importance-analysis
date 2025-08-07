#!/usr/bin/env python3
"""
Debug script to examine OSCD data structure
"""

import numpy as np
import os
from pathlib import Path

def debug_oscd_data():
    """Debug the OSCD data structure."""
    data_dir = Path("./oscd_npz")
    
    if not data_dir.exists():
        print(f"Data directory {data_dir} does not exist!")
        return
    
    # List all .npz files
    npz_files = list(data_dir.glob("*.npz"))
    print(f"Found {len(npz_files)} .npz files")
    
    if not npz_files:
        print("No .npz files found!")
        return
    
    # Examine the first file
    first_file = npz_files[0]
    print(f"\nExamining file: {first_file.name}")
    
    data = np.load(first_file)
    print(f"Keys in file: {list(data.keys())}")
    
    # Examine X data
    if "X" in data:
        X = data["X"]
        print(f"X shape: {X.shape}")
        print(f"X dtype: {X.dtype}")
        print(f"X min: {X.min()}, max: {X.max()}")
        
        # Examine first sample
        if len(X) > 0:
            first_sample = X[0]
            print(f"First sample shape: {first_sample.shape}")
            print(f"First sample type: {type(first_sample)}")
            
            # Check if it's a pair or single image
            if first_sample.ndim == 4:  # (2, 13, H, W) - image pair
                print("This is an image pair!")
                before_img = first_sample[0]
                after_img = first_sample[1]
                print(f"Before image shape: {before_img.shape}")
                print(f"After image shape: {after_img.shape}")
                
                # Test transpose
                try:
                    before_transposed = np.transpose(before_img, (1, 2, 0))
                    print(f"Before transposed shape: {before_transposed.shape}")
                except ValueError as e:
                    print(f"Transpose error: {e}")
                    print(f"Before image dimensions: {before_img.ndim}")
                    print(f"Before image shape: {before_img.shape}")
                    
            elif first_sample.ndim == 3:  # (13, H, W) - single image
                print("This is a single image!")
                print(f"Single image shape: {first_sample.shape}")
                
                # Test transpose
                try:
                    transposed = np.transpose(first_sample, (1, 2, 0))
                    print(f"Transposed shape: {transposed.shape}")
                except ValueError as e:
                    print(f"Transpose error: {e}")
                    print(f"Image dimensions: {first_sample.ndim}")
                    print(f"Image shape: {first_sample.shape}")
            else:
                print(f"Unexpected dimensions: {first_sample.ndim}")
    
    # Examine y data
    if "y" in data:
        y = data["y"]
        print(f"y shape: {y.shape}")
        print(f"y dtype: {y.dtype}")
        
        if len(y) > 0:
            first_label = y[0]
            print(f"First label shape: {first_label.shape}")
            print(f"First label type: {type(first_label)}")
            if hasattr(first_label, 'ndim'):
                print(f"First label dimensions: {first_label.ndim}")
                
            # Check if y is a single mask or multiple masks
            if y.ndim == 2:  # (H, W) - single mask for the city
                print("y is a single 2D mask for the city")
            elif y.ndim == 3:  # (N, H, W) - multiple masks
                print("y contains multiple 2D masks")
                print(f"Number of masks: {y.shape[0]}")

if __name__ == "__main__":
    debug_oscd_data() 