# %% [markdown]
# # Debug OSCD Shapes
# 
# This script debugs the exact shapes at each step to identify the issue.

# %%
import torch
import numpy as np
from pathlib import Path
import sys

# Add current directory to path for imports
sys.path.append('.')

from data_loader_oscd import OSCDDataset
from models.vision_transformer import create_oscd_model

# %%
def debug_shapes():
    """Debug the exact shapes at each step."""
    print("=" * 60)
    print("DEBUGGING OSCD SHAPES")
    print("=" * 60)
    
    # Create dataset
    dataset = OSCDDataset(
        data_dir="./oscd_npz",
        max_samples_per_city=2
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Get first sample
    image_pair, label = dataset[0]
    print(f"\nRaw data shapes:")
    print(f"  image_pair: {image_pair.shape}")
    print(f"  label: {label.shape}")
    print(f"  label type: {type(label)}")
    
    # Check if transforms are applied
    print(f"\nTransforms applied: {dataset.transform is not None}")
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_oscd_model(model_size="tiny").to(device)
    
    # Move data to device
    image_pair = image_pair.to(device)
    label = label.to(device)
    
    print(f"\nAfter moving to device:")
    print(f"  image_pair: {image_pair.shape}")
    print(f"  label: {label.shape}")
    
    # Add batch dimension
    image_pair_batch = image_pair.unsqueeze(0)
    print(f"\nAfter adding batch dimension:")
    print(f"  image_pair_batch: {image_pair_batch.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = model(image_pair_batch)
        print(f"\nModel output:")
        print(f"  output: {output.shape}")
        print(f"  output.squeeze(): {output.squeeze().shape}")
        print(f"  output.squeeze().ndim: {output.squeeze().ndim}")
    
    # Process label
    binary_label = (label > 0).float().mean()
    binary_label = (binary_label > 0.5).float()
    binary_label = binary_label.view(1)
    
    print(f"\nLabel processing:")
    print(f"  original label: {label.shape}")
    print(f"  binary_label: {binary_label.shape}")
    print(f"  binary_label value: {binary_label.item()}")
    
    # Test loss calculation
    output_squeezed = output.squeeze()
    if output_squeezed.ndim == 0:
        output_squeezed = output_squeezed.unsqueeze(0)
    
    print(f"\nLoss calculation:")
    print(f"  output_squeezed: {output_squeezed.shape}")
    print(f"  binary_label: {binary_label.shape}")
    print(f"  Shapes match: {output_squeezed.shape == binary_label.shape}")
    
    # Test criterion
    criterion = torch.nn.BCEWithLogitsLoss()
    try:
        loss = criterion(output_squeezed, binary_label)
        print(f"  Loss calculation successful: {loss.item():.4f}")
    except Exception as e:
        print(f"  Loss calculation failed: {e}")

# %%
if __name__ == "__main__":
    debug_shapes() 