# %% [markdown]
# # Inspect OSCD Data Structure
# 
# This script inspects the actual structure of the OSCD data to understand the format.

# %%
import numpy as np
from pathlib import Path
import json

# %%
def inspect_oscd_data():
    """Inspect the OSCD data structure."""
    data_dir = Path("./oscd_npz")
    
    if not data_dir.exists():
        print("Data directory not found!")
        return
    
    # Load metadata
    metadata_path = data_dir / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print("Metadata:")
        print(f"  Cities: {metadata['city_names']}")
        print(f"  Bands: {metadata['band_names']}")
        print(f"  Num bands: {metadata['num_bands']}")
        print(f"  Num timepoints: {metadata['num_timepoints']}")
        print(f"  Label info: {metadata['label_info']}")
        print()
    
    # Inspect first city data
    city_files = sorted(list(data_dir.glob("*.npz")))
    if not city_files:
        print("No .npz files found!")
        return
    
    first_city = city_files[0]
    print(f"Inspecting: {first_city.name}")
    
    data = np.load(first_city)
    print(f"Available keys: {list(data.keys())}")
    
    for key in data.keys():
        arr = data[key]
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
        
        if key == "X":
            print(f"    Sample 0 shape: {arr[0].shape}")
            print(f"    Sample 1 shape: {arr[1].shape}")
            
            # Check if it's already in image pair format
            if arr[0].ndim == 4:  # (2, 13, H, W)
                print(f"    ✓ Already in image pair format")
                print(f"    Timepoint 0 shape: {arr[0][0].shape}")
                print(f"    Timepoint 1 shape: {arr[0][1].shape}")
            elif arr[0].ndim == 3:  # (13, H, W)
                print(f"    ⚠ Single image format, need to check if there are 2 samples per pair")
        
        elif key == "y":
            print(f"    Label 0 shape: {arr[0].shape}")
            print(f"    Label 1 shape: {arr[1].shape}")
            print(f"    Unique values: {np.unique(arr)}")

# %%
if __name__ == "__main__":
    inspect_oscd_data() 