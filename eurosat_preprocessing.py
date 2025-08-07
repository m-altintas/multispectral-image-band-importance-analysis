# %% [markdown]
# # EuroSAT Preprocessing
# 
# This notebook preprocesses the EuroSAT dataset (13-band Sentinel-2 satellite images) for land cover classification.
# 
# Steps:
# 1. Load and organize raw data
# 2. Compute global mean/std per band
# 3. Normalize images using global stats
# 4. Save processed data with metadata

# %% [markdown]
# ## Setup and Configuration

# %%
import os
import numpy as np
import rasterio
from tqdm.notebook import tqdm
from sklearn.preprocessing import LabelEncoder
import glob
import json
from pathlib import Path

# Configuration
class Config:
    # Paths (modify these as needed)
    DATA_DIR = "./eurosat/EuroSATallBands"  # Input path
    OUT_DIR = "./eurosat_npz"               # Output path
    
    # Band information
    BAND_NAMES = [
        'B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 
        'B08', 'B08A', 'B09', 'B10', 'B11', 'B12'
    ]
    
    # Constants
    IMG_SIZE = 64  # EuroSAT images are 64x64
    NUM_BANDS = 13
    
    def __init__(self):
        # Create output directory
        os.makedirs(self.OUT_DIR, exist_ok=True)
        
        # Convert paths to Path objects for OS-agnostic handling
        self.DATA_DIR = Path(self.DATA_DIR)
        self.OUT_DIR = Path(self.OUT_DIR)

config = Config()

# %% [markdown]
# ## Data Loading Functions

# %%
def get_class_names():
    """Get sorted list of class names from data directory."""
    return sorted([
        name for name in os.listdir(config.DATA_DIR)
        if os.path.isdir(config.DATA_DIR / name) and not name.startswith('.')
    ])

def load_image(tif_path):
    """Load a single TIF image and convert to float32."""
    with rasterio.open(tif_path) as src:
        return src.read().astype(np.float32)  # Shape: (13, 64, 64)

# %% [markdown]
# ## Computing Global Statistics

# %%
def compute_global_stats(class_names):
    """
    Compute global mean and std for each band across the entire dataset.
    Returns:
        means: Array of shape (13,) with mean per band
        stds: Array of shape (13,) with std per band
    """
    print("Computing global mean and std per band...")
    
    # First pass: compute mean
    band_sums = np.zeros(config.NUM_BANDS)
    total_pixels = 0
    
    for class_name in tqdm(class_names, desc="Computing means"):
        class_dir = config.DATA_DIR / class_name
        tif_files = glob.glob(str(class_dir / "*.tif"))
        
        for tif_path in tif_files:
            img = load_image(tif_path)
            band_sums += img.reshape(config.NUM_BANDS, -1).sum(axis=1)
            total_pixels += img.shape[1] * img.shape[2]
    
    means = band_sums / total_pixels
    
    # Second pass: compute std
    band_sq_diff_sums = np.zeros(config.NUM_BANDS)
    
    for class_name in tqdm(class_names, desc="Computing stds"):
        class_dir = config.DATA_DIR / class_name
        tif_files = glob.glob(str(class_dir / "*.tif"))
        
        for tif_path in tif_files:
            img = load_image(tif_path)
            band_sq_diff_sums += ((img - means[:, None, None])**2).reshape(config.NUM_BANDS, -1).sum(axis=1)
    
    stds = np.sqrt(band_sq_diff_sums / total_pixels)
    
    return means, stds

# %% [markdown]
# ## Processing and Saving Data

# %%
def normalize_image(img, means, stds):
    """Normalize image using global mean and std per band."""
    return (img - means[:, None, None]) / (stds[:, None, None] + 1e-6)

def process_and_save_data(class_names, means, stds):
    """Process all images and save with metadata."""
    
    # Prepare label encoder
    label_encoder = LabelEncoder()
    label_encoder.fit(class_names)
    
    # Save metadata
    metadata = {
        'class_names': class_names,
        'band_names': config.BAND_NAMES,
        'means': means.tolist(),
        'stds': stds.tolist(),
        'label_encoding': dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_).tolist())),
        'image_size': config.IMG_SIZE,
        'num_bands': config.NUM_BANDS
    }
    
    with open(config.OUT_DIR / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\nProcessing and saving data by class...")
    for class_name in tqdm(class_names):
        class_dir = config.DATA_DIR / class_name
        tif_files = glob.glob(str(class_dir / "*.tif"))
        
        class_X = []
        class_y = []
        
        for tif_path in tif_files:
            img = load_image(tif_path)
            img_normalized = normalize_image(img, means, stds)
            class_X.append(img_normalized)
            class_y.append(class_name)
        
        class_X = np.stack(class_X)
        class_y = label_encoder.transform(class_y)
        
        # Save as npz
        out_path = config.OUT_DIR / f"{class_name}.npz"
        np.savez_compressed(
            out_path,
            X=class_X,
            y=class_y,
        )
        print(f"[OK] Saved {class_X.shape[0]} samples to {out_path}")

# %% [markdown]
# ## Main Execution

# %%
def main():
    """Main execution function."""
    print("Starting EuroSAT preprocessing...")
    
    # Get class names
    class_names = get_class_names()
    print(f"Found {len(class_names)} classes: {', '.join(class_names)}")
    
    # Compute global statistics
    means, stds = compute_global_stats(class_names)
    
    # Process and save data
    process_and_save_data(class_names, means, stds)
    
    print("\nPreprocessing complete! Check the output directory for the processed files.")
    print(f"Metadata saved to: {config.OUT_DIR / 'metadata.json'}")

# %%
if __name__ == "__main__":
    main() 
# %%
