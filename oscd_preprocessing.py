# %% [markdown]
# # OSCD Preprocessing
# 
# This notebook preprocesses the Onera Satellite Change Detection (OSCD) dataset 
# for urban change detection using pairs of 13-band Sentinel-2 satellite images.
# 
# Steps:
# 1. Load and organize raw data (image pairs and change labels)
# 2. Compute global mean/std per band across all cities and timepoints
# 3. Normalize images using global stats
# 4. Save processed data with metadata

# %% [markdown]
# ## Setup and Configuration

# %%
import os
import numpy as np
import rasterio
from tqdm.notebook import tqdm
import glob
import json
from pathlib import Path

# Configuration
class Config:
    # Paths (modify these as needed)
    IMG_DIR = "./oscd/images/Onera Satellite Change Detection dataset - Images"
    LABEL_DIR = "./oscd/train_labels/Onera Satellite Change Detection dataset - Train Labels"
    OUT_DIR = "./oscd_cities"
    
    # Band information
    BAND_NAMES = [
        'B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 
        'B08', 'B08A', 'B09', 'B10', 'B11', 'B12'
    ]
    
    # Constants
    NUM_BANDS = 13
    NUM_TIMEPOINTS = 2  # Before and after images
    
    def __init__(self):
        # Create output directory
        os.makedirs(self.OUT_DIR, exist_ok=True)
        
        # Convert paths to Path objects for OS-agnostic handling
        self.IMG_DIR = Path(self.IMG_DIR)
        self.LABEL_DIR = Path(self.LABEL_DIR)
        self.OUT_DIR = Path(self.OUT_DIR)

config = Config()

# %% [markdown]
# ## Data Loading Functions

# %%
def get_city_names():
    """Get sorted list of city names from label directory."""
    return sorted([
        name for name in os.listdir(config.LABEL_DIR)
        if os.path.isdir(config.LABEL_DIR / name) and not name.startswith('.')
    ])

def load_image(tif_path):
    """Load a single TIF image and convert to float32."""
    with rasterio.open(tif_path) as src:
        return src.read(1).astype(np.float32)  # Shape: (H, W)

def load_all_bands(img_dir):
    """Load all 13 bands from a directory and stack them."""
    tif_files = sorted(glob.glob(str(img_dir / "*.tif")))
    bands = []
    
    for tif_file in tif_files:
        band = load_image(tif_file)
        bands.append(band)
    
    return np.stack(bands)  # Shape: (13, H, W)

# %% [markdown]
# ## Computing Global Statistics

# %%
def compute_global_stats(city_names):
    """
    Compute global mean and std for each band across all cities and timepoints.
    Returns:
        means: Array of shape (13,) with mean per band
        stds: Array of shape (13,) with std per band
    """
    print("Computing global mean and std per band...")
    
    # First pass: compute mean
    band_sums = np.zeros(config.NUM_BANDS)
    total_pixels = 0
    
    for city in tqdm(city_names, desc="Computing means"):
        try:
            # Load both timepoints
            path_1 = config.IMG_DIR / city / "imgs_1_rect"
            path_2 = config.IMG_DIR / city / "imgs_2_rect"
            
            if not path_1.exists() or not path_2.exists():
                continue
                
            # Load all bands for both timepoints
            bands_1 = load_all_bands(path_1)
            bands_2 = load_all_bands(path_2)
            
            # Add to sums
            band_sums += bands_1.reshape(config.NUM_BANDS, -1).sum(axis=1)
            band_sums += bands_2.reshape(config.NUM_BANDS, -1).sum(axis=1)
            total_pixels += bands_1.shape[1] * bands_1.shape[2] * 2  # Both timepoints
            
        except Exception as e:
            print(f"⚠️ Skipping {city} during mean computation: {e}")
            continue
    
    means = band_sums / total_pixels
    
    # Second pass: compute std
    band_sq_diff_sums = np.zeros(config.NUM_BANDS)
    
    for city in tqdm(city_names, desc="Computing stds"):
        try:
            # Load both timepoints
            path_1 = config.IMG_DIR / city / "imgs_1_rect"
            path_2 = config.IMG_DIR / city / "imgs_2_rect"
            
            if not path_1.exists() or not path_2.exists():
                continue
                
            # Load all bands for both timepoints
            bands_1 = load_all_bands(path_1)
            bands_2 = load_all_bands(path_2)
            
            # Add squared differences
            band_sq_diff_sums += ((bands_1 - means[:, None, None])**2).reshape(config.NUM_BANDS, -1).sum(axis=1)
            band_sq_diff_sums += ((bands_2 - means[:, None, None])**2).reshape(config.NUM_BANDS, -1).sum(axis=1)
            
        except Exception as e:
            print(f"⚠️ Skipping {city} during std computation: {e}")
            continue
    
    stds = np.sqrt(band_sq_diff_sums / total_pixels)
    
    return means, stds

# %% [markdown]
# ## Processing and Saving Data

# %%
def normalize_image(img, means, stds):
    """Normalize image using global mean and std per band."""
    return (img - means[:, None, None]) / (stds[:, None, None] + 1e-6)

def process_and_save_data(city_names, means, stds):
    """Process all cities and save with metadata."""
    
    # Save metadata
    metadata = {
        'city_names': city_names,
        'band_names': config.BAND_NAMES,
        'means': means.tolist(),
        'stds': stds.tolist(),
        'num_bands': config.NUM_BANDS,
        'num_timepoints': config.NUM_TIMEPOINTS,
        'label_info': {
            '0': 'no_change',
            '1': 'change'
        }
    }
    
    with open(config.OUT_DIR / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\nProcessing and saving data by city...")
    successful_cities = []
    
    for city in tqdm(city_names):
        try:
            # File paths
            path_1 = config.IMG_DIR / city / "imgs_1_rect"
            path_2 = config.IMG_DIR / city / "imgs_2_rect"
            label_path = config.LABEL_DIR / city / "cm" / f"{city}-cm.tif"
            
            if not path_1.exists() or not path_2.exists() or not label_path.exists():
                print(f"⚠️ Skipping {city}: missing files")
                continue
            
            # Load and normalize image pairs
            bands_1 = load_all_bands(path_1)
            bands_2 = load_all_bands(path_2)
            
            bands_1_normalized = normalize_image(bands_1, means, stds)
            bands_2_normalized = normalize_image(bands_2, means, stds)
            
            # Stack as image pair: (2, 13, H, W)
            img_pair = np.stack([bands_1_normalized, bands_2_normalized])
            
            # Load label (0 = no change, 1 = change)
            with rasterio.open(label_path) as src:
                label_mask = src.read(1).astype(np.uint8)
            
            # Save as npz
            out_path = config.OUT_DIR / f"{city}.npz"
            np.savez_compressed(
                out_path,
                X=img_pair,
                y=label_mask,
            )
            print(f"[OK] Saved {city} — shape {img_pair.shape}")
            successful_cities.append(city)
            
        except Exception as e:
            print(f"⚠️ Failed to process {city}: {e}")
    
    print(f"\nSuccessfully processed {len(successful_cities)} out of {len(city_names)} cities")
    return successful_cities

# %% [markdown]
# ## Main Execution

# %%
def main():
    """Main execution function."""
    print("Starting OSCD preprocessing...")
    
    # Get city names
    city_names = get_city_names()
    print(f"Found {len(city_names)} cities: {', '.join(city_names)}")
    
    # Compute global statistics
    means, stds = compute_global_stats(city_names)
    
    # Process and save data
    successful_cities = process_and_save_data(city_names, means, stds)
    
    print("\nPreprocessing complete! Check the output directory for the processed files.")
    print(f"Metadata saved to: {config.OUT_DIR / 'metadata.json'}")
    print(f"Successfully processed cities: {', '.join(successful_cities)}")

# %%
if __name__ == "__main__":
    main() 