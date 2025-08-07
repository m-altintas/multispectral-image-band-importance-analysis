# %% [markdown]
# # Diagnose Perfect Results
# 
# This script investigates why we're getting 100% accuracy on OSCD.

# %%
import torch
import numpy as np
import json
from pathlib import Path
import sys

# Add current directory to path for imports
sys.path.append('.')

from data_loader_oscd import OSCDDataset, create_oscd_dataloaders
from models.vision_transformer import create_oscd_model

# %%
def analyze_labels():
    """Analyze the label distribution and processing."""
    print("=" * 60)
    print("ANALYZING LABELS")
    print("=" * 60)
    
    # Create dataset
    dataset = OSCDDataset(
        data_dir="./oscd_npz",
        max_samples_per_city=10
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Analyze raw labels
    all_raw_labels = []
    all_binary_labels = []
    
    for i in range(min(20, len(dataset))):
        image_pair, label = dataset[i]
        
        # Raw label analysis
        if isinstance(label, torch.Tensor):
            raw_label = label.numpy()
        else:
            raw_label = label
            
        all_raw_labels.append(raw_label)
        
        # Binary label processing (same as in training)
        if raw_label.ndim == 2:  # 2D mask
            binary_label = (raw_label > 0).astype(float).mean()
            binary_label = 1.0 if binary_label > 0.5 else 0.0
        else:
            binary_label = 1.0 if raw_label > 0.5 else 0.0
            
        all_binary_labels.append(binary_label)
        
        print(f"Sample {i}: raw_shape={raw_label.shape}, binary={binary_label}")
    
    # Analyze distributions
    unique_raw = np.unique(np.concatenate([l.flatten() for l in all_raw_labels]))
    unique_binary = np.unique(all_binary_labels)
    
    print(f"\nRaw label unique values: {unique_raw}")
    print(f"Binary label unique values: {unique_binary}")
    print(f"Binary label distribution: {np.bincount([int(x) for x in all_binary_labels])}")

# %%
def analyze_data_splits():
    """Analyze if there's data leakage between splits."""
    print("\n" + "=" * 60)
    print("ANALYZING DATA SPLITS")
    print("=" * 60)
    
    # Create dataloaders
    train_loader, val_loader, test_loader, info = create_oscd_dataloaders(
        batch_size=1,
        max_samples_per_city=10,
        use_augmentation=False  # No transforms for analysis
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Check for overlap in image pairs
    train_samples = []
    val_samples = []
    test_samples = []
    
    # Collect train samples
    for i, (image_pairs, labels) in enumerate(train_loader):
        if i < 5:  # Check first 5
            train_samples.append(image_pairs[0].numpy())
    
    # Collect val samples
    for i, (image_pairs, labels) in enumerate(val_loader):
        if i < 5:  # Check first 5
            val_samples.append(image_pairs[0].numpy())
    
    # Collect test samples
    for i, (image_pairs, labels) in enumerate(test_loader):
        if i < 5:  # Check first 5
            test_samples.append(image_pairs[0].numpy())
    
    print(f"\nCollected {len(train_samples)} train, {len(val_samples)} val, {len(test_samples)} test samples")
    
    # Check for exact matches (data leakage)
    train_hashes = [hash(str(sample.flatten()[:100])) for sample in train_samples]
    val_hashes = [hash(str(sample.flatten()[:100])) for sample in val_samples]
    test_hashes = [hash(str(sample.flatten()[:100])) for sample in test_samples]
    
    train_val_overlap = set(train_hashes) & set(val_hashes)
    train_test_overlap = set(train_hashes) & set(test_hashes)
    val_test_overlap = set(val_hashes) & set(test_hashes)
    
    print(f"Train-Val overlap: {len(train_val_overlap)}")
    print(f"Train-Test overlap: {len(train_test_overlap)}")
    print(f"Val-Test overlap: {len(val_test_overlap)}")

# %%
def test_model_predictions():
    """Test if the model is actually learning or just predicting the same thing."""
    print("\n" + "=" * 60)
    print("TESTING MODEL PREDICTIONS")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = create_oscd_model(model_size="tiny").to(device)
    
    # Create dataloaders
    train_loader, val_loader, test_loader, info = create_oscd_dataloaders(
        batch_size=1,
        max_samples_per_city=5,
        use_augmentation=True
    )
    
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for i, (image_pairs, labels) in enumerate(test_loader):
            if i >= 10:  # Test first 10 samples
                break
                
            image_pair = image_pairs[0].to(device)
            image_pair = image_pair.unsqueeze(0)
            
            output = model(image_pair)
            prediction = torch.sigmoid(output.squeeze()).item()
            predictions.append(prediction)
            
            print(f"Sample {i}: prediction={prediction:.4f}")
    
    print(f"\nPrediction statistics:")
    print(f"  Mean: {np.mean(predictions):.4f}")
    print(f"  Std: {np.std(predictions):.4f}")
    print(f"  Min: {np.min(predictions):.4f}")
    print(f"  Max: {np.max(predictions):.4f}")
    
    # Check if all predictions are the same
    if np.std(predictions) < 1e-6:
        print("⚠️  WARNING: All predictions are essentially the same!")
        print("   This suggests the model is not learning properly.")

# %%
def main():
    """Run all diagnostics."""
    analyze_labels()
    analyze_data_splits()
    test_model_predictions()
    
    print("\n" + "=" * 60)
    print("DIAGNOSIS SUMMARY")
    print("=" * 60)
    print("The perfect results are likely due to:")
    print("1. Small dataset size (28 total samples)")
    print("2. Possible data leakage between splits")
    print("3. Overly simplistic label processing")
    print("4. Model not actually learning (predicting same value)")
    print("5. Image pairs being too similar (consecutive samples)")
    print("=" * 60)

# %%
if __name__ == "__main__":
    main() 