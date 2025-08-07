# %% [markdown]
# # Simple Data Loading Test
# 
# This script tests the basic data loading functionality.

# %%
import torch
import numpy as np
from data_loader_eurosat import EuroSATDataset, EuroSATTransforms

def test_simple_data_loading():
    """Test simple data loading without complex transforms."""
    print("[START] Simple Data Loading Test")
    print("=" * 50)
    
    try:
        # Test 1: Load dataset without transforms
        print("[DEBUG] Test 1: Loading dataset without transforms...")
        dataset = EuroSATDataset(
            data_dir='./eurosat_npz',
            transform=None
        )
        
        print(f"[OK] Dataset loaded successfully")
        print(f"  Dataset size: {len(dataset)}")
        
        # Test 2: Get a single sample
        print(f"\n[DEBUG] Test 2: Getting a single sample...")
        image, label = dataset[0]
        
        print(f"  Image shape: {image.shape}")
        print(f"  Label: {label}")
        print(f"  Image type: {type(image)}")
        print(f"  Image range: [{image.min():.3f}, {image.max():.3f}]")
        
        if image.shape == (13, 64, 64) and isinstance(image, torch.Tensor):
            print(f"  [OK] Single sample format correct")
        else:
            print(f"  [ERROR] Single sample format incorrect")
            return False
        
        # Test 3: Test with simple augmentation
        print(f"\n[DEBUG] Test 3: Testing with simple augmentation...")
        transforms = EuroSATTransforms.get_train_transforms(
            p_flip=1.0,  # Always flip for testing
            p_rotate=0.0,  # No rotation
            p_color_jitter=0.0,  # No color jitter
            p_noise=0.0  # No noise
        )
        
        dataset_with_transforms = EuroSATDataset(
            data_dir='./eurosat_npz',
            transform=transforms
        )
        
        image_aug, label_aug = dataset_with_transforms[0]
        
        print(f"  Augmented image shape: {image_aug.shape}")
        print(f"  Augmented image type: {type(image_aug)}")
        print(f"  Augmented image range: [{image_aug.min():.3f}, {image_aug.max():.3f}]")
        
        if image_aug.shape == (13, 64, 64) and isinstance(image_aug, torch.Tensor):
            print(f"  [OK] Augmented sample format correct")
        else:
            print(f"  [ERROR] Augmented sample format incorrect")
            return False
        
        # Test 4: Test DataLoader
        print(f"\n[DEBUG] Test 4: Testing DataLoader...")
        from torch.utils.data import DataLoader
        
        dataloader = DataLoader(
            dataset_with_transforms,
            batch_size=4,
            shuffle=False,
            num_workers=0
        )
        
        for batch_idx, (images, labels) in enumerate(dataloader):
            print(f"  Batch {batch_idx}:")
            print(f"    Images shape: {images.shape}")
            print(f"    Labels shape: {labels.shape}")
            print(f"    Images range: [{images.min():.3f}, {images.max():.3f}]")
            
            if images.shape[1] == 13 and images.shape[2] == 64 and images.shape[3] == 64:
                print(f"    [OK] Batch format correct")
            else:
                print(f"    [ERROR] Batch format incorrect")
                return False
            break
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Data loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_simple_data_loading()
    
    print("\n" + "=" * 50)
    if success:
        print("[OK] Simple data loading test passed!")
        print("[OK] The basic data loading is working correctly.")
        print("[OK] You can now test the full pipeline.")
    else:
        print("[ERROR] Simple data loading test failed!")
        print("[ERROR] Please check the implementation.") 