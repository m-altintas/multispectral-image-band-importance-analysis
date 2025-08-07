# %% [markdown]
# # Final Solution Test
# 
# This script tests the complete solution end-to-end.

# %%
import torch
import numpy as np
from data_loader_eurosat import create_eurosat_dataloaders

def test_final_solution():
    """Test the complete solution end-to-end."""
    print("[START] Final Solution Test")
    print("=" * 50)
    
    try:
        # Test 1: Create data loaders
        print("[DEBUG] Test 1: Creating data loaders...")
        train_loader, val_loader, test_loader, metadata = create_eurosat_dataloaders(
            data_dir='./eurosat_npz',
            batch_size=4,
            use_augmentation=True,
            num_workers=0
        )
        
        print(f"[OK] Data loaders created successfully")
        print(f"  Classes: {metadata['class_names']}")
        print(f"  Bands: {metadata['band_names']}")
        print(f"  Train: {metadata['train_size']} samples")
        print(f"  Val: {metadata['val_size']} samples")
        print(f"  Test: {metadata['test_size']} samples")
        
        # Test 2: Check training data format
        print(f"\n[DEBUG] Test 2: Checking training data format...")
        for batch_idx, (images, labels) in enumerate(train_loader):
            print(f"  Training batch {batch_idx}:")
            print(f"    Images shape: {images.shape}")
            print(f"    Labels shape: {labels.shape}")
            print(f"    Images range: [{images.min():.3f}, {images.max():.3f}]")
            
            if images.shape[1] == 13 and images.shape[2] == 64 and images.shape[3] == 64:
                print(f"    [OK] Training data format correct")
            else:
                print(f"    [ERROR] Training data format incorrect")
                print(f"    [DEBUG] Expected (batch, 13, 64, 64), got {images.shape}")
                return False
            break
        
        # Test 3: Check validation data format
        print(f"\n[DEBUG] Test 3: Checking validation data format...")
        for batch_idx, (images, labels) in enumerate(val_loader):
            print(f"  Validation batch {batch_idx}:")
            print(f"    Images shape: {images.shape}")
            print(f"    Labels shape: {labels.shape}")
            print(f"    Images range: [{images.min():.3f}, {images.max():.3f}]")
            
            if images.shape[1] == 13 and images.shape[2] == 64 and images.shape[3] == 64:
                print(f"    [OK] Validation data format correct")
            else:
                print(f"    [ERROR] Validation data format incorrect")
                print(f"    [DEBUG] Expected (batch, 13, 64, 64), got {images.shape}")
                return False
            break
        
        # Test 4: Test model forward pass
        print(f"\n[DEBUG] Test 4: Testing model forward pass...")
        try:
            from models.vision_transformer import create_eurosat_model
            
            model = create_eurosat_model(
                num_classes=len(metadata['class_names']),
                model_size='tiny',
                use_pretrained=False
            )
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            
            with torch.no_grad():
                outputs = model(images.to(device))
                print(f"    [OK] Model forward pass successful")
                print(f"    Input shape: {images.shape}")
                print(f"    Output shape: {outputs.shape}")
        except Exception as e:
            print(f"    [ERROR] Model forward pass failed: {e}")
            return False
        
        # Test 5: Test without augmentation
        print(f"\n[DEBUG] Test 5: Testing without augmentation...")
        train_loader_no_aug, _, _, _ = create_eurosat_dataloaders(
            data_dir='./eurosat_npz',
            batch_size=4,
            use_augmentation=False,
            num_workers=0
        )
        
        for batch_idx, (images, labels) in enumerate(train_loader_no_aug):
            print(f"  No-aug batch {batch_idx}:")
            print(f"    Images shape: {images.shape}")
            print(f"    Images range: [{images.min():.3f}, {images.max():.3f}]")
            
            if images.shape[1] == 13 and images.shape[2] == 64 and images.shape[3] == 64:
                print(f"    [OK] No-aug data format correct")
            else:
                print(f"    [ERROR] No-aug data format incorrect")
                print(f"    [DEBUG] Expected (batch, 13, 64, 64), got {images.shape}")
                return False
            break
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Final solution test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_final_solution()
    
    print("\n" + "=" * 50)
    if success:
        print("[OK] Final solution test passed!")
        print("[OK] The complete solution is working correctly.")
        print("[OK] You can now run the full training pipeline with confidence.")
        print("[OK] Run: python train_eurosat.py")
    else:
        print("[ERROR] Final solution test failed!")
        print("[ERROR] Please check the implementation.") 