# %% [markdown]
# # Setup and Testing Script
# 
# This script tests the environment setup and data loaders for the multispectral band mining project.
# 
# ## What this script does:
# 1. Check environment and dependencies
# 2. Test EuroSAT data loading
# 3. Test OSCD data loading
# 4. Verify data shapes and formats
# 5. Test data augmentation
# 6. Generate sample visualizations

# %%
import sys
import os
import platform
import subprocess
from pathlib import Path

# %%
def check_environment():
    """Check the environment and installed packages."""
    print("=== Environment Check ===")
    
    # Python version
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    
    # Check key packages
    required_packages = [
        'torch', 'torchvision', 'numpy', 'pandas', 'matplotlib',
        'albumentations', 'rasterio', 'sklearn'
    ]
    
    print("\nChecking required packages:")
    missing_packages = []
    for package in required_packages:
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'unknown')
            print(f"  ✓ {package}: {version}")
        except ImportError:
            print(f"  ✗ {package}: NOT INSTALLED")
            missing_packages.append(package)
    
    # Check CUDA availability
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"  ✓ CUDA version: {torch.version.cuda}")
        else:
            print("  ⚠ CUDA not available - will use CPU")
    except ImportError:
        print("  ✗ PyTorch not installed")
        missing_packages.append('torch')
    
    return len(missing_packages) == 0

# %%
def check_data_directories():
    """Check if data directories exist and contain expected files."""
    print("\n=== Data Directory Check ===")
    
    all_good = True
    
    # Check EuroSAT
    eurosat_dir = Path("./eurosat_npz")
    if eurosat_dir.exists():
        npz_files = list(eurosat_dir.glob("*.npz"))
        metadata_file = eurosat_dir / "metadata.json"
        
        print(f"✓ EuroSAT directory found: {eurosat_dir}")
        print(f"  - NPZ files: {len(npz_files)}")
        print(f"  - Metadata: {'✓' if metadata_file.exists() else '✗'}")
        
        if metadata_file.exists():
            import json
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            print(f"  - Classes: {len(metadata.get('class_names', []))}")
            print(f"  - Bands: {len(metadata.get('band_names', []))}")
    else:
        print(f"✗ EuroSAT directory not found: {eurosat_dir}")
        all_good = False
    
    # Check OSCD
    oscd_dir = Path("./oscd_npz")
    if oscd_dir.exists():
        npz_files = list(oscd_dir.glob("*.npz"))
        metadata_file = oscd_dir / "metadata.json"
        
        print(f"✓ OSCD directory found: {oscd_dir}")
        print(f"  - NPZ files: {len(npz_files)}")
        print(f"  - Metadata: {'✓' if metadata_file.exists() else '✗'}")
        
        if metadata_file.exists():
            import json
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            print(f"  - Cities: {len(metadata.get('city_names', []))}")
            print(f"  - Bands: {len(metadata.get('band_names', []))}")
    else:
        print(f"✗ OSCD directory not found: {oscd_dir}")
        all_good = False
    
    return all_good

# %%
def test_eurosat_loader():
    """Test the EuroSAT data loader."""
    print("\n=== Testing EuroSAT DataLoader ===")
    
    try:
        from data_loader_eurosat import EuroSATDataset, create_eurosat_dataloaders, visualize_eurosat_sample
        
        # Test basic dataset loading
        print("Testing basic dataset loading...")
        dataset = EuroSATDataset()
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        print(f"✓ Classes: {dataset.get_class_names()}")
        print(f"✓ Bands: {dataset.get_band_names()}")
        
        # Test a single sample
        print("\nTesting single sample...")
        image, label = dataset[0]
        print(f"✓ Sample shape: {image.shape}")
        print(f"✓ Label: {label.item()} ({dataset.id_to_class[label.item()]})")
        
        # Test dataloader creation
        print("\nTesting dataloader creation...")
        train_loader, val_loader, test_loader, info = create_eurosat_dataloaders(
            batch_size=8,
            use_augmentation=False  # Disable for testing
        )
        print(f"✓ Dataloaders created successfully")
        print(f"✓ Train batches: {len(train_loader)}")
        print(f"✓ Val batches: {len(val_loader)}")
        print(f"✓ Test batches: {len(test_loader)}")
        
        # Test a batch
        for batch_idx, (images, labels) in enumerate(train_loader):
            print(f"✓ Batch {batch_idx}: {images.shape}, {labels.shape}")
            break
        
        # Test visualization
        print("\nTesting visualization...")
        visualize_eurosat_sample(dataset, idx=0, show_bands=False)
        print("✓ Visualization completed")
        
        return True
        
    except Exception as e:
        print(f"✗ EuroSAT test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# %%
def test_oscd_loader():
    """Test the OSCD data loader."""
    print("\n=== Testing OSCD DataLoader ===")
    
    try:
        from data_loader_oscd import OSCDDataset, create_oscd_dataloaders, visualize_oscd_sample, analyze_oscd_dataset
        
        # Test basic dataset loading
        print("Testing basic dataset loading...")
        dataset = OSCDDataset(max_samples_per_city=50)  # Limit for testing
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        print(f"✓ Cities: {dataset.get_city_names()}")
        print(f"✓ Bands: {dataset.get_band_names()}")
        
        # Test a single sample
        print("\nTesting single sample...")
        image_pair, label = dataset[0]
        print(f"✓ Image pair shape: {image_pair.shape}")
        print(f"✓ Label shape: {label.shape}")
        
        # Test dataloader creation
        print("\nTesting dataloader creation...")
        train_loader, val_loader, test_loader, info = create_oscd_dataloaders(
            batch_size=4,
            use_augmentation=False,  # Disable for testing
            max_samples_per_city=50
        )
        print(f"✓ Dataloaders created successfully")
        print(f"✓ Train batches: {len(train_loader)}")
        print(f"✓ Val batches: {len(val_loader)}")
        print(f"✓ Test batches: {len(test_loader)}")
        
        # Test a batch
        for batch_idx, (image_pairs, labels) in enumerate(train_loader):
            print(f"✓ Batch {batch_idx}: {len(image_pairs)} image pairs, {len(labels)} labels")
            print(f"  First image pair shape: {image_pairs[0].shape}")
            print(f"  First label shape: {labels[0].shape}")
            break
        
        # Test dataset analysis
        print("\nTesting dataset analysis...")
        analyze_oscd_dataset(dataset)
        print("✓ Analysis completed")
        
        # Test visualization
        print("\nTesting visualization...")
        visualize_oscd_sample(dataset, idx=0, show_bands=False)
        print("✓ Visualization completed")
        
        return True
        
    except Exception as e:
        print(f"✗ OSCD test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# %%
def test_data_augmentation():
    """Test data augmentation functionality."""
    print("\n=== Testing Data Augmentation ===")
    
    try:
        from data_loader_eurosat import EuroSATTransforms
        from data_loader_oscd import OSCDTransforms
        
        # Test EuroSAT transforms
        print("Testing EuroSAT transforms...")
        train_transforms = EuroSATTransforms.get_train_transforms()
        val_transforms = EuroSATTransforms.get_val_transforms()
        print("✓ EuroSAT transforms created")
        
        # Test OSCD transforms
        print("Testing OSCD transforms...")
        train_transforms = OSCDTransforms.get_train_transforms()
        val_transforms = OSCDTransforms.get_val_transforms()
        print("✓ OSCD transforms created")
        
        return True
        
    except Exception as e:
        print(f"✗ Data augmentation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# %%
def generate_sample_report():
    """Generate a sample report with dataset statistics."""
    print("\n=== Generating Sample Report ===")
    
    try:
        from data_loader_eurosat import EuroSATDataset
        from data_loader_oscd import OSCDDataset, analyze_oscd_dataset
        
        # EuroSAT report
        print("\n--- EuroSAT Dataset Report ---")
        eurosat_dataset = EuroSATDataset()
        
        print(f"Total samples: {len(eurosat_dataset)}")
        print(f"Classes: {eurosat_dataset.get_class_names()}")
        print(f"Bands: {eurosat_dataset.get_band_names()}")
        
        # Class distribution
        class_counts = {}
        for i in range(len(eurosat_dataset)):
            _, label = eurosat_dataset[i]
            class_name = eurosat_dataset.id_to_class[label.item()]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            if i >= 1000:  # Sample first 1000 for speed
                break
        
        print("\nClass distribution (sample):")
        for class_name, count in sorted(class_counts.items()):
            print(f"  {class_name}: {count}")
        
        # OSCD report
        print("\n--- OSCD Dataset Report ---")
        oscd_dataset = OSCDDataset(max_samples_per_city=100)
        analyze_oscd_dataset(oscd_dataset)
        
        print("\n✓ Sample report generated")
        return True
        
    except Exception as e:
        print(f"✗ Report generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

# %%
def main():
    """Run all tests."""
    print("Starting Setup and Testing for Multispectral Band Mining Project")
    print("=" * 70)
    
    # Run all tests
    tests = [
        ("Environment Check", check_environment),
        ("Data Directory Check", check_data_directories),
        ("EuroSAT DataLoader Test", test_eurosat_loader),
        ("OSCD DataLoader Test", test_oscd_loader),
        ("Data Augmentation Test", test_data_augmentation),
        ("Sample Report Generation", generate_sample_report)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print(f"{'='*50}")
        
        try:
            success = test_func()
            results[test_name] = success if success is not None else False
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results[test_name] = False
    
    # Summary
    print(f"\n{'='*70}")
    print("📊 TEST SUMMARY")
    print(f"{'='*70}")
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, success in results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Environment is ready for development.")
    else:
        print("⚠ Some tests failed. Please check the errors above.")
    
    return passed == total

# %%
if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 