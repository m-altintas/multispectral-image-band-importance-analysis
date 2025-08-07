# %% [markdown]
# # A100 Configuration Test Script
# 
# This script tests the A100-optimized configuration to ensure:
# - GPU memory usage is appropriate
# - Batch sizes fit in memory
# - Data loading is optimized
# - Mixed precision is working correctly

# %%
import torch
import torch.nn as nn
import time
import psutil
import os
from pathlib import Path
from typing import Dict, Any

# Local imports
from config_a100 import (
    create_a100_training_config, 
    create_a100_max_performance_config,
    create_a100_conservative_config
)
from data_loader_eurosat import create_eurosat_dataloaders
from models.vision_transformer import create_eurosat_model


def get_gpu_info():
    """Get detailed GPU information."""
    if not torch.cuda.is_available():
        print("CUDA not available!")
        return None
    
    gpu_info = {
        'name': torch.cuda.get_device_name(0),
        'memory_total': torch.cuda.get_device_properties(0).total_memory / 1024**3,  # GB
        'memory_allocated': torch.cuda.memory_allocated(0) / 1024**3,  # GB
        'memory_reserved': torch.cuda.memory_reserved(0) / 1024**3,  # GB
        'compute_capability': torch.cuda.get_device_capability(0),
        'multi_processor_count': torch.cuda.get_device_properties(0).multi_processor_count
    }
    
    return gpu_info


def test_memory_usage(model: nn.Module, batch_size: int, num_bands: int = 13, image_size: int = 64):
    """Test memory usage with different batch sizes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    print(f"\n=== Memory Usage Test ===")
    print(f"Device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test different batch sizes
    batch_sizes = [32, 64, 128, 192, 256, 320, 384]
    
    for bs in batch_sizes:
        try:
            # Clear cache
            torch.cuda.empty_cache()
            
            # Create dummy batch
            dummy_input = torch.randn(bs, num_bands, image_size, image_size).to(device)
            
            # Measure memory before forward pass
            torch.cuda.synchronize()
            memory_before = torch.cuda.memory_allocated(0) / 1024**3
            
            # Forward pass
            start_time = time.time()
            with torch.cuda.amp.autocast():
                output = model(dummy_input)
            torch.cuda.synchronize()
            forward_time = time.time() - start_time
            
            # Measure memory after forward pass
            memory_after = torch.cuda.memory_allocated(0) / 1024**3
            memory_used = memory_after - memory_before
            
            print(f"Batch size {bs:3d}: {memory_used:.2f} GB used, {forward_time:.3f}s forward pass")
            
            # Clean up
            del dummy_input, output
            torch.cuda.empty_cache()
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"Batch size {bs:3d}: OUT OF MEMORY")
                break
            else:
                print(f"Batch size {bs:3d}: Error - {e}")
                break


def test_data_loading_speed(config: Dict[str, Any]):
    """Test data loading speed with different configurations."""
    print(f"\n=== Data Loading Speed Test ===")
    
    try:
        # Test with different worker configurations
        worker_configs = [
            {'num_workers': 4, 'prefetch_factor': 2},
            {'num_workers': 8, 'prefetch_factor': 2},
            {'num_workers': 12, 'prefetch_factor': 3},
            {'num_workers': 16, 'prefetch_factor': 4},
        ]
        
        for worker_config in worker_configs:
            print(f"\nTesting with {worker_config['num_workers']} workers, prefetch_factor={worker_config['prefetch_factor']}")
            
            try:
                start_time = time.time()
                train_loader, val_loader, test_loader, metadata = create_eurosat_dataloaders(
                    data_dir=config['data_dir'],
                    batch_size=config['batch_size'],
                    train_split=config['train_split'],
                    val_split=config['val_split'],
                    test_split=config['test_split'],
                    num_workers=worker_config['num_workers'],
                    use_augmentation=config['use_augmentation'],
                    pin_memory=config.get('pin_memory', True),
                    prefetch_factor=worker_config['prefetch_factor']
                )
                load_time = time.time() - start_time
                
                print(f"  DataLoader creation time: {load_time:.3f}s")
                print(f"  Training batches: {len(train_loader)}")
                print(f"  Validation batches: {len(val_loader)}")
                print(f"  Test batches: {len(test_loader)}")
                
                # Test batch loading speed
                start_time = time.time()
                for i, (images, labels) in enumerate(train_loader):
                    if i >= 5:  # Test first 5 batches
                        break
                batch_time = time.time() - start_time
                print(f"  First 5 batches loading time: {batch_time:.3f}s")
                
            except Exception as e:
                print(f"  Error: {e}")
                
    except Exception as e:
        print(f"Data loading test failed: {e}")


def test_mixed_precision():
    """Test mixed precision training setup."""
    print(f"\n=== Mixed Precision Test ===")
    
    if not torch.cuda.is_available():
        print("CUDA not available for mixed precision test")
        return
    
    device = torch.device("cuda")
    
    # Test different dtypes
    dtypes = ['float16', 'bfloat16']
    
    for dtype in dtypes:
        try:
            print(f"\nTesting {dtype}:")
            
            # Create dummy model and data
            model = nn.Linear(100, 10).to(device)
            optimizer = torch.optim.Adam(model.parameters())
            scaler = torch.cuda.amp.GradScaler()
            
            x = torch.randn(32, 100).to(device)
            y = torch.randint(0, 10, (32,)).to(device)
            criterion = nn.CrossEntropyLoss()
            
            # Test forward pass
            start_time = time.time()
            with torch.cuda.amp.autocast(dtype=getattr(torch, dtype)):
                output = model(x)
                loss = criterion(output, y)
            forward_time = time.time() - start_time
            
            print(f"  Forward pass time: {forward_time:.4f}s")
            print(f"  Output dtype: {output.dtype}")
            
            # Test backward pass
            start_time = time.time()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            backward_time = time.time() - start_time
            
            print(f"  Backward pass time: {backward_time:.4f}s")
            
        except Exception as e:
            print(f"  Error with {dtype}: {e}")


def main():
    """Main test function."""
    print("=== A100 Configuration Test ===")
    
    # Get GPU info
    gpu_info = get_gpu_info()
    if gpu_info:
        print(f"GPU: {gpu_info['name']}")
        print(f"Total Memory: {gpu_info['memory_total']:.1f} GB")
        print(f"Compute Capability: {gpu_info['compute_capability']}")
        print(f"Multi-processors: {gpu_info['multi_processor_count']}")
    else:
        print("No GPU detected!")
        return
    
    # Test configurations
    configs = [
        ("Standard A100", create_a100_training_config()),
        ("Maximum Performance A100", create_a100_max_performance_config()),
        ("Conservative A100", create_a100_conservative_config()),
    ]
    
    for config_name, config in configs:
        print(f"\n{'='*50}")
        print(f"Testing {config_name} Configuration")
        print(f"{'='*50}")
        
        print(f"Batch size: {config['batch_size']}")
        print(f"Learning rate: {config['learning_rate']}")
        print(f"Num workers: {config['num_workers']}")
        print(f"Use AMP: {config['use_amp']}")
        print(f"AMP dtype: {config['amp_dtype']}")
        
        # Test data loading
        test_data_loading_speed(config)
        
        # Create model and test memory usage
        try:
            model = create_eurosat_model(
                num_classes=10,
                model_size=config['model_size'],
                use_pretrained=config['use_pretrained'],
                patch_size=config['patch_size']
            )
            test_memory_usage(model, config['batch_size'])
        except Exception as e:
            print(f"Model creation failed: {e}")
    
    # Test mixed precision
    test_mixed_precision()
    
    print(f"\n{'='*50}")
    print("Test completed!")
    print(f"{'='*50}")


if __name__ == "__main__":
    main() 