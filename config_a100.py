# %% [markdown]
# # A100 GPU Optimized Configuration for EuroSAT Training
# 
# This configuration is specifically optimized for NVIDIA A100 GPU with:
# - Larger batch sizes (128 instead of 32)
# - More data workers (8 instead of 4)
# - Mixed precision training (AMP)
# - Optimized data loading parameters
# - Higher learning rate due to larger batch size

# %%
from typing import Dict, Any

def create_a100_training_config() -> Dict[str, Any]:
    """Create A100-optimized training configuration."""
    config = {
        # Model configuration
        'model_size': 'base',  # 'tiny', 'small', 'base', 'large'
        'use_pretrained': False,
        'patch_size': 8,
        
        # Training configuration - A100 Optimized
        'epochs': 100,
        'batch_size': 192,  # Optimal batch size from test results
        'learning_rate': 3e-4,  # Scaled for optimal batch size
        'weight_decay': 0.01,
        'optimizer': 'adamw',  # Best for transformers
        'scheduler': 'cosine',  # Smooth learning rate decay
        'gradient_clip': 1.0,
        'patience': 20,
        
        # Data configuration - A100 Optimized
        'data_dir': './eurosat_npz',
        'train_split': 0.7,
        'val_split': 0.15,
        'test_split': 0.15,
        'use_augmentation': True,
        'num_workers': 8,  # Optimal workers from test results
        'pin_memory': True,  # Faster GPU transfer
        'prefetch_factor': 2,  # Best performance from tests
        
        # Mixed precision training - A100 Optimized
        'use_amp': True,  # Automatic Mixed Precision
        'amp_dtype': 'float16',  # Use float16 for faster training
        
        # Logging configuration
        'log_dir': 'logs/eurosat_a100',
        'checkpoint_dir': 'checkpoints/eurosat_a100',
        'seed': 42
    }
    
    return config


def create_a100_max_performance_config() -> Dict[str, Any]:
    """Create maximum performance configuration based on A100 test results."""
    config = create_a100_training_config()
    
    # Override for maximum A100 utilization based on test results
    config.update({
        'batch_size': 320,  # Maximum performance batch size
        'learning_rate': 5e-4,  # Higher learning rate for larger batch
        'num_workers': 12,  # Maximum recommended workers
        'prefetch_factor': 2,  # Best performance from tests
        'use_amp': True,
        'amp_dtype': 'float16',  # Better performance than bfloat16
    })
    
    return config


def create_a100_conservative_config() -> Dict[str, Any]:
    """Create conservative configuration for stable training."""
    config = create_a100_training_config()
    
    # Conservative settings for stable training
    config.update({
        'batch_size': 128,  # Conservative but still 4x default
        'learning_rate': 2e-4,  # Standard scaling
        'num_workers': 8,  # Optimal workers
        'prefetch_factor': 2,  # Best performance
        'use_amp': True,
        'amp_dtype': 'float16',
    })
    
    return config


def create_a100_large_batch_config() -> Dict[str, Any]:
    """Create configuration for even larger batch sizes on A100."""
    config = create_a100_training_config()
    
    # Override for maximum A100 utilization
    config.update({
        'batch_size': 256,  # Even larger batch size
        'learning_rate': 4e-4,  # Further increased for larger batch
        'num_workers': 12,  # More workers for larger batches
        'prefetch_factor': 3,  # Higher prefetch for larger batches
    })
    
    return config


def create_a100_mixed_precision_config() -> Dict[str, Any]:
    """Create configuration with aggressive mixed precision settings."""
    config = create_a100_training_config()
    
    # Override for maximum mixed precision benefits
    config.update({
        'use_amp': True,
        'amp_dtype': 'bfloat16',  # Use bfloat16 for better numerical stability
        'batch_size': 192,  # Slightly larger with bfloat16
        'learning_rate': 3e-4,
    })
    
    return config


# Performance monitoring configuration
def get_a100_monitoring_config() -> Dict[str, Any]:
    """Get configuration for monitoring A100 performance."""
    return {
        'log_gpu_memory': True,
        'log_batch_times': True,
        'log_throughput': True,
        'profile_memory': True,
        'save_memory_snapshots': True
    }


# Memory optimization configuration
def get_a100_memory_config() -> Dict[str, Any]:
    """Get memory optimization settings for A100."""
    return {
        'empty_cache_freq': 10,  # Empty cache every 10 batches
        'gradient_accumulation_steps': 1,  # Can be increased if needed
        'max_memory_usage': 0.9,  # Use up to 90% of GPU memory
        'memory_efficient_attention': True,  # If available
    }


if __name__ == "__main__":
    # Test configurations
    config = create_a100_training_config()
    print("A100 Training Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    print("\nA100 Large Batch Configuration:")
    large_config = create_a100_large_batch_config()
    for key, value in large_config.items():
        if key in config and config[key] != value:
            print(f"  {key}: {value} (was {config[key]})") 