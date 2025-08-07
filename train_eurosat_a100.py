# %% [markdown]
# # EuroSAT Training with A100 GPU Optimization
# 
# This script uses the A100-optimized configuration for training the EuroSAT model.
# Key optimizations include:
# - Larger batch sizes (128-256)
# - Mixed precision training (AMP)
# - Optimized data loading (8-12 workers)
# - Higher learning rates for larger batches

# %%
import os
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from tqdm import tqdm

# Local imports
from config_a100 import (
    create_a100_training_config, 
    create_a100_max_performance_config,
    create_a100_conservative_config
)
from data_loader_eurosat import create_eurosat_dataloaders
from models.vision_transformer import create_eurosat_model


def main():
    """Main training function with A100 optimizations."""
    print("=== EuroSAT Training with A100 GPU Optimization ===")
    
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Choose configuration
    print("\nSelect configuration:")
    print("1. Standard A100 (batch_size=192)")
    print("2. Maximum Performance A100 (batch_size=320)")
    print("3. Conservative A100 (batch_size=128)")
    
    choice = input("Enter choice (1, 2, or 3, default=2): ").strip()
    if choice == "1":
        config = create_a100_training_config()
        print("Using Standard A100 configuration")
    elif choice == "3":
        config = create_a100_conservative_config()
        print("Using Conservative A100 configuration")
    else:
        config = create_a100_max_performance_config()
        print("Using Maximum Performance A100 configuration")
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name}")
        print(f"GPU Memory: {gpu_memory:.1f} GB")
    
    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Num workers: {config['num_workers']}")
    print(f"  Use AMP: {config['use_amp']}")
    print(f"  AMP dtype: {config['amp_dtype']}")
    print(f"  Epochs: {config['epochs']}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    start_time = time.time()
    train_loader, val_loader, test_loader, metadata = create_eurosat_dataloaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        train_split=config['train_split'],
        val_split=config['val_split'],
        test_split=config['test_split'],
        num_workers=config['num_workers'],
        use_augmentation=config['use_augmentation'],
        pin_memory=config.get('pin_memory', True),
        prefetch_factor=config.get('prefetch_factor', 2)
    )
    load_time = time.time() - start_time
    print(f"Data loaders created in {load_time:.2f}s")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = create_eurosat_model(
        num_classes=len(metadata['class_names']),
        model_size=config['model_size'],
        use_pretrained=config['use_pretrained'],
        patch_size=config['patch_size']
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test memory usage with first batch
    print("\nTesting memory usage...")
    try:
        model = model.to(device)
        for batch_idx, (images, labels) in enumerate(train_loader):
            if batch_idx == 0:
                images = images.to(device)
                labels = labels.to(device)
                
                # Test forward pass
                if config['use_amp']:
                    with torch.cuda.amp.autocast(dtype=getattr(torch, config['amp_dtype'])):
                        outputs = model(images)
                else:
                    outputs = model(images)
                
                memory_used = torch.cuda.memory_allocated(0) / 1024**3
                print(f"Memory used for batch: {memory_used:.2f} GB")
                print(f"Batch shape: {images.shape}")
                print(f"Output shape: {outputs.shape}")
                break
    except Exception as e:
        print(f"Memory test failed: {e}")
        return
    
    # Create trainer (using the existing trainer from train_eurosat.py)
    print("\nStarting training...")
    
    # Import the trainer class
    import sys
    sys.path.append('.')
    from train_eurosat import EuroSATTrainer
    
    trainer = EuroSATTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=config,
        class_names=metadata['class_names']
    )
    
    # Train model
    start_time = time.time()
    trainer.train(num_epochs=config['epochs'])
    training_time = time.time() - start_time
    
    print(f"\nTraining completed in {training_time/3600:.2f} hours")
    
    # Test model
    print("\nEvaluating model on test set...")
    test_results = trainer.test_model()
    
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test F1 (Macro): {test_results['f1_macro']:.4f}")
    print(f"Test F1 (Weighted): {test_results['f1_weighted']:.4f}")
    
    # Plot results
    trainer.plot_training_history(save_path='training_history_a100.png')
    trainer.plot_confusion_matrix(
        test_results['confusion_matrix'],
        save_path='confusion_matrix_a100.png'
    )
    
    # Save results
    results_path = Path('results/eurosat_a100')
    results_path.mkdir(parents=True, exist_ok=True)
    
    with open(results_path / 'test_results.json', 'w') as f:
        json.dump({
            'accuracy': test_results['accuracy'],
            'f1_macro': test_results['f1_macro'],
            'f1_weighted': test_results['f1_weighted'],
            'classification_report': test_results['classification_report'],
            'training_time_hours': training_time / 3600,
            'config': config
        }, f, indent=2)
    
    print("\nTraining completed successfully!")
    print(f"Results saved to: {results_path}")


if __name__ == "__main__":
    main() 