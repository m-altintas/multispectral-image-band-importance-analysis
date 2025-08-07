# %% [markdown]
# # EuroSAT Training with Band Selection
# 
# This script trains EuroSAT models on only selected bands from the multispectral dataset.
# Key features:
# - Train on specific band combinations (e.g., RGB only, NIR only, etc.)
# - Compare performance across different band selections
# - A100 GPU optimizations
# - Comprehensive evaluation and visualization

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
from data_loader_eurosat_bands import create_eurosat_band_dataloaders
from models.vision_transformer import create_eurosat_model


class EuroSATBandTrainer:
    """
    Trainer class for EuroSAT land cover classification with band selection.
    
    This class handles the complete training pipeline including:
    - Model training and validation on selected bands
    - Performance metrics tracking
    - Model checkpointing
    - Learning rate scheduling
    - Early stopping
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 test_loader: DataLoader,
                 device: torch.device,
                 config: Dict[str, Any],
                 class_names: Optional[List[str]] = None,
                 band_names: Optional[List[str]] = None):
        """
        Initialize the trainer.

        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            test_loader: Test data loader
            device: Device to train on
            config: Training configuration dictionary
            class_names: List of class names for metrics
            band_names: List of band names being used
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config
        self.class_names = class_names or [f"Class_{i}" for i in range(10)]
        self.band_names = band_names or []

        # Training components
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()
        
        # Mixed precision training setup
        self.use_amp = config.get('use_amp', False)
        self.amp_dtype = config.get('amp_dtype', 'float16')
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
            print(f"[INFO] Using Automatic Mixed Precision with {self.amp_dtype}")
        else:
            self.scaler = None

        # Training state
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.training_history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rate': []
        }

        # Setup logging
        self.log_dir = Path(config.get('log_dir', 'logs'))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create unique log directory for this band configuration
        band_suffix = "_".join(self.band_names) if self.band_names else "all_bands"
        self.run_log_dir = self.log_dir / f"eurosat_bands_{band_suffix}_{int(time.time())}"
        self.run_log_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir=str(self.run_log_dir))
        
        # Checkpoint directory
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[INFO] Trainer initialized for bands: {self.band_names}")
        print(f"[INFO] Log directory: {self.run_log_dir}")
        print(f"[INFO] Checkpoint directory: {self.checkpoint_dir}")

    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        optimizer_name = self.config.get('optimizer', 'adamw').lower()
        learning_rate = self.config.get('learning_rate', 1e-4)
        weight_decay = self.config.get('weight_decay', 0.01)
        
        if optimizer_name == 'adamw':
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
                betas=(0.9, 0.999)
            )
        elif optimizer_name == 'adam':
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'sgd':
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=learning_rate,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
        
        print(f"[INFO] Using {optimizer_name} optimizer with lr={learning_rate}")
        return optimizer

    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        scheduler_name = self.config.get('scheduler', 'cosine').lower()
        
        if scheduler_name == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('epochs', 100),
                eta_min=1e-6
            )
        elif scheduler_name == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('step_size', 30),
                gamma=self.config.get('gamma', 0.1)
            )
        elif scheduler_name == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=10,
                verbose=True
            )
        else:
            scheduler = None
        
        if scheduler:
            print(f"[INFO] Using {scheduler_name} scheduler")
        else:
            print("[INFO] No scheduler used")
        
        return scheduler

    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_amp:
                with torch.cuda.amp.autocast(dtype=getattr(torch, self.amp_dtype)):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            total_loss += loss.item()
            
            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = 100.0 * correct / total
            pbar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'Acc': f'{avg_acc:.2f}%'
            })
        
        epoch_loss = total_loss / len(self.train_loader)
        epoch_acc = 100.0 * correct / total
        
        return epoch_loss, epoch_acc

    def validate_epoch(self) -> Tuple[float, float, Dict[str, Any]]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validation"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                if self.use_amp:
                    with torch.cuda.amp.autocast(dtype=getattr(torch, self.amp_dtype)):
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                total_loss += loss.item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = 100.0 * correct / total
        
        # Calculate additional metrics
        metrics = {
            'f1_macro': f1_score(all_labels, all_predictions, average='macro'),
            'f1_weighted': f1_score(all_labels, all_predictions, average='weighted'),
            'confusion_matrix': confusion_matrix(all_labels, all_predictions)
        }
        
        return epoch_loss, epoch_acc, metrics

    def test_model(self) -> Dict[str, Any]:
        """Evaluate model on test set."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="Testing"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                if self.use_amp:
                    with torch.cuda.amp.autocast(dtype=getattr(torch, self.amp_dtype)):
                        outputs = self.model(images)
                else:
                    outputs = self.model(images)
                
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        f1_macro = f1_score(all_labels, all_predictions, average='macro')
        f1_weighted = f1_score(all_labels, all_predictions, average='weighted')
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        
        # Generate classification report
        class_report = classification_report(
            all_labels, all_predictions,
            target_names=self.class_names,
            output_dict=True
        )
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'predictions': all_predictions,
            'labels': all_labels
        }

    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history,
            'config': self.config,
            'band_names': self.band_names
        }
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / f"latest_checkpoint_bands_{'_'.join(self.band_names)}.pth"
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / f"best_checkpoint_bands_{'_'.join(self.band_names)}.pth"
            torch.save(checkpoint, best_path)
            print(f"[INFO] Best model saved to {best_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_acc = checkpoint['best_val_acc']
        self.best_val_loss = checkpoint['best_val_loss']
        self.training_history = checkpoint['training_history']
        print(f"[INFO] Checkpoint loaded from {checkpoint_path}")

    def train(self, num_epochs: int):
        """Train the model for specified number of epochs."""
        print(f"[INFO] Starting training for {num_epochs} epochs")
        print(f"[INFO] Training on bands: {self.band_names}")
        
        patience = self.config.get('patience', 20)
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_loss, train_acc = self.train_epoch()
            
            # Validation phase
            val_loss, val_acc, val_metrics = self.validate_epoch()
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()
            
            # Log metrics
            current_lr = self.optimizer.param_groups[0]['lr']
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            self.training_history['learning_rate'].append(current_lr)
            
            # TensorBoard logging
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Validation', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            self.writer.add_scalar('F1_Macro/Validation', val_metrics['f1_macro'], epoch)
            self.writer.add_scalar('F1_Weighted/Validation', val_metrics['f1_weighted'], epoch)
            
            # Print progress
            print(f"Epoch {epoch + 1}/{num_epochs}:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"  Val F1 (Macro): {val_metrics['f1_macro']:.4f}")
            print(f"  Learning Rate: {current_lr:.6f}")
            
            # Check for best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint(is_best=True)
                print(f"[INFO] New best validation accuracy: {val_acc:.2f}%")
            else:
                self.patience_counter += 1
                self.save_checkpoint(is_best=False)
            
            # Early stopping
            if self.patience_counter >= patience:
                print(f"[INFO] Early stopping triggered after {patience} epochs without improvement")
                break
        
        self.writer.close()
        print(f"[INFO] Training completed. Best validation accuracy: {self.best_val_acc:.2f}%")

    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training history."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss plot
        axes[0, 0].plot(self.training_history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.training_history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy plot
        axes[0, 1].plot(self.training_history['train_acc'], label='Train Accuracy')
        axes[0, 1].plot(self.training_history['val_acc'], label='Validation Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate plot
        axes[1, 0].plot(self.training_history['learning_rate'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].grid(True)
        
        # Combined plot
        ax2 = axes[1, 1].twinx()
        line1 = axes[1, 1].plot(self.training_history['train_loss'], 'b-', label='Train Loss')
        line2 = ax2.plot(self.training_history['train_acc'], 'r-', label='Train Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss', color='b')
        ax2.set_ylabel('Accuracy (%)', color='r')
        axes[1, 1].set_title('Training Loss and Accuracy')
        
        # Combine legends
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        axes[1, 1].legend(lines, labels, loc='upper right')
        
        plt.suptitle(f'Training History - Bands: {", ".join(self.band_names)}')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Training history saved to {save_path}")
        
        plt.show()

    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, save_path: Optional[str] = None):
        """Plot confusion matrix."""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title(f'Confusion Matrix - Bands: {", ".join(self.band_names)}')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Confusion matrix saved to {save_path}")
        
        plt.show()


def create_band_training_config() -> Dict[str, Any]:
    """Create training configuration for band selection experiments."""
    return {
        # Model configuration
        'model_size': 'base',  # 'small', 'base', 'large'
        'use_pretrained': True,
        'patch_size': 4,
        
        # Training configuration
        'batch_size': 128,
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'epochs': 100,
        'patience': 20,
        
        # Optimizer and scheduler
        'optimizer': 'adamw',
        'scheduler': 'cosine',
        
        # Data configuration
        'data_dir': './eurosat_npz',
        'train_split': 0.7,
        'val_split': 0.15,
        'test_split': 0.15,
        'use_augmentation': True,
        'num_workers': 8,
        'pin_memory': True,
        'prefetch_factor': 2,
        
        # A100 optimizations
        'use_amp': True,
        'amp_dtype': 'float16',
        
        # Logging and checkpointing
        'log_dir': 'logs',
        'checkpoint_dir': 'checkpoints',
        
        # Augmentation parameters
        'p_flip': 0.5,
        'p_rotate': 0.5,
        'p_color_jitter': 0.3,
        'p_noise': 0.1
    }


def main():
    """Main training function with band selection."""
    print("=== EuroSAT Training with Band Selection ===")
    
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Define band configurations to test
    band_configs = [
        {
            'name': 'RGB',
            'bands': [0, 1, 2],
            'description': 'RGB bands (B01, B02, B03)'
        },
        {
            'name': 'NIR',
            'bands': [3, 4, 5],
            'description': 'NIR bands (B04, B05, B06)'
        },
        {
            'name': 'RGB_NIR',
            'bands': [0, 1, 2, 3, 4, 5],
            'description': 'RGB + NIR (6 bands)'
        },
        {
            'name': 'SWIR',
            'bands': [6, 7, 8, 9, 10, 11, 12],
            'description': 'SWIR bands (B07-B12)'
        },
        {
            'name': 'ALL',
            'bands': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            'description': 'All bands (13 bands)'
        }
    ]
    
    # Let user choose configuration
    print("\nAvailable band configurations:")
    for i, config in enumerate(band_configs):
        print(f"{i+1}. {config['name']}: {config['description']}")
    
    choice = input("\nEnter choice (1-5, default=1): ").strip()
    if not choice:
        choice = "1"
    
    try:
        selected_config = band_configs[int(choice) - 1]
    except (ValueError, IndexError):
        print("Invalid choice, using RGB configuration")
        selected_config = band_configs[0]
    
    print(f"\nSelected: {selected_config['name']} - {selected_config['description']}")
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name}")
        print(f"GPU Memory: {gpu_memory:.1f} GB")
    
    # Create training configuration
    config = create_band_training_config()
    
    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Selected bands: {selected_config['bands']}")
    print(f"  Band names: {selected_config['description']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Num workers: {config['num_workers']}")
    print(f"  Use AMP: {config['use_amp']}")
    print(f"  Epochs: {config['epochs']}")
    
    # Create data loaders with band selection
    print("\nCreating data loaders...")
    start_time = time.time()
    train_loader, val_loader, test_loader, metadata = create_eurosat_band_dataloaders(
        data_dir=config['data_dir'],
        selected_bands=selected_config['bands'],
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
    
    # Create trainer
    print("\nStarting training...")
    trainer = EuroSATBandTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=config,
        class_names=metadata['class_names'],
        band_names=metadata['band_names']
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
    results_dir = Path('results') / f'eurosat_bands_{selected_config["name"]}'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    trainer.plot_training_history(save_path=results_dir / 'training_history.png')
    trainer.plot_confusion_matrix(
        test_results['confusion_matrix'],
        save_path=results_dir / 'confusion_matrix.png'
    )
    
    # Save results
    results_data = {
        'band_config': selected_config,
        'accuracy': test_results['accuracy'],
        'f1_macro': test_results['f1_macro'],
        'f1_weighted': test_results['f1_weighted'],
        'classification_report': test_results['classification_report'],
        'training_time_hours': training_time / 3600,
        'config': config,
        'metadata': metadata
    }
    
    with open(results_dir / 'test_results.json', 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\nTraining completed successfully!")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main() 