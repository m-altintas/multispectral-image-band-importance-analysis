# %% [markdown]
# # EuroSAT Training Pipeline
# 
# This module provides a complete training pipeline for EuroSAT land cover
# classification using Vision Transformers. It includes:
# - Training loop with validation
# - Early stopping and model checkpointing
# - Learning rate scheduling
# - Performance metrics tracking
# - TensorBoard logging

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
import yaml

# Local imports
from data_loader_eurosat import create_eurosat_dataloaders
from models.vision_transformer import create_eurosat_model


class EuroSATTrainer:
    """
    Trainer class for EuroSAT land cover classification.
    
    This class handles the complete training pipeline including:
    - Model training and validation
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
                 class_names: Optional[List[str]] = None):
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
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config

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
        self.log_dir = Path(config.get('log_dir', 'logs/eurosat'))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)

        # Setup checkpointing
        self.checkpoint_dir = Path(config.get('checkpoint_dir', 'checkpoints/eurosat'))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Class names for metrics
        if class_names is not None:
            self.class_names = class_names
        else:
            # Try to get class names from dataset if available
            try:
                self.class_names = train_loader.dataset.dataset.get_class_names()
            except AttributeError:
                # Fallback to generic class names
                self.class_names = [f"Class_{i}" for i in range(10)]

        print(f"Trainer initialized with {len(self.class_names)} classes: {self.class_names}")
        print(f"Training on device: {device}")  
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        optimizer_name = self.config.get('optimizer', 'adamw').lower()
        lr = self.config.get('learning_rate', 1e-4)
        weight_decay = self.config.get('weight_decay', 0.01)
        
        if optimizer_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=(0.9, 0.999)
            )
        elif optimizer_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        scheduler_name = self.config.get('scheduler', 'cosine').lower()
        
        if scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.get('epochs', 100),
                eta_min=1e-6
            )
        elif scheduler_name == 'step':
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.get('step_size', 30),
                gamma=self.config.get('gamma', 0.1)
            )
        elif scheduler_name == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=10,
                verbose=True
            )
        elif scheduler_name == 'none':
            return None
        else:
            raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (images, labels) in enumerate(progress_bar):
            # Debug: Print input shapes and ranges
            if batch_idx == 0:
                print(f"[DEBUG] First batch - Images shape: {images.shape}, Labels shape: {labels.shape}")
                print(f"[DEBUG] Images range: [{images.min():.3f}, {images.max():.3f}]")
                print(f"[DEBUG] Labels: {labels}")
            
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass with mixed precision
            self.optimizer.zero_grad()
            
            try:
                if self.use_amp:
                    with torch.cuda.amp.autocast(dtype=getattr(torch, self.amp_dtype)):
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            except Exception as e:
                print(f"[ERROR] Forward pass failed at batch {batch_idx}: {e}")
                print(f"[ERROR] Images shape: {images.shape}, device: {images.device}")
                print(f"[ERROR] Labels shape: {labels.shape}, device: {labels.device}")
                raise e
            
            # Backward pass with mixed precision
            if self.use_amp:
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.get('gradient_clip', 0) > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['gradient_clip']
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                
                # Gradient clipping
                if self.config.get('gradient_clip', 0) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config['gradient_clip']
                    )
                
                self.optimizer.step()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            
            # Update loss
            total_loss += loss.item()
            
            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = correct_predictions / total_predictions
            progress_bar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'Acc': f'{avg_acc:.4f}'
            })
        
        epoch_loss = total_loss / len(self.train_loader)
        epoch_acc = correct_predictions / total_predictions
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self) -> Tuple[float, float, Dict[str, Any]]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc="Validation"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_predictions)
        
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
        all_probabilities = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="Testing"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)
                
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        f1_macro = f1_score(all_labels, all_predictions, average='macro')
        f1_weighted = f1_score(all_labels, all_predictions, average='weighted')
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        
        # Classification report
        class_report = classification_report(
            all_labels, all_predictions,
            target_names=self.class_names,
            output_dict=True
        )
        
        results = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }
        
        return results
    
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
            'config': self.config
        }
        
        # Save latest checkpoint
        latest_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / 'best_checkpoint.pth'
            torch.save(checkpoint, best_path)
            print(f"New best model saved with validation accuracy: {self.best_val_acc:.4f}")
    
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
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
    
    def train(self, num_epochs: int):
        """Main training loop."""
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Training phase
            train_loss, train_acc = self.train_epoch()
            
            # Validation phase
            val_loss, val_acc, val_metrics = self.validate_epoch()
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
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
            self.writer.add_scalar('Metrics/F1_Macro', val_metrics['f1_macro'], epoch)
            self.writer.add_scalar('Metrics/F1_Weighted', val_metrics['f1_weighted'], epoch)
            
            # Print epoch summary
            print(f"Epoch {epoch + 1}/{num_epochs}:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"  Val F1 (Macro): {val_metrics['f1_macro']:.4f}")
            print(f"  Learning Rate: {current_lr:.6f}")
            
            # Check for best model
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(is_best=is_best)
            
            # Early stopping
            patience = self.config.get('patience', 20)
            if self.patience_counter >= patience:
                print(f"Early stopping triggered after {patience} epochs without improvement")
                break
        
        print(f"Training completed. Best validation accuracy: {self.best_val_acc:.4f}")
        self.writer.close()
    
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
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate plot
        axes[1, 0].plot(self.training_history['learning_rate'])
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].grid(True)
        
        # Validation accuracy with best marker
        axes[1, 1].plot(self.training_history['val_acc'])
        best_epoch = np.argmax(self.training_history['val_acc'])
        best_acc = max(self.training_history['val_acc'])
        axes[1, 1].scatter(best_epoch, best_acc, color='red', s=100, zorder=5)
        axes[1, 1].set_title(f'Validation Accuracy (Best: {best_acc:.4f} at Epoch {best_epoch + 1})')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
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
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix plot saved to {save_path}")
        
        plt.show()


def create_training_config() -> Dict[str, Any]:
    """Create default training configuration."""
    config = {
        # Model configuration
        'model_size': 'base',  # 'tiny', 'small', 'base', 'large'
        'use_pretrained': False,
        'patch_size': 8,
        
        # Training configuration
        'epochs': 100,
        'batch_size': 128,  # Increased from 32 to 128 for A100
        'learning_rate': 2e-4,  # Slightly increased due to larger batch size
        'weight_decay': 0.01,
        'optimizer': 'adamw',  # 'adamw', 'adam', 'sgd'
        'scheduler': 'cosine',  # 'cosine', 'step', 'plateau', 'none'
        'gradient_clip': 1.0,
        'patience': 20,
        
        # Data configuration
        'data_dir': './eurosat_npz',
        'train_split': 0.7,
        'val_split': 0.15,
        'test_split': 0.15,
        'use_augmentation': True,
        'num_workers': 8,  # Increased from 4 to 8 for faster data loading
        'pin_memory': True,  # Enable pin memory for faster GPU transfer
        'prefetch_factor': 2,  # Prefetch factor for DataLoader
        
        # Mixed precision training for A100
        'use_amp': True,  # Automatic Mixed Precision
        'amp_dtype': 'float16',  # Use float16 for faster training
        
        # Logging configuration
        'log_dir': 'logs/eurosat',
        'checkpoint_dir': 'checkpoints/eurosat',
        'seed': 42
    }
    
    return config


def main():
    """Main training function."""
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Configuration
    config = create_training_config()
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create data loaders
    print("Creating data loaders...")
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
    
    # Create model
    print("Creating model...")
    model = create_eurosat_model(
        num_classes=len(metadata['class_names']),
        model_size=config['model_size'],
        use_pretrained=config['use_pretrained'],
        patch_size=config['patch_size']
    )
    
    # Create trainer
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
    trainer.train(num_epochs=config['epochs'])
    
    # Test model
    print("Evaluating model on test set...")
    test_results = trainer.test_model()
    
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test F1 (Macro): {test_results['f1_macro']:.4f}")
    print(f"Test F1 (Weighted): {test_results['f1_weighted']:.4f}")
    
    # Plot results
    trainer.plot_training_history(save_path='training_history.png')
    trainer.plot_confusion_matrix(
        test_results['confusion_matrix'],
        save_path='confusion_matrix.png'
    )
    
    # Save results
    results_path = Path('results/eurosat')
    results_path.mkdir(parents=True, exist_ok=True)
    
    with open(results_path / 'test_results.json', 'w') as f:
        json.dump({
            'accuracy': test_results['accuracy'],
            'f1_macro': test_results['f1_macro'],
            'f1_weighted': test_results['f1_weighted'],
            'classification_report': test_results['classification_report']
        }, f, indent=2)
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main() 