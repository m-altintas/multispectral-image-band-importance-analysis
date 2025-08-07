# %% [markdown]
# # OSCD Band Importance Analysis
# 
# This module implements band importance analysis specifically for OSCD change detection.
# It handles image pairs (before/after) and binary change detection labels.
# 
# Key differences from EuroSAT:
# - Input: Image pairs (before/after) instead of single images
# - Output: Binary change detection instead of multi-class classification
# - Model: OSCDChangeDetectionModel instead of MultispectralVisionTransformer

# %%
import os
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm
import pandas as pd

# Local imports
from data_loader_oscd import create_oscd_dataloaders
from models.vision_transformer import create_oscd_model


class OSCDBandImportanceAnalyzer:
    """
    Analyzer for band importance in OSCD change detection.
    
    This class implements various methods to analyze the importance of
    different spectral bands in change detection tasks.
    """
    
    def __init__(self,
                 model: nn.Module,
                 test_loader: DataLoader,
                 device: torch.device,
                 band_names: List[str]):
        """
        Initialize the OSCD band importance analyzer.
        
        Args:
            model: Trained OSCD PyTorch model
            test_loader: Test data loader
            device: Device to run analysis on
            band_names: List of band names
        """
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.band_names = band_names
        self.num_bands = len(band_names)
        
        # Store baseline performance
        self.baseline_accuracy = None
        self.baseline_f1 = None
        
        print(f"OSCD Band importance analyzer initialized with {self.num_bands} bands")
        print(f"Band names: {band_names}")
        print("Task: Binary Change Detection")
    
    def compute_baseline_performance(self) -> Dict[str, float]:
        """Compute baseline performance on test set."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Computing baseline"):
                # Handle the custom collate function output
                if isinstance(batch[0], list):
                    # Custom collate function returns lists
                    image_pairs = batch[0]
                    labels = batch[1]
                    
                    # Process each sample individually
                    for image_pair, label in zip(image_pairs, labels):
                        # Add batch dimension
                        images = image_pair.unsqueeze(0).to(self.device)  # Shape: (1, 2, 13, H, W)
                        label = label.unsqueeze(0).to(self.device)  # Shape: (1,)
                        
                        outputs = self.model(images)  # Shape: (1, 1)
                        
                        # Convert outputs to predictions
                        predictions = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
                        
                        all_predictions.append(predictions.cpu().numpy().item())
                        all_labels.append(label.cpu().numpy().item())
                else:
                    # Standard batch processing
                    images = batch[0].to(self.device)  # Shape: (B, 2, 13, H, W)
                    labels = batch[1].to(self.device)  # Shape: (B,)
                    
                    outputs = self.model(images)  # Shape: (B, 1)
                    
                    # Convert outputs to predictions
                    predictions = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
                    
                    all_predictions.extend(predictions.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions, average='binary', zero_division=0)
        precision = precision_score(all_labels, all_predictions, average='binary', zero_division=0)
        recall = recall_score(all_labels, all_predictions, average='binary', zero_division=0)
        
        self.baseline_accuracy = accuracy
        self.baseline_f1 = f1
        
        results = {
            'accuracy': accuracy,
            'f1': f1,
            'precision': precision,
            'recall': recall
        }
        
        print(f"Baseline performance: Accuracy={accuracy:.4f}, F1={f1:.4f}")
        return results
    
    def permutation_importance_analysis(self,
                                      n_repeats: int = 10,
                                      random_state: int = 42) -> Dict[str, Any]:
        """
        Perform permutation importance analysis for change detection.
        
        This method randomly permutes each band in both before/after images
        and measures the drop in performance.
        
        Args:
            n_repeats: Number of times to repeat the permutation
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary containing importance scores and statistics
        """
        print(f"Starting OSCD permutation importance analysis with {n_repeats} repeats...")
        
        if self.baseline_accuracy is None:
            self.compute_baseline_performance()
        
        # Store importance scores for each band
        importance_scores = {band: [] for band in self.band_names}
        
        # Set random seed
        np.random.seed(random_state)
        
        for repeat in range(n_repeats):
            print(f"Repeat {repeat + 1}/{n_repeats}")
            
            for band_idx in range(self.num_bands):
                # Evaluate model with permuted band
                accuracy = self._evaluate_with_permuted_band(band_idx)
                
                # Calculate importance as performance drop
                importance = self.baseline_accuracy - accuracy
                importance_scores[self.band_names[band_idx]].append(importance)
        
        # Calculate statistics
        importance_stats = {}
        for band, scores in importance_scores.items():
            importance_stats[band] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores),
                'scores': scores
            }
        
        # Sort bands by mean importance
        sorted_bands = sorted(
            importance_stats.items(),
            key=lambda x: x[1]['mean'],
            reverse=True
        )
        
        results = {
            'importance_stats': importance_stats,
            'sorted_bands': sorted_bands,
            'baseline_accuracy': self.baseline_accuracy,
            'n_repeats': n_repeats
        }
        
        print("OSCD Permutation importance analysis completed!")
        print(f"Baseline accuracy: {self.baseline_accuracy:.4f}")
        print("Top 5 most important bands for change detection:")
        for i, (band, stats) in enumerate(sorted_bands[:5]):
            print(f"  {i+1}. {band}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        # Debug: Print some individual scores to understand the distribution
        print("\nDebug: Sample importance scores for each band:")
        for band, stats in sorted_bands[:3]:  # Show first 3 bands
            print(f"  {band}: {stats['scores'][:5]}")  # Show first 5 scores
        
        return results
    
    def _evaluate_with_permuted_band(self, band_idx: int) -> float:
        """Evaluate model performance with a specific band permuted in both images."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                # Handle the custom collate function output
                if isinstance(batch[0], list):
                    # Custom collate function returns lists
                    image_pairs = batch[0]
                    labels = batch[1]
                    
                    # Process each sample individually
                    for image_pair, label in zip(image_pairs, labels):
                        # Add batch dimension
                        images = image_pair.unsqueeze(0).to(self.device)  # Shape: (1, 2, 13, H, W)
                        label = label.unsqueeze(0).to(self.device)  # Shape: (1,)
                        
                        # Permute the specified band in both before and after images
                        permuted_images = images.clone()
                        
                        # Randomly permute the band for both images
                        # Get the actual dimensions of the band
                        band_shape = permuted_images[0, 0, band_idx].shape
                        total_pixels = band_shape[0] * band_shape[1]
                        
                        # Permute in before image
                        permuted_images[0, 0, band_idx] = permuted_images[0, 0, band_idx].flatten()[
                            torch.randperm(total_pixels)
                        ].view(band_shape)
                        
                        # Permute in after image
                        permuted_images[0, 1, band_idx] = permuted_images[0, 1, band_idx].flatten()[
                            torch.randperm(total_pixels)
                        ].view(band_shape)
                        
                        outputs = self.model(permuted_images)
                        predictions = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
                        
                        all_predictions.append(predictions.cpu().numpy().item())
                        all_labels.append(label.cpu().numpy().item())
                else:
                    # Standard batch processing
                    images = batch[0].to(self.device)  # Shape: (B, 2, 13, H, W)
                    labels = batch[1].to(self.device)  # Shape: (B,)
                    
                    # Permute the specified band in both before and after images
                    permuted_images = images.clone()
                    batch_size = permuted_images.shape[0]
                    
                    # Randomly permute the band across the batch for both images
                    for i in range(batch_size):
                        # Get the actual dimensions of the band
                        band_shape = permuted_images[i, 0, band_idx].shape
                        total_pixels = band_shape[0] * band_shape[1]
                        
                        # Permute in before image
                        permuted_images[i, 0, band_idx] = permuted_images[i, 0, band_idx].flatten()[
                            torch.randperm(total_pixels)
                        ].view(band_shape)
                        
                        # Permute in after image
                        permuted_images[i, 1, band_idx] = permuted_images[i, 1, band_idx].flatten()[
                            torch.randperm(total_pixels)
                        ].view(band_shape)
                    
                    outputs = self.model(permuted_images)
                    predictions = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
                    
                    all_predictions.extend(predictions.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
        
        return accuracy_score(all_labels, all_predictions)
    
    def ablation_study(self) -> Dict[str, Any]:
        """
        Perform ablation study by removing one band at a time.
        
        This method evaluates performance when each band is completely removed
        (set to zero) from both before and after images.
        """
        print("Starting OSCD ablation study...")
        
        if self.baseline_accuracy is None:
            self.compute_baseline_performance()
        
        ablation_results = {}
        
        for band_idx in range(self.num_bands):
            band_name = self.band_names[band_idx]
            print(f"Testing ablation of band: {band_name}")
            
            accuracy = self._evaluate_with_ablated_band(band_idx)
            performance_drop = self.baseline_accuracy - accuracy
            
            ablation_results[band_name] = {
                'accuracy': accuracy,
                'performance_drop': performance_drop,
                'relative_drop': performance_drop / self.baseline_accuracy
            }
        
        # Sort by performance drop
        sorted_ablation = sorted(
            ablation_results.items(),
            key=lambda x: x[1]['performance_drop'],
            reverse=True
        )
        
        results = {
            'ablation_results': ablation_results,
            'sorted_ablation': sorted_ablation,
            'baseline_accuracy': self.baseline_accuracy
        }
        
        print("OSCD Ablation study completed!")
        print(f"Baseline accuracy: {self.baseline_accuracy:.4f}")
        print("Top 5 bands by performance drop for change detection:")
        for i, (band, stats) in enumerate(sorted_ablation[:5]):
            print(f"  {i+1}. {band}: {stats['performance_drop']:.4f} ({stats['relative_drop']:.2%})")
        
        # Debug: Print some individual ablation results
        print("\nDebug: Sample ablation results:")
        for band, stats in sorted_ablation[:3]:  # Show first 3 bands
            print(f"  {band}: accuracy={stats['accuracy']:.4f}, drop={stats['performance_drop']:.4f}")
        
        return results
    
    def _evaluate_with_ablated_band(self, band_idx: int) -> float:
        """Evaluate model performance with a specific band ablated (set to zero) in both images."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                # Handle the custom collate function output
                if isinstance(batch[0], list):
                    # Custom collate function returns lists
                    image_pairs = batch[0]
                    labels = batch[1]
                    
                    # Process each sample individually
                    for image_pair, label in zip(image_pairs, labels):
                        # Add batch dimension
                        images = image_pair.unsqueeze(0).to(self.device)  # Shape: (1, 2, 13, H, W)
                        label = label.unsqueeze(0).to(self.device)  # Shape: (1,)
                        
                        # Ablate the specified band (set to zero) in both before and after images
                        ablated_images = images.clone()
                        ablated_images[0, 0, band_idx] = 0.0  # Before image
                        ablated_images[0, 1, band_idx] = 0.0  # After image
                        
                        outputs = self.model(ablated_images)
                        predictions = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
                        
                        all_predictions.append(predictions.cpu().numpy().item())
                        all_labels.append(label.cpu().numpy().item())
                else:
                    # Standard batch processing
                    images = batch[0].to(self.device)  # Shape: (B, 2, 13, H, W)
                    labels = batch[1].to(self.device)  # Shape: (B,)
                    
                    # Ablate the specified band (set to zero) in both before and after images
                    ablated_images = images.clone()
                    ablated_images[:, 0, band_idx] = 0.0  # Before image
                    ablated_images[:, 1, band_idx] = 0.0  # After image
                    
                    outputs = self.model(ablated_images)
                    predictions = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
                    
                    all_predictions.extend(predictions.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
        
        return accuracy_score(all_labels, all_predictions)
    
    def statistical_band_analysis(self) -> Dict[str, Any]:
        """
        Perform statistical analysis of band characteristics for change detection.
        
        This method analyzes the statistical properties of each band
        and their correlation with change detection performance.
        """
        print("Starting OSCD statistical band analysis...")
        
        # Collect band statistics
        band_stats = {}
        
        for band_idx in range(self.num_bands):
            band_name = self.band_names[band_idx]
            before_values = []
            after_values = []
            
            for batch in self.test_loader:
                # Handle the custom collate function output
                if isinstance(batch[0], list):
                    # Custom collate function returns lists
                    image_pairs = batch[0]
                    
                    # Process each sample individually
                    for image_pair in image_pairs:
                        # Extract before and after band data
                        before_data = image_pair[0, band_idx].flatten().numpy()
                        after_data = image_pair[1, band_idx].flatten().numpy()
                        
                        before_values.extend(before_data)
                        after_values.extend(after_data)
                else:
                    # Standard batch processing
                    images = batch[0]
                    # Extract before and after band data
                    before_data = images[:, 0, band_idx].flatten().numpy()
                    after_data = images[:, 1, band_idx].flatten().numpy()
                    
                    before_values.extend(before_data)
                    after_values.extend(after_data)
            
            before_values = np.array(before_values)
            after_values = np.array(after_values)
            
            # Calculate change statistics
            change_values = after_values - before_values
            
            band_stats[band_name] = {
                'before_mean': np.mean(before_values),
                'before_std': np.std(before_values),
                'after_mean': np.mean(after_values),
                'after_std': np.std(after_values),
                'change_mean': np.mean(change_values),
                'change_std': np.std(change_values),
                'change_range': np.max(change_values) - np.min(change_values),
                'change_cv': np.std(change_values) / np.mean(change_values) if np.mean(change_values) != 0 else 0
            }
        
        # Calculate band correlations for change detection
        all_band_data = []
        for batch in self.test_loader:
            # Take a subset to avoid memory issues
            if len(all_band_data) < 1000:
                # Handle the custom collate function output
                if isinstance(batch[0], list):
                    # Custom collate function returns lists
                    image_pairs = batch[0]
                    
                    # Process each sample individually
                    for image_pair in image_pairs:
                        # Calculate change for each band
                        change_data = image_pair[1] - image_pair[0]  # after - before
                        band_change_data = change_data.reshape(1, -1).numpy()
                        all_band_data.extend(band_change_data)
                else:
                    # Standard batch processing
                    images = batch[0]
                    # Calculate change for each band
                    change_data = images[:, 1] - images[:, 0]  # after - before
                    band_change_data = change_data.reshape(change_data.shape[0], -1).numpy()
                    all_band_data.extend(band_change_data)
        
        all_band_data = np.array(all_band_data)
        # Handle potential NaN values in correlation calculation
        correlation_matrix = np.corrcoef(all_band_data.T, rowvar=False)
        # Replace any NaN values with 0
        correlation_matrix = np.nan_to_num(correlation_matrix, nan=0.0)
        
        results = {
            'band_stats': band_stats,
            'correlation_matrix': correlation_matrix,
            'band_names': self.band_names
        }
        
        print("OSCD Statistical band analysis completed!")
        return results
    
    def plot_importance_results(self,
                              permutation_results: Dict[str, Any],
                              ablation_results: Dict[str, Any],
                              save_path: Optional[str] = None):
        """Plot comprehensive OSCD band importance results."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Permutation importance
        if permutation_results:
            bands = [band for band, _ in permutation_results['sorted_bands']]
            means = [stats['mean'] for _, stats in permutation_results['sorted_bands']]
            stds = [stats['std'] for _, stats in permutation_results['sorted_bands']]
            
            axes[0, 0].barh(range(len(bands)), means, xerr=stds, capsize=5)
            axes[0, 0].set_yticks(range(len(bands)))
            axes[0, 0].set_yticklabels(bands)
            axes[0, 0].set_xlabel('Performance Drop')
            axes[0, 0].set_title('OSCD Permutation Importance (Change Detection)')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Ablation study
        if ablation_results:
            bands = [band for band, _ in ablation_results['sorted_ablation']]
            drops = [stats['performance_drop'] for _, stats in ablation_results['sorted_ablation']]
            
            axes[0, 1].barh(range(len(bands)), drops)
            axes[0, 1].set_yticks(range(len(bands)))
            axes[0, 1].set_yticklabels(bands)
            axes[0, 1].set_xlabel('Performance Drop')
            axes[0, 1].set_title('OSCD Ablation Study (Change Detection)')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Change statistics
        if 'band_stats' in locals():
            bands = list(band_stats.keys())
            change_means = [band_stats[band]['change_mean'] for band in bands]
            change_stds = [band_stats[band]['change_std'] for band in bands]
            
            axes[1, 0].barh(range(len(bands)), change_means, xerr=change_stds, capsize=5)
            axes[1, 0].set_yticks(range(len(bands)))
            axes[1, 0].set_yticklabels(bands)
            axes[1, 0].set_xlabel('Mean Change')
            axes[1, 0].set_title('Band Change Statistics')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Correlation matrix
        if 'correlation_matrix' in locals():
            im = axes[1, 1].imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            axes[1, 1].set_xticks(range(len(self.band_names)))
            axes[1, 1].set_yticks(range(len(self.band_names)))
            axes[1, 1].set_xticklabels(self.band_names, rotation=45)
            axes[1, 1].set_yticklabels(self.band_names)
            axes[1, 1].set_title('OSCD Band Change Correlation Matrix')
            plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"OSCD Importance analysis plots saved to {save_path}")
        
        plt.show()
    
    def save_results(self,
                    permutation_results: Dict[str, Any],
                    ablation_results: Dict[str, Any],
                    statistical_results: Optional[Dict[str, Any]] = None,
                    save_dir: str = 'results/oscd_band_importance'):
        """Save all OSCD analysis results to files."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save permutation importance results
        with open(save_path / 'permutation_importance.json', 'w') as f:
            json.dump(permutation_results, f, indent=2, default=str)
        
        # Save ablation results
        with open(save_path / 'ablation_study.json', 'w') as f:
            json.dump(ablation_results, f, indent=2, default=str)
        
        # Save statistical results
        if statistical_results:
            with open(save_path / 'statistical_analysis.json', 'w') as f:
                json.dump(statistical_results, f, indent=2, default=str)
        
        # Create summary report
        summary = {
            'baseline_accuracy': self.baseline_accuracy,
            'baseline_f1': self.baseline_f1,
            'task': 'change_detection',
            'top_5_permutation': [
                {'band': band, 'importance': stats['mean']}
                for band, stats in permutation_results['sorted_bands'][:5]
            ],
            'top_5_ablation': [
                {'band': band, 'drop': stats['performance_drop']}
                for band, stats in ablation_results['sorted_ablation'][:5]
            ]
        }
        
        with open(save_path / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"All OSCD results saved to {save_path}")


def analyze_oscd_band_importance(
    model_path: str,
    data_dir: str = './oscd_npz',
    save_dir: str = 'results/oscd_band_importance',
    n_repeats: int = 10
) -> Dict[str, Any]:
    """
    Complete band importance analysis for OSCD dataset.
    
    Args:
        model_path: Path to trained OSCD model checkpoint
        data_dir: Directory containing OSCD data
        save_dir: Directory to save results
        n_repeats: Number of repeats for permutation importance
        
    Returns:
        Dictionary containing all analysis results
    """
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("Loading OSCD data...")
    _, _, test_loader, metadata = create_oscd_dataloaders(
        data_dir=data_dir,
        batch_size=1,  # Use batch size 1 to avoid memory issues with large images
        train_split=0.7,
        val_split=0.15,
        test_split=0.15,
        use_augmentation=True,  # Need transforms for resizing, but will use val_transforms (no augmentation)
        target_size=64  # Ensure all images are resized to 64x64 for the model
    )
    
    # Load model
    print("Loading OSCD model...")
    model = create_oscd_model(
        model_size='base'
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create analyzer
    analyzer = OSCDBandImportanceAnalyzer(
        model=model,
        test_loader=test_loader,
        device=device,
        band_names=metadata['band_names']
    )
    
    # Run analyses
    print("Running OSCD band importance analyses...")
    
    # Permutation importance
    permutation_results = analyzer.permutation_importance_analysis(n_repeats=n_repeats)
    
    # Ablation study
    ablation_results = analyzer.ablation_study()
    
    # Statistical analysis
    statistical_results = analyzer.statistical_band_analysis()
    
    # Create save directory first
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Plot results
    analyzer.plot_importance_results(
        permutation_results=permutation_results,
        ablation_results=ablation_results,
        save_path=str(save_path / 'oscd_band_importance_analysis.png')
    )
    
    # Save results
    analyzer.save_results(
        permutation_results=permutation_results,
        ablation_results=ablation_results,
        statistical_results=statistical_results,
        save_dir=save_dir
    )
    
    return {
        'permutation_results': permutation_results,
        'ablation_results': ablation_results,
        'statistical_results': statistical_results
    }


if __name__ == "__main__":
    # Example usage
    results = analyze_oscd_band_importance(
        model_path='checkpoints/oscd_a100/best_checkpoint.pth',
        n_repeats=5
    )
    
    print("OSCD Band importance analysis completed!") 