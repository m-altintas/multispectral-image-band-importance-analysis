# %% [markdown]
# # Band Importance Analysis
# 
# This module implements various methods to analyze the importance of different
# spectral bands in multispectral satellite imagery classification. It includes:
# - Permutation importance
# - Feature ablation studies
# - Attention-based importance
# - Statistical analysis of band contributions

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
from sklearn.metrics import accuracy_score, f1_score
from sklearn.inspection import permutation_importance
from tqdm import tqdm
import pandas as pd

# Local imports
from data_loader_eurosat import create_eurosat_dataloaders
from models.vision_transformer import create_eurosat_model


class BandImportanceAnalyzer:
    """
    Analyzer for band importance in multispectral satellite imagery.
    
    This class implements various methods to analyze the importance of
    different spectral bands in classification tasks.
    """
    
    def __init__(self,
                 model: nn.Module,
                 test_loader: DataLoader,
                 device: torch.device,
                 band_names: List[str],
                 class_names: List[str]):
        """
        Initialize the band importance analyzer.
        
        Args:
            model: Trained PyTorch model
            test_loader: Test data loader
            device: Device to run analysis on
            band_names: List of band names
            class_names: List of class names
        """
        self.model = model.to(device)
        self.test_loader = test_loader
        self.device = device
        self.band_names = band_names
        self.class_names = class_names
        self.num_bands = len(band_names)
        
        # Store baseline performance
        self.baseline_accuracy = None
        self.baseline_f1 = None
        
        print(f"Band importance analyzer initialized with {self.num_bands} bands")
        print(f"Band names: {band_names}")
        print(f"Class names: {class_names}")
    
    def compute_baseline_performance(self) -> Dict[str, float]:
        """Compute baseline performance on test set."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="Computing baseline"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        accuracy = accuracy_score(all_labels, all_predictions)
        f1_macro = f1_score(all_labels, all_predictions, average='macro')
        f1_weighted = f1_score(all_labels, all_predictions, average='weighted')
        
        self.baseline_accuracy = accuracy
        self.baseline_f1 = f1_macro
        
        results = {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }
        
        print(f"Baseline performance: Accuracy={accuracy:.4f}, F1={f1_macro:.4f}")
        return results
    
    def permutation_importance_analysis(self,
                                      n_repeats: int = 10,
                                      random_state: int = 42) -> Dict[str, Any]:
        """
        Perform permutation importance analysis.
        
        This method randomly permutes each band and measures the drop in performance.
        
        Args:
            n_repeats: Number of times to repeat the permutation
            random_state: Random seed for reproducibility
            
        Returns:
            Dictionary containing importance scores and statistics
        """
        print(f"Starting permutation importance analysis with {n_repeats} repeats...")
        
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
        
        print("Permutation importance analysis completed!")
        print("Top 5 most important bands:")
        for i, (band, stats) in enumerate(sorted_bands[:5]):
            print(f"  {i+1}. {band}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        return results
    
    def _evaluate_with_permuted_band(self, band_idx: int) -> float:
        """Evaluate model performance with a specific band permuted."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Permute the specified band
                permuted_images = images.clone()
                batch_size = permuted_images.shape[0]
                
                # Randomly permute the band across the batch
                for i in range(batch_size):
                    # Get the band to permute (should be H x W)
                    band_to_permute = permuted_images[i, band_idx].contiguous()
                    
                    # Flatten, permute, and reshape
                    permuted_band_flat = band_to_permute.view(-1)[
                        torch.randperm(band_to_permute.numel(), device=self.device)
                    ]
                    permuted_images[i, band_idx] = permuted_band_flat.view(
                        band_to_permute.shape[0], band_to_permute.shape[1]
                    )
                
                outputs = self.model(permuted_images)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return accuracy_score(all_labels, all_predictions)
    
    def ablation_study(self) -> Dict[str, Any]:
        """
        Perform ablation study by removing one band at a time.
        
        This method evaluates performance when each band is completely removed
        (set to zero) from the input.
        """
        print("Starting ablation study...")
        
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
        
        print("Ablation study completed!")
        print("Top 5 bands by performance drop:")
        for i, (band, stats) in enumerate(sorted_ablation[:5]):
            print(f"  {i+1}. {band}: {stats['performance_drop']:.4f} ({stats['relative_drop']:.2%})")
        
        return results
    
    def _evaluate_with_ablated_band(self, band_idx: int) -> float:
        """Evaluate model performance with a specific band ablated (set to zero)."""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Ablate the specified band (set to zero)
                ablated_images = images.clone()
                ablated_images[:, band_idx] = 0.0
                
                outputs = self.model(ablated_images)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        return accuracy_score(all_labels, all_predictions)
    
    def attention_based_importance(self, num_samples: int = 100) -> Dict[str, Any]:
        """
        Analyze band importance using attention weights from Vision Transformer.
        
        This method extracts attention weights and analyzes which bands
        receive the most attention from the model.
        """
        print(f"Starting attention-based importance analysis with {num_samples} samples...")
        
        if not hasattr(self.model, 'get_attention_weights'):
            print("Warning: Model does not support attention weight extraction")
            return {}
        
        self.model.eval()
        band_attention_scores = {band: [] for band in self.band_names}
        
        sample_count = 0
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                if sample_count >= num_samples:
                    break
                
                images = images.to(self.device)
                
                # Get attention weights
                attention_weights = self.model.get_attention_weights(images)
                
                # Analyze attention patterns for each band
                for band_idx in range(self.num_bands):
                    # Extract attention to the class token for this band
                    # This is a simplified approach - you might want to implement
                    # more sophisticated attention analysis
                    band_attention = attention_weights[:, :, 0, band_idx + 1].mean().item()
                    band_attention_scores[self.band_names[band_idx]].append(band_attention)
                
                sample_count += images.shape[0]
        
        # Calculate statistics
        attention_stats = {}
        for band, scores in band_attention_scores.items():
            attention_stats[band] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'scores': scores
            }
        
        # Sort by mean attention
        sorted_attention = sorted(
            attention_stats.items(),
            key=lambda x: x[1]['mean'],
            reverse=True
        )
        
        results = {
            'attention_stats': attention_stats,
            'sorted_attention': sorted_attention,
            'num_samples': sample_count
        }
        
        print("Attention-based importance analysis completed!")
        print("Top 5 bands by attention score:")
        for i, (band, stats) in enumerate(sorted_attention[:5]):
            print(f"  {i+1}. {band}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        return results
    
    def statistical_band_analysis(self) -> Dict[str, Any]:
        """
        Perform statistical analysis of band characteristics.
        
        This method analyzes the statistical properties of each band
        and their correlation with classification performance.
        """
        print("Starting statistical band analysis...")
        
        # Collect band statistics
        band_stats = {}
        
        for band_idx in range(self.num_bands):
            band_name = self.band_names[band_idx]
            band_values = []
            
            for images, _ in self.test_loader:
                band_data = images[:, band_idx].flatten().numpy()
                band_values.extend(band_data)
            
            band_values = np.array(band_values)
            
            band_stats[band_name] = {
                'mean': np.mean(band_values),
                'std': np.std(band_values),
                'min': np.min(band_values),
                'max': np.max(band_values),
                'range': np.max(band_values) - np.min(band_values),
                'cv': np.std(band_values) / np.mean(band_values) if np.mean(band_values) != 0 else 0
            }
        
        # Calculate band correlations (optimized to avoid memory issues)
        print("  Computing band correlations...")
        sample_count = 0
        max_samples = 500  # Limit samples to avoid memory issues
        
        # Collect band means for correlation calculation
        band_means = {band: [] for band in self.band_names}
        
        for images, _ in self.test_loader:
            if sample_count >= max_samples:
                break
            
            # Calculate mean for each band in this batch
            for band_idx in range(self.num_bands):
                band_name = self.band_names[band_idx]
                band_mean = images[:, band_idx].mean().item()
                band_means[band_name].append(band_mean)
            
            sample_count += images.shape[0]
        
        # Convert to numpy arrays
        band_data_matrix = np.array([band_means[band] for band in self.band_names])
        correlation_matrix = np.corrcoef(band_data_matrix)
        
        results = {
            'band_stats': band_stats,
            'correlation_matrix': correlation_matrix,
            'band_names': self.band_names
        }
        
        print("Statistical band analysis completed!")
        return results
    
    def plot_importance_results(self,
                              permutation_results: Dict[str, Any],
                              ablation_results: Dict[str, Any],
                              attention_results: Optional[Dict[str, Any]] = None,
                              save_path: Optional[str] = None):
        """Plot comprehensive band importance results."""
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
            axes[0, 0].set_title('Permutation Importance')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Ablation study
        if ablation_results:
            bands = [band for band, _ in ablation_results['sorted_ablation']]
            drops = [stats['performance_drop'] for _, stats in ablation_results['sorted_ablation']]
            
            axes[0, 1].barh(range(len(bands)), drops)
            axes[0, 1].set_yticks(range(len(bands)))
            axes[0, 1].set_yticklabels(bands)
            axes[0, 1].set_xlabel('Performance Drop')
            axes[0, 1].set_title('Ablation Study')
            axes[0, 1].grid(True, alpha=0.3)
        
        # Attention-based importance
        if attention_results:
            bands = [band for band, _ in attention_results['sorted_attention']]
            means = [stats['mean'] for _, stats in attention_results['sorted_attention']]
            
            axes[1, 0].barh(range(len(bands)), means)
            axes[1, 0].set_yticks(range(len(bands)))
            axes[1, 0].set_yticklabels(bands)
            axes[1, 0].set_xlabel('Attention Score')
            axes[1, 0].set_title('Attention-Based Importance')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Correlation matrix
        if 'correlation_matrix' in locals():
            im = axes[1, 1].imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            axes[1, 1].set_xticks(range(len(self.band_names)))
            axes[1, 1].set_yticks(range(len(self.band_names)))
            axes[1, 1].set_xticklabels(self.band_names, rotation=45)
            axes[1, 1].set_yticklabels(self.band_names)
            axes[1, 1].set_title('Band Correlation Matrix')
            plt.colorbar(im, ax=axes[1, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Importance analysis plots saved to {save_path}")
        
        plt.show()
    
    def save_results(self,
                    permutation_results: Dict[str, Any],
                    ablation_results: Dict[str, Any],
                    attention_results: Optional[Dict[str, Any]] = None,
                    statistical_results: Optional[Dict[str, Any]] = None,
                    save_dir: str = 'results/band_importance'):
        """Save all analysis results to files."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save permutation importance results
        with open(save_path / 'permutation_importance.json', 'w') as f:
            json.dump(permutation_results, f, indent=2, default=str)
        
        # Save ablation results
        with open(save_path / 'ablation_study.json', 'w') as f:
            json.dump(ablation_results, f, indent=2, default=str)
        
        # Save attention results
        if attention_results:
            with open(save_path / 'attention_importance.json', 'w') as f:
                json.dump(attention_results, f, indent=2, default=str)
        
        # Save statistical results
        if statistical_results:
            with open(save_path / 'statistical_analysis.json', 'w') as f:
                json.dump(statistical_results, f, indent=2, default=str)
        
        # Create summary report
        summary = {
            'baseline_accuracy': self.baseline_accuracy,
            'baseline_f1': self.baseline_f1,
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
        
        print(f"All results saved to {save_path}")


def analyze_eurosat_band_importance(
    model_path: str,
    data_dir: str = './eurosat_npz',
    save_dir: str = 'results/band_importance',
    n_repeats: int = 10
) -> Dict[str, Any]:
    """
    Complete band importance analysis for EuroSAT dataset.
    
    Args:
        model_path: Path to trained model checkpoint
        data_dir: Directory containing EuroSAT data
        save_dir: Directory to save results
        n_repeats: Number of repeats for permutation importance
        
    Returns:
        Dictionary containing all analysis results
    """
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    _, _, test_loader, metadata = create_eurosat_dataloaders(
        data_dir=data_dir,
        batch_size=32,
        train_split=0.7,
        val_split=0.15,
        test_split=0.15,
        use_augmentation=False  # No augmentation for analysis
    )
    
    # Load model
    print("Loading model...")
    model = create_eurosat_model(
        num_classes=len(metadata['class_names']),
        model_size='base'
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create analyzer
    analyzer = BandImportanceAnalyzer(
        model=model,
        test_loader=test_loader,
        device=device,
        band_names=metadata['band_names'],
        class_names=metadata['class_names']
    )
    
    # Run analyses
    print("Running band importance analyses...")
    
    # Permutation importance
    permutation_results = analyzer.permutation_importance_analysis(n_repeats=n_repeats)
    
    # Ablation study
    ablation_results = analyzer.ablation_study()
    
    # Attention-based importance (if supported)
    attention_results = None
    try:
        attention_results = analyzer.attention_based_importance()
    except Exception as e:
        print(f"Attention analysis failed: {e}")
    
    # Statistical analysis
    statistical_results = analyzer.statistical_band_analysis()
    
    # Create save directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)
    
    # Plot results
    analyzer.plot_importance_results(
        permutation_results=permutation_results,
        ablation_results=ablation_results,
        attention_results=attention_results,
        save_path=f'{save_dir}/band_importance_analysis.png'
    )
    
    # Save results
    analyzer.save_results(
        permutation_results=permutation_results,
        ablation_results=ablation_results,
        attention_results=attention_results,
        statistical_results=statistical_results,
        save_dir=save_dir
    )
    
    return {
        'permutation_results': permutation_results,
        'ablation_results': ablation_results,
        'attention_results': attention_results,
        'statistical_results': statistical_results
    }


if __name__ == "__main__":
    # Example usage
    results = analyze_eurosat_band_importance(
        model_path='checkpoints/eurosat/best_checkpoint.pth',
        n_repeats=5
    )
    
    print("Band importance analysis completed!") 