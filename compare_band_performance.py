# %% [markdown]
# # EuroSAT Band Performance Comparison
# 
# This script compares the performance of different band configurations on the EuroSAT dataset.
# It trains models on various band combinations and provides comprehensive analysis.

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
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from tqdm import tqdm

# Local imports
from config_a100 import create_a100_training_config
from data_loader_eurosat_bands import create_eurosat_band_dataloaders
from models.vision_transformer import create_eurosat_model
from train_eurosat_bands import EuroSATBandTrainer


def run_band_experiment(
    band_config: Dict[str, Any],
    config: Dict[str, Any],
    device: torch.device,
    results_dir: Path
) -> Dict[str, Any]:
    """
    Run a single band configuration experiment.
    
    Args:
        band_config: Band configuration dictionary
        config: Training configuration
        device: Device to train on
        results_dir: Directory to save results
        
    Returns:
        Dictionary containing experiment results
    """
    print(f"\n{'='*60}")
    print(f"Running experiment: {band_config['name']}")
    print(f"Bands: {band_config['description']}")
    print(f"Band indices: {band_config['bands']}")
    print(f"{'='*60}")
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader, test_loader, metadata = create_eurosat_band_dataloaders(
        data_dir=config['data_dir'],
        selected_bands=band_config['bands'],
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
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create trainer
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
    print("Starting training...")
    start_time = time.time()
    trainer.train(num_epochs=config['epochs'])
    training_time = time.time() - start_time
    
    # Test model
    print("Evaluating model...")
    test_results = trainer.test_model()
    
    # Save results
    experiment_dir = results_dir / f"experiment_{band_config['name']}"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    # Save training history plot
    trainer.plot_training_history(save_path=experiment_dir / 'training_history.png')
    
    # Save confusion matrix
    trainer.plot_confusion_matrix(
        test_results['confusion_matrix'],
        save_path=experiment_dir / 'confusion_matrix.png'
    )
    
    # Prepare results data
    results_data = {
        'band_config': band_config,
        'accuracy': test_results['accuracy'],
        'f1_macro': test_results['f1_macro'],
        'f1_weighted': test_results['f1_weighted'],
        'classification_report': test_results['classification_report'],
        'training_time_hours': training_time / 3600,
        'best_val_acc': trainer.best_val_acc,
        'best_val_loss': trainer.best_val_loss,
        'config': config,
        'metadata': metadata,
        'training_history': trainer.training_history
    }
    
    # Save results to JSON
    with open(experiment_dir / 'results.json', 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"Experiment completed!")
    print(f"Test Accuracy: {test_results['accuracy']:.4f}")
    print(f"Test F1 (Macro): {test_results['f1_macro']:.4f}")
    print(f"Training Time: {training_time/3600:.2f} hours")
    
    return results_data


def compare_band_configurations(
    band_configs: List[Dict[str, Any]],
    config: Dict[str, Any],
    device: torch.device,
    results_dir: Path
) -> pd.DataFrame:
    """
    Compare multiple band configurations.
    
    Args:
        band_configs: List of band configuration dictionaries
        config: Training configuration
        device: Device to train on
        results_dir: Directory to save results
        
    Returns:
        DataFrame with comparison results
    """
    all_results = []
    
    for band_config in band_configs:
        try:
            results = run_band_experiment(band_config, config, device, results_dir)
            
            # Extract key metrics
            result_summary = {
                'Configuration': band_config['name'],
                'Description': band_config['description'],
                'Num_Bands': len(band_config['bands']),
                'Bands': ', '.join([f'B{i+1:02d}' for i in band_config['bands']]),
                'Test_Accuracy': results['accuracy'],
                'Test_F1_Macro': results['f1_macro'],
                'Test_F1_Weighted': results['f1_weighted'],
                'Best_Val_Accuracy': results['best_val_acc'],
                'Best_Val_Loss': results['best_val_loss'],
                'Training_Time_Hours': results['training_time_hours'],
                'Model_Parameters': sum(p.numel() for p in results.get('model', {}).values())
            }
            
            all_results.append(result_summary)
            
        except Exception as e:
            print(f"Error in experiment {band_config['name']}: {e}")
            continue
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(all_results)
    
    # Save comparison results
    comparison_path = results_dir / 'band_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)
    
    # Save detailed results
    detailed_results = {
        'comparison': comparison_df.to_dict('records'),
        'configurations': band_configs,
        'training_config': config
    }
    
    with open(results_dir / 'detailed_comparison.json', 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    return comparison_df


def plot_comparison_results(comparison_df: pd.DataFrame, results_dir: Path):
    """
    Create comprehensive comparison plots.
    
    Args:
        comparison_df: DataFrame with comparison results
        results_dir: Directory to save plots
    """
    # Set up the plotting style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # 1. Accuracy comparison
    axes[0, 0].bar(comparison_df['Configuration'], comparison_df['Test_Accuracy'])
    axes[0, 0].set_title('Test Accuracy by Band Configuration')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(comparison_df['Test_Accuracy']):
        axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # 2. F1 Score comparison
    x = np.arange(len(comparison_df))
    width = 0.35
    
    axes[0, 1].bar(x - width/2, comparison_df['Test_F1_Macro'], width, label='F1 Macro')
    axes[0, 1].bar(x + width/2, comparison_df['Test_F1_Weighted'], width, label='F1 Weighted')
    axes[0, 1].set_title('F1 Scores by Band Configuration')
    axes[0, 1].set_ylabel('F1 Score')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(comparison_df['Configuration'], rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Training time comparison
    axes[0, 2].bar(comparison_df['Configuration'], comparison_df['Training_Time_Hours'])
    axes[0, 2].set_title('Training Time by Band Configuration')
    axes[0, 2].set_ylabel('Training Time (Hours)')
    axes[0, 2].tick_params(axis='x', rotation=45)
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. Number of bands vs performance
    axes[1, 0].scatter(comparison_df['Num_Bands'], comparison_df['Test_Accuracy'], s=100)
    axes[1, 0].set_title('Number of Bands vs Test Accuracy')
    axes[1, 0].set_xlabel('Number of Bands')
    axes[1, 0].set_ylabel('Test Accuracy')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add configuration labels to points
    for i, row in comparison_df.iterrows():
        axes[1, 0].annotate(row['Configuration'], 
                           (row['Num_Bands'], row['Test_Accuracy']),
                           xytext=(5, 5), textcoords='offset points')
    
    # 5. Validation accuracy vs test accuracy
    axes[1, 1].scatter(comparison_df['Best_Val_Accuracy'], comparison_df['Test_Accuracy'], s=100)
    axes[1, 1].set_title('Validation vs Test Accuracy')
    axes[1, 1].set_xlabel('Best Validation Accuracy')
    axes[1, 1].set_ylabel('Test Accuracy')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add diagonal line for reference
    min_val = min(comparison_df['Best_Val_Accuracy'].min(), comparison_df['Test_Accuracy'].min())
    max_val = max(comparison_df['Best_Val_Accuracy'].max(), comparison_df['Test_Accuracy'].max())
    axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='y=x')
    axes[1, 1].legend()
    
    # Add configuration labels to points
    for i, row in comparison_df.iterrows():
        axes[1, 1].annotate(row['Configuration'], 
                           (row['Best_Val_Accuracy'], row['Test_Accuracy']),
                           xytext=(5, 5), textcoords='offset points')
    
    # 6. Performance summary table
    axes[1, 2].axis('off')
    
    # Create summary table
    summary_data = comparison_df[['Configuration', 'Test_Accuracy', 'Test_F1_Macro', 'Training_Time_Hours']].copy()
    summary_data['Test_Accuracy'] = summary_data['Test_Accuracy'].round(4)
    summary_data['Test_F1_Macro'] = summary_data['Test_F1_Macro'].round(4)
    summary_data['Training_Time_Hours'] = summary_data['Training_Time_Hours'].round(2)
    
    table = axes[1, 2].table(cellText=summary_data.values,
                            colLabels=summary_data.columns,
                            cellLoc='center',
                            loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    axes[1, 2].set_title('Performance Summary')
    
    plt.tight_layout()
    plt.savefig(results_dir / 'band_comparison_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create additional detailed plots
    create_detailed_analysis_plots(comparison_df, results_dir)


def create_detailed_analysis_plots(comparison_df: pd.DataFrame, results_dir: Path):
    """
    Create additional detailed analysis plots.
    
    Args:
        comparison_df: DataFrame with comparison results
        results_dir: Directory to save plots
    """
    # 1. Performance ranking
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Sort by accuracy
    sorted_df = comparison_df.sort_values('Test_Accuracy', ascending=True)
    
    axes[0].barh(sorted_df['Configuration'], sorted_df['Test_Accuracy'])
    axes[0].set_title('Band Configurations Ranked by Test Accuracy')
    axes[0].set_xlabel('Test Accuracy')
    axes[0].grid(True, alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(sorted_df['Test_Accuracy']):
        axes[0].text(v + 0.001, i, f'{v:.3f}', va='center')
    
    # Sort by F1 macro
    sorted_df_f1 = comparison_df.sort_values('Test_F1_Macro', ascending=True)
    
    axes[1].barh(sorted_df_f1['Configuration'], sorted_df_f1['Test_F1_Macro'])
    axes[1].set_title('Band Configurations Ranked by F1 Macro')
    axes[1].set_xlabel('F1 Macro Score')
    axes[1].grid(True, alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(sorted_df_f1['Test_F1_Macro']):
        axes[1].text(v + 0.001, i, f'{v:.3f}', va='center')
    
    plt.tight_layout()
    plt.savefig(results_dir / 'performance_ranking.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Efficiency analysis (performance vs training time)
    fig, ax = plt.subplots(figsize=(10, 8))
    
    scatter = ax.scatter(comparison_df['Training_Time_Hours'], 
                        comparison_df['Test_Accuracy'],
                        s=100, alpha=0.7)
    
    ax.set_xlabel('Training Time (Hours)')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Efficiency Analysis: Performance vs Training Time')
    ax.grid(True, alpha=0.3)
    
    # Add configuration labels
    for i, row in comparison_df.iterrows():
        ax.annotate(row['Configuration'], 
                   (row['Training_Time_Hours'], row['Test_Accuracy']),
                   xytext=(5, 5), textcoords='offset points')
    
    # Add efficiency frontier line
    sorted_efficiency = comparison_df.sort_values('Training_Time_Hours')
    ax.plot(sorted_efficiency['Training_Time_Hours'], 
            sorted_efficiency['Test_Accuracy'], 
            'r--', alpha=0.5, label='Efficiency Frontier')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(results_dir / 'efficiency_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def generate_comparison_report(comparison_df: pd.DataFrame, results_dir: Path):
    """
    Generate a comprehensive comparison report.
    
    Args:
        comparison_df: DataFrame with comparison results
        results_dir: Directory to save report
    """
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("EUROSAT BAND CONFIGURATION COMPARISON REPORT")
    report_lines.append("=" * 80)
    report_lines.append("")
    
    # Summary statistics
    report_lines.append("SUMMARY STATISTICS:")
    report_lines.append("-" * 40)
    report_lines.append(f"Total configurations tested: {len(comparison_df)}")
    report_lines.append(f"Best accuracy: {comparison_df['Test_Accuracy'].max():.4f}")
    report_lines.append(f"Worst accuracy: {comparison_df['Test_Accuracy'].min():.4f}")
    report_lines.append(f"Mean accuracy: {comparison_df['Test_Accuracy'].mean():.4f}")
    report_lines.append(f"Std accuracy: {comparison_df['Test_Accuracy'].std():.4f}")
    report_lines.append("")
    
    # Best performing configuration
    best_config = comparison_df.loc[comparison_df['Test_Accuracy'].idxmax()]
    report_lines.append("BEST PERFORMING CONFIGURATION:")
    report_lines.append("-" * 40)
    report_lines.append(f"Configuration: {best_config['Configuration']}")
    report_lines.append(f"Description: {best_config['Description']}")
    report_lines.append(f"Number of bands: {best_config['Num_Bands']}")
    report_lines.append(f"Bands: {best_config['Bands']}")
    report_lines.append(f"Test Accuracy: {best_config['Test_Accuracy']:.4f}")
    report_lines.append(f"Test F1 Macro: {best_config['Test_F1_Macro']:.4f}")
    report_lines.append(f"Training Time: {best_config['Training_Time_Hours']:.2f} hours")
    report_lines.append("")
    
    # Detailed results table
    report_lines.append("DETAILED RESULTS:")
    report_lines.append("-" * 40)
    report_lines.append(comparison_df.to_string(index=False))
    report_lines.append("")
    
    # Performance analysis
    report_lines.append("PERFORMANCE ANALYSIS:")
    report_lines.append("-" * 40)
    
    # Accuracy vs number of bands
    correlation = comparison_df['Num_Bands'].corr(comparison_df['Test_Accuracy'])
    report_lines.append(f"Correlation between number of bands and accuracy: {correlation:.4f}")
    
    # Training time vs number of bands
    time_correlation = comparison_df['Num_Bands'].corr(comparison_df['Training_Time_Hours'])
    report_lines.append(f"Correlation between number of bands and training time: {time_correlation:.4f}")
    
    # Efficiency analysis
    efficiency = comparison_df['Test_Accuracy'] / comparison_df['Training_Time_Hours']
    best_efficiency = comparison_df.loc[efficiency.idxmax()]
    report_lines.append(f"Most efficient configuration (accuracy/time): {best_efficiency['Configuration']}")
    report_lines.append(f"Efficiency score: {efficiency.max():.4f}")
    report_lines.append("")
    
    # Recommendations
    report_lines.append("RECOMMENDATIONS:")
    report_lines.append("-" * 40)
    
    if correlation > 0.5:
        report_lines.append("✓ More bands generally lead to better performance")
    elif correlation < -0.5:
        report_lines.append("✓ Fewer bands may be more effective")
    else:
        report_lines.append("✓ Band count has limited impact on performance")
    
    if time_correlation > 0.3:
        report_lines.append("✓ More bands require more training time")
    
    report_lines.append(f"✓ Best overall performance: {best_config['Configuration']}")
    report_lines.append(f"✓ Most efficient: {best_efficiency['Configuration']}")
    
    # Save report
    report_path = results_dir / 'comparison_report.txt'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"Comparison report saved to: {report_path}")
    
    # Print summary to console
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    print(f"Best Configuration: {best_config['Configuration']} ({best_config['Test_Accuracy']:.4f})")
    print(f"Most Efficient: {best_efficiency['Configuration']}")
    print(f"Total Configurations: {len(comparison_df)}")
    print("=" * 80)


def main():
    """Main function to run band comparison experiments."""
    print("=== EuroSAT Band Configuration Comparison ===")
    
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
    
    # Ask user which configurations to test
    print("\nAvailable band configurations:")
    for i, config in enumerate(band_configs):
        print(f"{i+1}. {config['name']}: {config['description']}")
    print("6. All configurations")
    
    choice = input("\nEnter choice (1-6, default=6): ").strip()
    if not choice:
        choice = "6"
    
    try:
        choice_num = int(choice)
        if choice_num == 6:
            selected_configs = band_configs
        elif 1 <= choice_num <= 5:
            selected_configs = [band_configs[choice_num - 1]]
        else:
            print("Invalid choice, using all configurations")
            selected_configs = band_configs
    except ValueError:
        print("Invalid choice, using all configurations")
        selected_configs = band_configs
    
    print(f"\nSelected {len(selected_configs)} configuration(s) to test")
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name}")
        print(f"GPU Memory: {gpu_memory:.1f} GB")
    
    # Create training configuration
    config = create_a100_training_config()
    
    # Adjust configuration for comparison experiments
    config['epochs'] = 50  # Reduce epochs for faster comparison
    config['patience'] = 15  # Reduce patience for faster comparison
    
    # Create results directory
    results_dir = Path('results') / 'band_comparison'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nResults will be saved to: {results_dir}")
    
    # Run comparison experiments
    print(f"\nStarting comparison of {len(selected_configs)} band configurations...")
    comparison_df = compare_band_configurations(selected_configs, config, device, results_dir)
    
    # Generate analysis and plots
    print("\nGenerating analysis and plots...")
    plot_comparison_results(comparison_df, results_dir)
    generate_comparison_report(comparison_df, results_dir)
    
    print(f"\nComparison completed!")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main() 