# %% [markdown]
# # OSCD Band Importance Analysis Runner
# 
# This script runs comprehensive band importance analysis on the trained OSCD model.
# It will perform:
# - Permutation importance analysis
# - Ablation studies
# - Statistical analysis
# - Generate visualizations and reports
# 
# Note: This uses the same band importance framework as EuroSAT but adapted for
# change detection with image pairs (before/after).

# %%
import os
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from band_importance_oscd import analyze_oscd_band_importance

# %%
def main():
    """Run band importance analysis for OSCD."""
    
    # Configuration
    model_path = "./checkpoints/oscd_a100/best_checkpoint.pth"
    data_dir = "./oscd_npz"
    save_dir = "results/oscd_band_importance"
    n_repeats = 10  # Number of repeats for permutation importance
    
    print("=" * 60)
    print("OSCD BAND IMPORTANCE ANALYSIS")
    print("=" * 60)
    print(f"Model path: {model_path}")
    print(f"Data directory: {data_dir}")
    print(f"Save directory: {save_dir}")
    print(f"Permutation repeats: {n_repeats}")
    print()
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"ERROR: Model checkpoint not found at {model_path}")
        print("Please ensure you have trained the OSCD model first using train_oscd_a100.py")
        return
    
    # Check if data exists
    if not os.path.exists(data_dir):
        print(f"ERROR: Data directory not found at {data_dir}")
        print("Please ensure OSCD data is preprocessed.")
        return
    
    try:
        # Run the analysis
        print("Starting OSCD band importance analysis...")
        print("Note: This analysis will use the same framework as EuroSAT but adapted for change detection.")
        print("The model will process image pairs (before/after) for change detection.")
        print()
        
        results = analyze_oscd_band_importance(
            model_path=model_path,
            data_dir=data_dir,
            save_dir=save_dir,
            n_repeats=n_repeats
        )
        
        print("\n" + "=" * 60)
        print("OSCD ANALYSIS COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"Results saved to: {save_dir}")
        print("\nKey findings for Change Detection:")
        
        # Display top bands from permutation importance
        if 'permutation_results' in results:
            top_bands = results['permutation_results']['sorted_bands'][:5]
            print("\nTop 5 bands by permutation importance (Change Detection):")
            for i, (band, stats) in enumerate(top_bands):
                print(f"  {i+1}. {band}: {stats['mean']:.4f} ± {stats['std']:.4f}")
        
        # Display top bands from ablation study
        if 'ablation_results' in results:
            top_ablation = results['ablation_results']['sorted_ablation'][:5]
            print("\nTop 5 bands by ablation study (Change Detection):")
            for i, (band, stats) in enumerate(top_ablation):
                print(f"  {i+1}. {band}: {stats['performance_drop']:.4f} ({stats['relative_drop']:.2%})")
        
        print(f"\nVisualization saved to: {save_dir}/band_importance_analysis.png")
        
        # Additional insights for change detection
        print("\n" + "-" * 40)
        print("CHANGE DETECTION INSIGHTS:")
        print("-" * 40)
        print("• This analysis shows which spectral bands are most important")
        print("  for detecting changes between image pairs")
        print("• Bands with high importance are critical for distinguishing")
        print("  changed vs. unchanged areas")
        print("• Results can inform band selection for change detection tasks")
        print("• Compare with EuroSAT results to see if different bands")
        print("  are important for classification vs. change detection")
        
    except Exception as e:
        print(f"ERROR during OSCD analysis: {e}")
        import traceback
        traceback.print_exc()

# %%
if __name__ == "__main__":
    main() 