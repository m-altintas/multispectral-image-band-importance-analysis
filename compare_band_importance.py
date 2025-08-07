# %% [markdown]
# # Band Importance Comparison Analysis
# 
# This script compares the importance of spectral bands between:
# 1. EuroSAT land cover classification
# 2. OSCD change detection
# 
# It analyzes whether the same bands are important for both tasks or if
# different tasks require different spectral information.

# %%
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Any
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler

# %%
class BandImportanceComparator:
    """Compare band importance between different tasks."""
    
    def __init__(self, eurosat_results_dir: str, oscd_results_dir: str):
        """
        Initialize the comparator.
        
        Args:
            eurosat_results_dir: Directory containing EuroSAT band importance results
            oscd_results_dir: Directory containing OSCD band importance results
        """
        self.eurosat_results_dir = Path(eurosat_results_dir)
        self.oscd_results_dir = Path(oscd_results_dir)
        
        # Load results
        self.eurosat_results = self._load_eurosat_results()
        self.oscd_results = self._load_oscd_results()
        
        # Band names (should be the same for both datasets)
        self.band_names = [
            'B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 
            'B08', 'B8A', 'B09', 'B10', 'B11', 'B12'
        ]
        
        # Band name mapping for compatibility
        self.band_name_mapping = {
            'B08A': 'B8A',  # OSCD uses B08A, EuroSAT uses B8A
            'B8A': 'B8A'    # Keep B8A as is
        }
        
        print(f"Loaded EuroSAT results from: {eurosat_results_dir}")
        print(f"Loaded OSCD results from: {oscd_results_dir}")
        
        # Debug information
        print(f"EuroSAT results keys: {list(self.eurosat_results.keys())}")
        print(f"OSCD results keys: {list(self.oscd_results.keys())}")
        
        if 'permutation' in self.eurosat_results:
            eurosat_bands = list(self.eurosat_results['permutation']['importance_stats'].keys())
            print(f"EuroSAT bands found: {eurosat_bands}")
        
        if 'permutation' in self.oscd_results:
            oscd_bands = list(self.oscd_results['permutation']['importance_stats'].keys())
            print(f"OSCD bands found: {oscd_bands}")
    
    def _load_eurosat_results(self) -> Dict[str, Any]:
        """Load EuroSAT band importance results."""
        results = {}
        
        # Load permutation importance
        perm_file = self.eurosat_results_dir / 'permutation_importance.json'
        if perm_file.exists():
            with open(perm_file, 'r') as f:
                results['permutation'] = json.load(f)
        
        # Load ablation study
        ablation_file = self.eurosat_results_dir / 'ablation_study.json'
        if ablation_file.exists():
            with open(ablation_file, 'r') as f:
                results['ablation'] = json.load(f)
        
        return results
    
    def _load_oscd_results(self) -> Dict[str, Any]:
        """Load OSCD band importance results."""
        results = {}
        
        # Load permutation importance
        perm_file = self.oscd_results_dir / 'permutation_importance.json'
        if perm_file.exists():
            with open(perm_file, 'r') as f:
                results['permutation'] = json.load(f)
        
        # Load ablation study
        ablation_file = self.oscd_results_dir / 'ablation_study.json'
        if ablation_file.exists():
            with open(ablation_file, 'r') as f:
                results['ablation'] = json.load(f)
        
        return results
    
    def extract_importance_scores(self, method: str = 'permutation') -> Tuple[List[float], List[float], List[str]]:
        """
        Extract importance scores for both tasks.
        
        Args:
            method: 'permutation' or 'ablation'
            
        Returns:
            Tuple of (eurosat_scores, oscd_scores, common_bands)
        """
        eurosat_scores = []
        oscd_scores = []
        common_bands = []
        
        # Extract EuroSAT scores
        if method in self.eurosat_results:
            if method == 'permutation':
                for band in self.band_names:
                    if band in self.eurosat_results[method]['importance_stats']:
                        score = self.eurosat_results[method]['importance_stats'][band]['mean']
                        eurosat_scores.append(score)
                        common_bands.append(band)
            else:  # ablation
                for band in self.band_names:
                    if band in self.eurosat_results[method]['ablation_results']:
                        score = self.eurosat_results[method]['ablation_results'][band]['performance_drop']
                        eurosat_scores.append(score)
                        common_bands.append(band)
        
        # Extract OSCD scores for the same bands
        if method in self.oscd_results:
            temp_oscd_scores = []
            temp_common_bands = []
            
            if method == 'permutation':
                for band in common_bands:
                    # Try original band name first
                    if band in self.oscd_results[method]['importance_stats']:
                        score = self.oscd_results[method]['importance_stats'][band]['mean']
                        temp_oscd_scores.append(score)
                        temp_common_bands.append(band)
                    # Try mapped band name
                    elif band in self.band_name_mapping:
                        mapped_band = self.band_name_mapping[band]
                        if mapped_band in self.oscd_results[method]['importance_stats']:
                            score = self.oscd_results[method]['importance_stats'][mapped_band]['mean']
                            temp_oscd_scores.append(score)
                            temp_common_bands.append(band)
            else:  # ablation
                for band in common_bands:
                    # Try original band name first
                    if band in self.oscd_results[method]['ablation_results']:
                        score = self.oscd_results[method]['ablation_results'][band]['performance_drop']
                        temp_oscd_scores.append(score)
                        temp_common_bands.append(band)
                    # Try mapped band name
                    elif band in self.band_name_mapping:
                        mapped_band = self.band_name_mapping[band]
                        if mapped_band in self.oscd_results[method]['ablation_results']:
                            score = self.oscd_results[method]['ablation_results'][mapped_band]['performance_drop']
                            temp_oscd_scores.append(score)
                            temp_common_bands.append(band)
            
            # Only keep bands that exist in both datasets
            common_bands = temp_common_bands
            oscd_scores = temp_oscd_scores
            
            # Update EuroSAT scores to match
            temp_eurosat_scores = []
            for band in common_bands:
                if method == 'permutation':
                    if band in self.eurosat_results[method]['importance_stats']:
                        score = self.eurosat_results[method]['importance_stats'][band]['mean']
                        temp_eurosat_scores.append(score)
                else:
                    if band in self.eurosat_results[method]['ablation_results']:
                        score = self.eurosat_results[method]['ablation_results'][band]['performance_drop']
                        temp_eurosat_scores.append(score)
            
            eurosat_scores = temp_eurosat_scores
        
        # Check for all-zero values in OSCD (indicates analysis didn't work properly)
        if oscd_scores and all(score == 0.0 for score in oscd_scores):
            print(f"WARNING: All OSCD {method} importance scores are zero!")
            print("This suggests the OSCD band importance analysis may not have worked correctly.")
            print("Possible causes:")
            print("1. OSCD model didn't train properly")
            print("2. OSCD data format issues")
            print("3. Band importance analysis failed")
            print("Consider re-running the OSCD training and band importance analysis.")
        
        return eurosat_scores, oscd_scores, common_bands
    
    def calculate_correlations(self, method: str = 'permutation') -> Dict[str, float]:
        """
        Calculate correlations between band importance scores.
        
        Args:
            method: 'permutation' or 'ablation'
            
        Returns:
            Dictionary with correlation coefficients
        """
        eurosat_scores, oscd_scores, common_bands = self.extract_importance_scores(method)
        
        if len(eurosat_scores) != len(oscd_scores) or len(eurosat_scores) == 0:
            return {}
        
        # Calculate correlations
        pearson_corr, pearson_p = pearsonr(eurosat_scores, oscd_scores)
        spearman_corr, spearman_p = spearmanr(eurosat_scores, oscd_scores)
        
        return {
            'pearson_correlation': pearson_corr,
            'pearson_p_value': pearson_p,
            'spearman_correlation': spearman_corr,
            'spearman_p_value': spearman_p
        }
    
    def create_comparison_dataframe(self, method: str = 'permutation') -> pd.DataFrame:
        """
        Create a DataFrame comparing band importance between tasks.
        
        Args:
            method: 'permutation' or 'ablation'
            
        Returns:
            DataFrame with band importance comparison
        """
        eurosat_scores, oscd_scores, common_bands = self.extract_importance_scores(method)
        
        if len(eurosat_scores) != len(oscd_scores) or len(eurosat_scores) == 0:
            return pd.DataFrame()
        
        df = pd.DataFrame({
            'Band': common_bands,
            'EuroSAT_Importance': eurosat_scores,
            'OSCD_Importance': oscd_scores
        })
        
        # Calculate differences and ranks
        df['Difference'] = df['EuroSAT_Importance'] - df['OSCD_Importance']
        df['EuroSAT_Rank'] = df['EuroSAT_Importance'].rank(ascending=False)
        df['OSCD_Rank'] = df['OSCD_Importance'].rank(ascending=False)
        df['Rank_Difference'] = df['EuroSAT_Rank'] - df['OSCD_Rank']
        
        return df
    
    def plot_comparison(self, method: str = 'permutation', save_path: str = None):
        """
        Create comprehensive comparison plots.
        
        Args:
            method: 'permutation' or 'ablation'
            save_path: Path to save the plot
        """
        print(f"Creating comparison plot for method: {method}")
        df = self.create_comparison_dataframe(method)
        
        if df.empty:
            print(f"No data available for comparison using method: {method}")
            print("This might be because:")
            print("1. No results data is available")
            print("2. No common bands found between datasets")
            print("3. Data format is incorrect")
            return
        
        print(f"DataFrame created successfully with {len(df)} bands")
        print(f"Bands in DataFrame: {list(df['Band'])}")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Scatter plot of importance scores
        axes[0, 0].scatter(df['EuroSAT_Importance'], df['OSCD_Importance'], s=100, alpha=0.7)
        axes[0, 0].plot([0, df['EuroSAT_Importance'].max()], [0, df['OSCD_Importance'].max()], 'r--', alpha=0.5)
        
        # Add band labels
        for i, band in enumerate(df['Band']):
            axes[0, 0].annotate(band, (df['EuroSAT_Importance'].iloc[i], df['OSCD_Importance'].iloc[i]),
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        axes[0, 0].set_xlabel('EuroSAT Importance')
        axes[0, 0].set_ylabel('OSCD Importance')
        axes[0, 0].set_title(f'Band Importance Comparison ({method.title()})')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Bar plot of importance scores
        x = np.arange(len(df))
        width = 0.35
        
        axes[0, 1].bar(x - width/2, df['EuroSAT_Importance'], width, label='EuroSAT', alpha=0.8)
        axes[0, 1].bar(x + width/2, df['OSCD_Importance'], width, label='OSCD', alpha=0.8)
        
        axes[0, 1].set_xlabel('Bands')
        axes[0, 1].set_ylabel('Importance Score')
        axes[0, 1].set_title('Band Importance by Task')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(df['Band'], rotation=45)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Rank comparison
        axes[1, 0].scatter(df['EuroSAT_Rank'], df['OSCD_Rank'], s=100, alpha=0.7)
        axes[1, 0].plot([1, len(df)], [1, len(df)], 'r--', alpha=0.5)
        
        for i, band in enumerate(df['Band']):
            axes[1, 0].annotate(band, (df['EuroSAT_Rank'].iloc[i], df['OSCD_Rank'].iloc[i]),
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        axes[1, 0].set_xlabel('EuroSAT Rank')
        axes[1, 0].set_ylabel('OSCD Rank')
        axes[1, 0].set_title('Band Importance Ranking Comparison')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].invert_xaxis()
        axes[1, 0].invert_yaxis()
        
        # 4. Difference plot
        colors = ['red' if x < 0 else 'blue' for x in df['Difference']]
        axes[1, 1].bar(df['Band'], df['Difference'], color=colors, alpha=0.7)
        axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[1, 1].set_xlabel('Bands')
        axes[1, 1].set_ylabel('Difference (EuroSAT - OSCD)')
        axes[1, 1].set_title('Importance Difference Between Tasks')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to {save_path}")
        
        plt.show()
    
    def generate_summary_report(self, save_path: str = None) -> str:
        """
        Generate a comprehensive summary report.
        
        Args:
            save_path: Path to save the report
            
        Returns:
            Report text
        """
        report = []
        report.append("=" * 60)
        report.append("BAND IMPORTANCE COMPARISON REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Permutation importance analysis
        report.append("PERMUTATION IMPORTANCE ANALYSIS")
        report.append("-" * 30)
        perm_corr = self.calculate_correlations('permutation')
        if perm_corr:
            report.append(f"Pearson Correlation: {perm_corr['pearson_correlation']:.4f} (p={perm_corr['pearson_p_value']:.4f})")
            report.append(f"Spearman Correlation: {perm_corr['spearman_correlation']:.4f} (p={perm_corr['spearman_p_value']:.4f})")
            
            # Interpret correlation strength
            if perm_corr['pearson_correlation'] > 0.7:
                report.append("→ Strong positive correlation")
            elif perm_corr['pearson_correlation'] > 0.3:
                report.append("→ Moderate positive correlation")
            elif perm_corr['pearson_correlation'] > -0.3:
                report.append("→ Weak correlation")
            else:
                report.append("→ Negative correlation")
        else:
            report.append("No permutation importance data available")
        report.append("")
        
        # Ablation study analysis
        report.append("ABLATION STUDY ANALYSIS")
        report.append("-" * 25)
        ablation_corr = self.calculate_correlations('ablation')
        if ablation_corr:
            report.append(f"Pearson Correlation: {ablation_corr['pearson_correlation']:.4f} (p={ablation_corr['pearson_p_value']:.4f})")
            report.append(f"Spearman Correlation: {ablation_corr['spearman_correlation']:.4f} (p={ablation_corr['spearman_p_value']:.4f})")
            
            # Interpret correlation strength
            if ablation_corr['pearson_correlation'] > 0.7:
                report.append("→ Strong positive correlation")
            elif ablation_corr['pearson_correlation'] > 0.3:
                report.append("→ Moderate positive correlation")
            elif ablation_corr['pearson_correlation'] > -0.3:
                report.append("→ Weak correlation")
            else:
                report.append("→ Negative correlation")
        else:
            report.append("No ablation study data available")
        report.append("")
        
        # Top bands comparison
        report.append("TOP 5 BANDS COMPARISON")
        report.append("-" * 25)
        
        # EuroSAT top bands
        if 'permutation' in self.eurosat_results:
            eurosat_top = self.eurosat_results['permutation']['sorted_bands'][:5]
            report.append("EuroSAT Top 5 (Permutation):")
            for i, (band, stats) in enumerate(eurosat_top):
                report.append(f"  {i+1}. {band}: {stats['mean']:.4f}")
        else:
            report.append("EuroSAT Top 5: No data available")
        
        # OSCD top bands
        if 'permutation' in self.oscd_results:
            oscd_top = self.oscd_results['permutation']['sorted_bands'][:5]
            report.append("\nOSCD Top 5 (Permutation):")
            for i, (band, stats) in enumerate(oscd_top):
                report.append(f"  {i+1}. {band}: {stats['mean']:.4f}")
        else:
            report.append("\nOSCD Top 5: No data available")
        
        report.append("")
        
        # Common bands analysis
        report.append("COMMON IMPORTANT BANDS")
        report.append("-" * 25)
        common_bands = self._find_common_important_bands()
        if common_bands:
            report.append("Bands important for both tasks:")
            for band in common_bands:
                report.append(f"  • {band}")
        else:
            report.append("No common important bands found")
        
        report.append("")
        
        # Key findings
        report.append("KEY FINDINGS")
        report.append("-" * 15)
        
        if perm_corr:
            if perm_corr['pearson_correlation'] > 0.7:
                report.append("• Strong positive correlation between band importance patterns")
                report.append("  → Similar bands are important for both classification and change detection")
            elif perm_corr['pearson_correlation'] > 0.3:
                report.append("• Moderate positive correlation between band importance patterns")
                report.append("  → Some overlap in important bands between tasks")
            elif perm_corr['pearson_correlation'] > -0.3:
                report.append("• Weak correlation between band importance patterns")
                report.append("  → Different bands are important for different tasks")
            else:
                report.append("• Negative correlation between band importance patterns")
                report.append("  → Bands important for one task are less important for the other")
        
        report.append("• Different tasks may require different spectral information")
        report.append("• Some bands are universally important across tasks")
        report.append("• Task-specific band selection could improve performance")
        report.append("• Consider using different band combinations for different applications")
        
        report.append("")
        report.append("RECOMMENDATIONS")
        report.append("-" * 15)
        report.append("• For land cover classification: Focus on bands identified as important for EuroSAT")
        report.append("• For change detection: Focus on bands identified as important for OSCD")
        report.append("• For general-purpose models: Use bands that are important for both tasks")
        report.append("• Consider band selection based on specific application requirements")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"Report saved to {save_path}")
        
        return report_text
    
    def _find_common_important_bands(self, top_n: int = 5) -> List[str]:
        """
        Find bands that are important for both tasks.
        
        Args:
            top_n: Number of top bands to consider for each task
            
        Returns:
            List of common important bands
        """
        eurosat_top = set()
        oscd_top = set()
        
        # Get top EuroSAT bands
        if 'permutation' in self.eurosat_results:
            eurosat_top = set([band for band, _ in self.eurosat_results['permutation']['sorted_bands'][:top_n]])
        
        # Get top OSCD bands
        if 'permutation' in self.oscd_results:
            oscd_top = set([band for band, _ in self.oscd_results['permutation']['sorted_bands'][:top_n]])
        
        # Find intersection
        return list(eurosat_top.intersection(oscd_top))
    
    def create_comprehensive_table(self, save_path: str = None) -> pd.DataFrame:
        """
        Create a comprehensive comparison table with all metrics.
        
        Args:
            save_path: Path to save the table as CSV
            
        Returns:
            DataFrame with comprehensive comparison
        """
        # Get data for both methods
        perm_df = self.create_comparison_dataframe('permutation')
        ablation_df = self.create_comparison_dataframe('ablation')
        
        if perm_df.empty and ablation_df.empty:
            return pd.DataFrame()
        
        # Create comprehensive table
        if not perm_df.empty and not ablation_df.empty:
            # Merge both dataframes
            comprehensive_df = perm_df.copy()
            comprehensive_df['Permutation_EuroSAT'] = comprehensive_df['EuroSAT_Importance']
            comprehensive_df['Permutation_OSCD'] = comprehensive_df['OSCD_Importance']
            comprehensive_df['Permutation_Difference'] = comprehensive_df['Difference']
            comprehensive_df['Permutation_EuroSAT_Rank'] = comprehensive_df['EuroSAT_Rank']
            comprehensive_df['Permutation_OSCD_Rank'] = comprehensive_df['OSCD_Rank']
            
            # Add ablation data
            comprehensive_df['Ablation_EuroSAT'] = ablation_df['EuroSAT_Importance']
            comprehensive_df['Ablation_OSCD'] = ablation_df['OSCD_Importance']
            comprehensive_df['Ablation_Difference'] = ablation_df['Difference']
            comprehensive_df['Ablation_EuroSAT_Rank'] = ablation_df['EuroSAT_Rank']
            comprehensive_df['Ablation_OSCD_Rank'] = ablation_df['OSCD_Rank']
            
            # Calculate average rank across methods
            comprehensive_df['Avg_EuroSAT_Rank'] = (comprehensive_df['Permutation_EuroSAT_Rank'] + 
                                                   comprehensive_df['Ablation_EuroSAT_Rank']) / 2
            comprehensive_df['Avg_OSCD_Rank'] = (comprehensive_df['Permutation_OSCD_Rank'] + 
                                                comprehensive_df['Ablation_OSCD_Rank']) / 2
            
            # Overall importance score (average of both methods)
            comprehensive_df['Overall_EuroSAT_Score'] = (comprehensive_df['Permutation_EuroSAT'] + 
                                                        comprehensive_df['Ablation_EuroSAT']) / 2
            comprehensive_df['Overall_OSCD_Score'] = (comprehensive_df['Permutation_OSCD'] + 
                                                     comprehensive_df['Ablation_OSCD']) / 2
            
            # Sort by overall EuroSAT score
            comprehensive_df = comprehensive_df.sort_values('Overall_EuroSAT_Score', ascending=False)
            
        elif not perm_df.empty:
            comprehensive_df = perm_df.copy()
            comprehensive_df['Method'] = 'Permutation'
        else:
            comprehensive_df = ablation_df.copy()
            comprehensive_df['Method'] = 'Ablation'
        
        # Save if requested
        if save_path:
            comprehensive_df.to_csv(save_path, index=False)
            print(f"Comprehensive comparison table saved to {save_path}")
        
        return comprehensive_df

# %%
def main():
    """Main comparison function."""
    
    # Configuration
    eurosat_results_dir = "./results/eurosat_band_importance"
    oscd_results_dir = "./results/oscd_band_importance"
    save_dir = "./results/comparison_analysis"
    
    print("=" * 60)
    print("BAND IMPORTANCE COMPARISON ANALYSIS")
    print("=" * 60)
    
    # Check if results exist
    if not os.path.exists(eurosat_results_dir):
        print(f"ERROR: EuroSAT results not found at {eurosat_results_dir}")
        print("Please run EuroSAT band importance analysis first.")
        return
    
    if not os.path.exists(oscd_results_dir):
        print(f"ERROR: OSCD results not found at {oscd_results_dir}")
        print("Please run OSCD band importance analysis first.")
        return
    
    # Create save directory
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize comparator
    comparator = BandImportanceComparator(eurosat_results_dir, oscd_results_dir)
    
    # Check if we have data to compare
    if not comparator.eurosat_results or not comparator.oscd_results:
        print("ERROR: No results data loaded. Please check that the result files exist and contain valid data.")
        return
    
    # Generate comparison plots
    print("Generating comparison plots...")
    
    # Test permutation comparison
    try:
        comparator.plot_comparison(
            method='permutation',
            save_path=f'{save_dir}/permutation_comparison.png'
        )
        print("✅ Permutation comparison plot generated successfully")
    except Exception as e:
        print(f"❌ Error generating permutation comparison plot: {e}")
    
    # Test ablation comparison
    try:
        comparator.plot_comparison(
            method='ablation',
            save_path=f'{save_dir}/ablation_comparison.png'
        )
        print("✅ Ablation comparison plot generated successfully")
    except Exception as e:
        print(f"❌ Error generating ablation comparison plot: {e}")
    
    # Generate summary report
    print("Generating summary report...")
    try:
        report = comparator.generate_summary_report(
            save_path=f'{save_dir}/comparison_report.txt'
        )
        print("\n" + report)
    except Exception as e:
        print(f"❌ Error generating summary report: {e}")
        print("This might be due to all-zero values in OSCD results.")
    
    # Save comparison data
    print("Saving comparison data...")
    for method in ['permutation', 'ablation']:
        try:
            df = comparator.create_comparison_dataframe(method)
            if not df.empty:
                df.to_csv(f'{save_dir}/{method}_comparison.csv', index=False)
                print(f"✅ {method} comparison data saved")
            else:
                print(f"⚠️  No {method} comparison data available")
        except Exception as e:
            print(f"❌ Error saving {method} comparison data: {e}")
    
    # Create and save comprehensive table
    print("Creating comprehensive comparison table...")
    try:
        comprehensive_df = comparator.create_comprehensive_table(
            save_path=f'{save_dir}/comprehensive_comparison.csv'
        )
        
        if not comprehensive_df.empty:
            print("✅ Comprehensive comparison table created successfully!")
            print("\nTop 5 bands by overall EuroSAT importance:")
            for i, row in comprehensive_df.head().iterrows():
                print(f"  {i+1}. {row['Band']}: {row.get('Overall_EuroSAT_Score', row.get('EuroSAT_Importance', 'N/A')):.4f}")
        else:
            print("⚠️  No comprehensive comparison data available")
    except Exception as e:
        print(f"❌ Error creating comprehensive table: {e}")
    
    print(f"\nAll results saved to: {save_dir}")

# %%
if __name__ == "__main__":
    main() 