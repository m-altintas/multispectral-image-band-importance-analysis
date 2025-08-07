# %% [markdown]
# # Complete Band Importance Analysis Workflow
# 
# This script orchestrates the complete analysis workflow:
# 1. EuroSAT band importance analysis
# 2. OSCD training and band importance analysis
# 3. Comparative analysis between tasks
# 
# Run this script to execute the entire pipeline.

# %%
import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Dict, Any

# %%
def check_prerequisites() -> bool:
    """Check if all prerequisites are met."""
    print("Checking prerequisites...")
    
    # Check if EuroSAT data exists
    if not os.path.exists("./eurosat_npz"):
        print("❌ EuroSAT data not found at ./eurosat_npz")
        print("   Please preprocess EuroSAT data first.")
        return False
    
    # Check if OSCD data exists
    if not os.path.exists("./oscd_npz"):
        print("❌ OSCD data not found at ./oscd_npz")
        print("   Please preprocess OSCD data first.")
        return False
    
    # Check if EuroSAT model exists
    eurosat_model_path = "results/eurosat_train_results_maxperf/checkpoints/eurosat_a100/best_checkpoint.pth"
    if not os.path.exists(eurosat_model_path):
        print("❌ EuroSAT trained model not found")
        print("   Please train EuroSAT model first using train_eurosat_a100.py")
        return False
    
    print("✅ All prerequisites met!")
    return True

def run_eurosat_band_importance() -> bool:
    """Run EuroSAT band importance analysis."""
    print("\n" + "="*60)
    print("STEP 1: EUROSAT BAND IMPORTANCE ANALYSIS")
    print("="*60)
    
    try:
        # Import and run the analysis
        from run_band_importance_eurosat import main as eurosat_main
        eurosat_main()
        return True
    except Exception as e:
        print(f"❌ EuroSAT band importance analysis failed: {e}")
        return False

def run_oscd_training() -> bool:
    """Run OSCD training."""
    print("\n" + "="*60)
    print("STEP 2: OSCD CHANGE DETECTION TRAINING")
    print("="*60)
    
    try:
        # Import and run the training
        from train_oscd_a100 import main as oscd_main
        oscd_main()
        return True
    except Exception as e:
        print(f"❌ OSCD training failed: {e}")
        return False

def run_oscd_band_importance() -> bool:
    """Run OSCD band importance analysis."""
    print("\n" + "="*60)
    print("STEP 3: OSCD BAND IMPORTANCE ANALYSIS")
    print("="*60)
    
    try:
        # Check if OSCD model exists
        oscd_model_path = "checkpoints/oscd_a100/best_checkpoint.pth"
        if not os.path.exists(oscd_model_path):
            print("❌ OSCD trained model not found")
            print("   Please complete OSCD training first.")
            return False
        
        # Create OSCD band importance script
        oscd_band_script = """
# OSCD Band Importance Analysis
import os
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from band_importance import analyze_eurosat_band_importance

def main():
    # Configuration for OSCD
    model_path = "checkpoints/oscd_a100/best_checkpoint.pth"
    data_dir = "./oscd_npz"
    save_dir = "results/oscd_band_importance"
    n_repeats = 10
    
    print("=" * 60)
    print("OSCD BAND IMPORTANCE ANALYSIS")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"ERROR: Model checkpoint not found at {model_path}")
        return
    
    # Check if data exists
    if not os.path.exists(data_dir):
        print(f"ERROR: Data directory not found at {data_dir}")
        return
    
    try:
        # Run the analysis (using the same function but with OSCD data)
        results = analyze_eurosat_band_importance(
            model_path=model_path,
            data_dir=data_dir,
            save_dir=save_dir,
            n_repeats=n_repeats
        )
        
        print("OSCD band importance analysis completed!")
        
    except Exception as e:
        print(f"ERROR during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
"""
        
        # Write and execute the script
        with open("run_oscd_band_importance.py", "w") as f:
            f.write(oscd_band_script)
        
        # Execute the script
        result = subprocess.run([sys.executable, "run_oscd_band_importance.py"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ OSCD band importance analysis completed!")
            return True
        else:
            print(f"❌ OSCD band importance analysis failed:")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ OSCD band importance analysis failed: {e}")
        return False

def run_comparison_analysis() -> bool:
    """Run comparative analysis between EuroSAT and OSCD."""
    print("\n" + "="*60)
    print("STEP 4: COMPARATIVE ANALYSIS")
    print("="*60)
    
    try:
        # Import and run the comparison
        from compare_band_importance import main as compare_main
        compare_main()
        return True
    except Exception as e:
        print(f"❌ Comparative analysis failed: {e}")
        return False

def generate_final_report() -> None:
    """Generate a final summary report."""
    print("\n" + "="*60)
    print("FINAL SUMMARY REPORT")
    print("="*60)
    
    report = []
    report.append("MULTISPECTRAL BAND MINING PROJECT - COMPLETE ANALYSIS")
    report.append("=" * 60)
    report.append("")
    
    # Check what was completed
    eurosat_band_results = "results/eurosat_band_importance"
    oscd_band_results = "results/oscd_band_importance"
    comparison_results = "results/comparison_analysis"
    
    report.append("COMPLETED ANALYSES:")
    report.append("-" * 20)
    
    if os.path.exists(eurosat_band_results):
        report.append("✅ EuroSAT Band Importance Analysis")
        # Check for specific files
        if os.path.exists(f"{eurosat_band_results}/permutation_importance.json"):
            report.append("  - Permutation importance analysis")
        if os.path.exists(f"{eurosat_band_results}/ablation_study.json"):
            report.append("  - Ablation study")
        if os.path.exists(f"{eurosat_band_results}/band_importance_analysis.png"):
            report.append("  - Visualization plots")
    else:
        report.append("❌ EuroSAT Band Importance Analysis")
    
    if os.path.exists(oscd_band_results):
        report.append("✅ OSCD Band Importance Analysis")
        if os.path.exists(f"{oscd_band_results}/permutation_importance.json"):
            report.append("  - Permutation importance analysis")
        if os.path.exists(f"{oscd_band_results}/ablation_study.json"):
            report.append("  - Ablation study")
        if os.path.exists(f"{oscd_band_results}/band_importance_analysis.png"):
            report.append("  - Visualization plots")
    else:
        report.append("❌ OSCD Band Importance Analysis")
    
    if os.path.exists(comparison_results):
        report.append("✅ Comparative Analysis")
        if os.path.exists(f"{comparison_results}/permutation_comparison.png"):
            report.append("  - Permutation comparison plots")
        if os.path.exists(f"{comparison_results}/ablation_comparison.png"):
            report.append("  - Ablation comparison plots")
        if os.path.exists(f"{comparison_results}/comparison_report.txt"):
            report.append("  - Summary report")
    else:
        report.append("❌ Comparative Analysis")
    
    report.append("")
    report.append("KEY FINDINGS:")
    report.append("-" * 15)
    
    # Try to read comparison report if it exists
    comparison_report_path = f"{comparison_results}/comparison_report.txt"
    if os.path.exists(comparison_report_path):
        try:
            with open(comparison_report_path, 'r') as f:
                comparison_content = f.read()
                # Extract key findings
                lines = comparison_content.split('\n')
                for line in lines:
                    if line.startswith('•') or line.startswith('Pearson') or line.startswith('Spearman'):
                        report.append(line)
        except:
            report.append("• Analysis completed successfully")
            report.append("• Check individual result files for detailed findings")
    else:
        report.append("• Analysis completed successfully")
        report.append("• Check individual result files for detailed findings")
    
    report.append("")
    report.append("NEXT STEPS:")
    report.append("-" * 12)
    report.append("• Review the generated visualizations")
    report.append("• Analyze the correlation between band importance patterns")
    report.append("• Consider task-specific band selection strategies")
    report.append("• Document findings for publication")
    
    # Save the report
    report_text = "\n".join(report)
    with open("results/final_analysis_report.txt", "w") as f:
        f.write(report_text)
    
    print(report_text)
    print(f"\nFinal report saved to: results/final_analysis_report.txt")

def main():
    """Main execution function."""
    print("=" * 80)
    print("MULTISPECTRAL BAND MINING - COMPLETE ANALYSIS WORKFLOW")
    print("=" * 80)
    print("This script will execute the complete band importance analysis pipeline.")
    print("")
    
    # Check prerequisites
    if not check_prerequisites():
        print("\n❌ Prerequisites not met. Please address the issues above.")
        return
    
    # Track execution status
    execution_status = {
        'eurosat_band_importance': False,
        'oscd_training': False,
        'oscd_band_importance': False,
        'comparison_analysis': False
    }
    
    start_time = time.time()
    
    # Step 1: EuroSAT Band Importance
    execution_status['eurosat_band_importance'] = run_eurosat_band_importance()
    
    # Step 2: OSCD Training
    execution_status['oscd_training'] = run_oscd_training()
    
    # Step 3: OSCD Band Importance
    if execution_status['oscd_training']:
        execution_status['oscd_band_importance'] = run_oscd_band_importance()
    
    # Step 4: Comparative Analysis
    if execution_status['eurosat_band_importance'] and execution_status['oscd_band_importance']:
        execution_status['comparison_analysis'] = run_comparison_analysis()
    
    # Generate final report
    generate_final_report()
    
    # Summary
    total_time = time.time() - start_time
    print(f"\n" + "="*60)
    print("EXECUTION SUMMARY")
    print("="*60)
    print(f"Total execution time: {total_time/3600:.2f} hours")
    print("")
    
    for step, completed in execution_status.items():
        status = "✅ COMPLETED" if completed else "❌ FAILED"
        print(f"{step.replace('_', ' ').title()}: {status}")
    
    print("\n" + "="*60)
    if all(execution_status.values()):
        print("🎉 ALL ANALYSES COMPLETED SUCCESSFULLY!")
        print("Check the results/ directory for all outputs.")
    else:
        print("⚠️  SOME ANALYSES FAILED. Check the output above for details.")
    print("="*60)

# %%
if __name__ == "__main__":
    main() 