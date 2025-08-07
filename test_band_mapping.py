# %% [markdown]
# # Test Band Name Mapping
# 
# This script tests the band name mapping functionality to ensure
# B08A (OSCD) and B8A (EuroSAT) are handled correctly.

# %%
import json
from pathlib import Path

# %%
def test_band_mapping():
    """Test band name mapping between EuroSAT and OSCD."""
    
    print("Testing band name mapping...")
    
    # Load EuroSAT data
    eurosat_file = Path("./results/eurosat_band_importance/permutation_importance.json")
    if eurosat_file.exists():
        with open(eurosat_file, 'r') as f:
            eurosat_data = json.load(f)
        eurosat_bands = list(eurosat_data['importance_stats'].keys())
        print(f"EuroSAT bands: {eurosat_bands}")
    else:
        print("EuroSAT data not found")
        return
    
    # Load OSCD data
    oscd_file = Path("./results/oscd_band_importance/permutation_importance.json")
    if oscd_file.exists():
        with open(oscd_file, 'r') as f:
            oscd_data = json.load(f)
        oscd_bands = list(oscd_data['importance_stats'].keys())
        print(f"OSCD bands: {oscd_bands}")
    else:
        print("OSCD data not found")
        return
    
    # Check for B8A vs B08A
    if 'B8A' in eurosat_bands and 'B08A' in oscd_bands:
        print("✅ Found B8A in EuroSAT and B08A in OSCD")
        print("Band name mapping should work correctly")
    elif 'B8A' in eurosat_bands:
        print("✅ Found B8A in EuroSAT")
        if 'B08A' not in oscd_bands:
            print("❌ B08A not found in OSCD")
    elif 'B08A' in oscd_bands:
        print("✅ Found B08A in OSCD")
        if 'B8A' not in eurosat_bands:
            print("❌ B8A not found in EuroSAT")
    else:
        print("❌ Neither B8A nor B08A found in either dataset")
    
    # Check for common bands
    common_bands = set(eurosat_bands) & set(oscd_bands)
    print(f"\nCommon bands: {sorted(common_bands)}")
    
    # Check for bands only in EuroSAT
    eurosat_only = set(eurosat_bands) - set(oscd_bands)
    print(f"Bands only in EuroSAT: {sorted(eurosat_only)}")
    
    # Check for bands only in OSCD
    oscd_only = set(oscd_bands) - set(eurosat_bands)
    print(f"Bands only in OSCD: {sorted(oscd_only)}")

# %%
if __name__ == "__main__":
    test_band_mapping() 