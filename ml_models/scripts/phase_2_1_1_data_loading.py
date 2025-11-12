"""
Phase 2.1.1: Data Loading & Integration - Execution Script
Last Updated: November 12, 2025

This script loads the 100K synthetic samples from Phase 1 HC-GAN
and prepares them for model training.

Usage:
    python scripts/phase_2_1_1_data_loading.py
"""

import sys
from pathlib import Path

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.data_loader import DataLoader


def main():
    """Execute Phase 2.1.1: Data Loading & Integration"""
    
    print("\n" + "=" * 80)
    print("PHASE 2.1.1: DATA LOADING & INTEGRATION")
    print("=" * 80)
    print("\n📋 Tasks:")
    print("   1. Load train/val/test splits from Phase 1 HC-GAN")
    print("   2. Validate data quality")
    print("   3. Generate dataset statistics")
    print("   4. Create data manifest")
    print("\n" + "=" * 80 + "\n")
    
    # Initialize data loader
    loader = DataLoader()
    
    # Load all data splits
    train_df, val_df, test_df = loader.load_all_splits()
    
    # Print dataset information
    loader.print_dataset_info()
    
    # Validate data quality
    quality_results = loader.validate_data_quality()
    
    # Save manifest
    loader.save_data_manifest()
    
    # Summary
    print("\n" + "=" * 80)
    print("✅ PHASE 2.1.1 COMPLETE: DATA LOADING & INTEGRATION")
    print("=" * 80)
    print(f"\n📊 Summary:")
    print(f"   • Train samples:      {len(train_df):>8,}")
    print(f"   • Validation samples: {len(val_df):>8,}")
    print(f"   • Test samples:       {len(test_df):>8,}")
    print(f"   • Total samples:      {len(train_df) + len(val_df) + len(test_df):>8,}")
    print(f"   • Features:           {len(train_df.columns):>8,}")
    print(f"   • Sensors:            {47:>8}")
    print(f"   • Classes:            {15:>8}")
    
    if quality_results['all_checks_passed']:
        print(f"\n   ✅ Quality checks: ALL PASSED")
    else:
        print(f"\n   ⚠️  Quality checks: SOME FAILED")
        for check, passed in quality_results.items():
            if check != 'all_checks_passed' and not passed:
                print(f"      ❌ {check}")
    
    print("\n📁 Output:")
    print(f"   • Data manifest: {PROJECT_ROOT / 'data' / 'processed' / 'data_manifest.json'}")
    
    print("\n🎯 Next Step:")
    print("   Phase 2.1.2 - Feature Engineering")
    print("   Run: python scripts/phase_2_1_2_feature_engineering.py")
    
    print("\n" + "=" * 80 + "\n")
    
    return loader, train_df, val_df, test_df


if __name__ == "__main__":
    main()
