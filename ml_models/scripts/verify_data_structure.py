"""
Verify Data Structure for Phase 2.1.1
Checks that all data files are in the correct locations and can be loaded.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_loader import DataLoader


def verify_directory_structure():
    """Verify the data directory structure."""
    print("=" * 80)
    print("VERIFYING DATA DIRECTORY STRUCTURE")
    print("=" * 80)
    
    data_dir = PROJECT_ROOT / "data"
    
    required_dirs = [
        "synthetic/training",
        "synthetic/validation", 
        "synthetic/testing",
        "raw",
        "processed",
        "processed/sequences",
        "processed/features"
    ]
    
    print("\n📁 Checking required directories:")
    all_exist = True
    for dir_path in required_dirs:
        full_path = data_dir / dir_path
        exists = full_path.exists()
        status = "✅" if exists else "❌"
        print(f"   {status} {dir_path}")
        if not exists:
            all_exist = False
    
    return all_exist


def verify_data_files():
    """Verify the data files exist."""
    print("\n" + "=" * 80)
    print("VERIFYING DATA FILES")
    print("=" * 80)
    
    data_dir = PROJECT_ROOT / "data"
    
    required_files = [
        ("synthetic/training/train.parquet", "Training data (70%)"),
        ("synthetic/validation/val.parquet", "Validation data (15%)"),
        ("synthetic/testing/test.parquet", "Test data (15%)"),
        ("raw/dataset_metadata.json", "Phase 1 metadata"),
    ]
    
    print("\n📄 Checking required files:")
    all_exist = True
    for file_path, description in required_files:
        full_path = data_dir / file_path
        exists = full_path.exists()
        status = "✅" if exists else "❌"
        
        if exists:
            size_mb = full_path.stat().st_size / (1024 * 1024)
            print(f"   {status} {file_path}")
            print(f"      {description} - {size_mb:.2f} MB")
        else:
            print(f"   {status} {file_path}")
            print(f"      {description} - NOT FOUND")
            all_exist = False
    
    return all_exist


def verify_data_loading():
    """Verify data can be loaded."""
    print("\n" + "=" * 80)
    print("VERIFYING DATA LOADING")
    print("=" * 80)
    
    try:
        # Initialize DataLoader
        print("\n1️⃣ Initializing DataLoader...")
        loader = DataLoader()
        
        # Load metadata
        print("\n2️⃣ Loading metadata...")
        metadata = loader.load_metadata()
        if metadata:
            print(f"   ✅ Metadata loaded: {len(metadata)} keys")
        else:
            print(f"   ⚠️  Metadata not found or empty")
        
        # Load all splits
        print("\n3️⃣ Loading all data splits...")
        train_df, val_df, test_df = loader.load_all_splits()
        
        # Display statistics
        print("\n" + "=" * 80)
        print("DATA LOADING SUCCESS!")
        print("=" * 80)
        print(f"\n✅ Training:   {len(train_df):,} samples")
        print(f"✅ Validation: {len(val_df):,} samples")
        print(f"✅ Test:       {len(test_df):,} samples")
        print(f"✅ Total:      {len(train_df) + len(val_df) + len(test_df):,} samples")
        
        print(f"\n📊 Data shape:")
        print(f"   Columns: {len(train_df.columns)}")
        print(f"   Features: {len(train_df.columns) - 2} (excluding machine_id and class)")
        
        print(f"\n📋 Sample columns:")
        for i, col in enumerate(train_df.columns[:5]):
            print(f"   {i+1}. {col}")
        print(f"   ... ({len(train_df.columns) - 5} more)")
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR during data loading:")
        print(f"   {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all verification checks."""
    print("\n" + "=" * 80)
    print("PHASE 2.1.1: DATA STRUCTURE VERIFICATION")
    print("=" * 80)
    print(f"Project Root: {PROJECT_ROOT}")
    
    # Run checks
    dirs_ok = verify_directory_structure()
    files_ok = verify_data_files()
    loading_ok = verify_data_loading()
    
    # Final summary
    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY")
    print("=" * 80)
    print(f"   {'✅' if dirs_ok else '❌'} Directory structure")
    print(f"   {'✅' if files_ok else '❌'} Data files present")
    print(f"   {'✅' if loading_ok else '❌'} Data loading functional")
    
    if dirs_ok and files_ok and loading_ok:
        print("\n🎉 ALL CHECKS PASSED! Data structure is correct and functional.")
        return 0
    else:
        print("\n⚠️  SOME CHECKS FAILED. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    exit(main())
