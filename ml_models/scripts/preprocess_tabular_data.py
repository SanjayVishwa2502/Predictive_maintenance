"""
Tabular Data Preprocessing Script - Phase 2.1.2

This script preprocesses the Phase 1 HC-GAN tabular data for model training.
Since the data is already in feature format (56 numeric sensors), we apply:
1. Basic cleaning (check for nulls, infinites)
2. Normalization (StandardScaler or MinMaxScaler)
3. Optional feature engineering (cross-sensor features)
4. Save preprocessed data to feature store

Usage:
    python scripts/preprocess_tabular_data.py --split train
    python scripts/preprocess_tabular_data.py --split val
    python scripts/preprocess_tabular_data.py --split test
    python scripts/preprocess_tabular_data.py --split all

Author: Phase 2.1.2 Feature Engineering
Date: November 12, 2025
"""

import sys
import os
from pathlib import Path
import argparse
import time
import json
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pickle

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def get_numeric_sensor_columns(data: pd.DataFrame) -> list:
    """
    Identify numeric sensor columns from the dataset.
    
    Args:
        data: DataFrame with sensor data
        
    Returns:
        List of numeric sensor column names
    """
    # Exclude metadata columns
    exclude_cols = [
        'machine_id', 'machine_type', 'timestamp', 'failure_mode', 
        'class', 'rul', 'operating_hours', 'load_condition',
        'maintenance_status', 'is_failure', 'category', 'severity'
    ]
    
    # Filter numeric columns only
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    sensor_cols = [col for col in numeric_cols if col not in exclude_cols]
    return sensor_cols


def check_data_quality(data: pd.DataFrame, sensor_columns: list) -> dict:
    """
    Check data quality (nulls, infinites, duplicates).
    
    Args:
        data: DataFrame with sensor data
        sensor_columns: List of sensor column names
        
    Returns:
        Dictionary with quality metrics
    """
    quality_report = {}
    
    # Check for nulls
    null_counts = data[sensor_columns].isnull().sum()
    quality_report['null_counts'] = null_counts[null_counts > 0].to_dict()
    quality_report['total_nulls'] = null_counts.sum()
    
    # Check for infinites
    inf_counts = {}
    for col in sensor_columns:
        inf_count = np.isinf(data[col]).sum()
        if inf_count > 0:
            inf_counts[col] = inf_count
    quality_report['inf_counts'] = inf_counts
    quality_report['total_infs'] = sum(inf_counts.values())
    
    # Check for duplicates
    quality_report['duplicate_rows'] = data.duplicated().sum()
    
    # Basic statistics
    quality_report['n_samples'] = len(data)
    quality_report['n_features'] = len(sensor_columns)
    
    return quality_report


def add_simple_features(data: pd.DataFrame, sensor_columns: list) -> pd.DataFrame:
    """
    Add simple engineered features (optional).
    
    Args:
        data: DataFrame with sensor data
        sensor_columns: List of sensor column names
        
    Returns:
        DataFrame with additional features
    """
    df = data.copy()
    
    # Feature 1: Mean of all sensors
    df['sensors_mean'] = df[sensor_columns].mean(axis=1)
    
    # Feature 2: Std of all sensors
    df['sensors_std'] = df[sensor_columns].std(axis=1)
    
    # Feature 3: Max of all sensors
    df['sensors_max'] = df[sensor_columns].max(axis=1)
    
    # Feature 4: Min of all sensors
    df['sensors_min'] = df[sensor_columns].min(axis=1)
    
    # Feature 5: Range of all sensors
    df['sensors_range'] = df['sensors_max'] - df['sensors_min']
    
    print(f"  Added 5 engineered features")
    
    return df


def preprocess_split(
    split_name: str,
    input_path: Path,
    output_dir: Path,
    scaler=None,
    fit_scaler: bool = False,
    normalization_method: str = 'standard',
    add_features: bool = False,
    verbose: bool = True
) -> tuple:
    """
    Preprocess a data split (train/val/test).
    
    Args:
        split_name: Name of split ('train', 'val', 'test')
        input_path: Path to input Parquet file
        output_dir: Directory to save preprocessed features
        scaler: Pre-fitted scaler (for val/test splits)
        fit_scaler: Whether to fit scaler (True for train, False for val/test)
        normalization_method: 'standard' or 'minmax'
        add_features: Whether to add engineered features
        verbose: Print progress
        
    Returns:
        Tuple of (preprocessed_df, scaler, stats)
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Preprocessing {split_name.upper()} split")
        print(f"{'='*80}")
    
    # Load data
    if verbose:
        print(f"\n1. Loading data from: {input_path}")
    data = pd.read_parquet(input_path)
    
    if verbose:
        print(f"   ✓ Loaded {len(data):,} samples")
        print(f"   ✓ Columns: {data.shape[1]}")
    
    # Identify numeric sensor columns
    if verbose:
        print(f"\n2. Identifying sensor columns...")
    sensor_columns = get_numeric_sensor_columns(data)
    
    if verbose:
        print(f"   ✓ Found {len(sensor_columns)} numeric sensor columns")
        print(f"   ✓ First 5 sensors: {sensor_columns[:5]}")
    
    # Check data quality
    if verbose:
        print(f"\n3. Checking data quality...")
    quality_report = check_data_quality(data, sensor_columns)
    
    if verbose:
        print(f"   ✓ Total nulls: {quality_report['total_nulls']}")
        print(f"   ✓ Total infinites: {quality_report['total_infs']}")
        print(f"   ✓ Duplicate rows: {quality_report['duplicate_rows']}")
    
    # Handle nulls (if any)
    if quality_report['total_nulls'] > 0:
        if verbose:
            print(f"\n4. Handling missing values...")
        # Fill nulls with column mean
        data[sensor_columns] = data[sensor_columns].fillna(data[sensor_columns].mean())
        if verbose:
            print(f"   ✓ Filled nulls with column means")
    
    # Handle infinites (if any)
    if quality_report['total_infs'] > 0:
        if verbose:
            print(f"\n5. Handling infinite values...")
        # Replace infinites with column max (for positive) or min (for negative)
        for col in sensor_columns:
            col_data = data[col]
            pos_inf_mask = np.isposinf(col_data)
            neg_inf_mask = np.isneginf(col_data)
            
            if pos_inf_mask.any():
                max_val = col_data[~pos_inf_mask].max()
                data.loc[pos_inf_mask, col] = max_val
            
            if neg_inf_mask.any():
                min_val = col_data[~neg_inf_mask].min()
                data.loc[neg_inf_mask, col] = min_val
        
        if verbose:
            print(f"   ✓ Replaced infinites with column max/min")
    
    # Add engineered features (optional)
    if add_features:
        if verbose:
            print(f"\n6. Adding engineered features...")
        data = add_simple_features(data, sensor_columns)
        # Update sensor columns to include new features
        new_feature_cols = ['sensors_mean', 'sensors_std', 'sensors_max', 'sensors_min', 'sensors_range']
        sensor_columns = sensor_columns + new_feature_cols
    
    # Normalize features
    if verbose:
        print(f"\n7. Normalizing features...")
        print(f"   Method: {normalization_method}")
    
    # Separate features and metadata
    features_df = data[sensor_columns].copy()
    
    # Keep only essential metadata (NOT target variables)
    # CRITICAL: Never include target-related columns in saved features
    keep_metadata_cols = ['machine_id', 'machine_type', 'timestamp', 
                          'failure_mode', 'class', 'rul']
    available_metadata = [col for col in keep_metadata_cols if col in data.columns]
    metadata_df = data[available_metadata].copy() if available_metadata else pd.DataFrame(index=data.index)
    
    # Initialize or use provided scaler
    if fit_scaler:
        if normalization_method == 'standard':
            scaler = StandardScaler()
        elif normalization_method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown normalization method: {normalization_method}")
        
        # Fit and transform
        normalized_features = scaler.fit_transform(features_df)
        
        if verbose:
            print(f"   ✓ Fitted {normalization_method} scaler")
    else:
        # Transform only (using pre-fitted scaler)
        if scaler is None:
            raise ValueError("Scaler must be provided for val/test splits")
        
        normalized_features = scaler.transform(features_df)
        
        if verbose:
            print(f"   ✓ Applied pre-fitted scaler")
    
    # Create normalized dataframe
    normalized_df = pd.DataFrame(
        normalized_features,
        columns=sensor_columns,
        index=features_df.index
    )
    
    # Combine with metadata
    preprocessed_df = pd.concat([metadata_df, normalized_df], axis=1)
    
    if verbose:
        print(f"   ✓ Normalized {len(sensor_columns)} features")
        print(f"   ✓ Output shape: {preprocessed_df.shape}")
    
    # Save preprocessed data
    output_path = output_dir / f'{split_name}_preprocessed.parquet'
    if verbose:
        print(f"\n8. Saving preprocessed data...")
        print(f"   Path: {output_path}")
    
    preprocessed_df.to_parquet(output_path, index=False, engine='pyarrow')
    
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    if verbose:
        print(f"   ✓ Saved successfully")
        print(f"   ✓ File size: {file_size_mb:.2f} MB")
    
    # Compile statistics
    stats = {
        'split': split_name,
        'n_samples': len(preprocessed_df),
        'n_features': len(sensor_columns),
        'n_metadata_cols': len(metadata_df.columns),
        'quality_report': quality_report,
        'output_path': str(output_path),
        'file_size_mb': file_size_mb,
        'normalization_method': normalization_method,
        'engineered_features_added': add_features
    }
    
    return preprocessed_df, scaler, stats


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Preprocess Phase 1 HC-GAN tabular data'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='all',
        choices=['train', 'val', 'test', 'all'],
        help='Which data split to process (default: all)'
    )
    parser.add_argument(
        '--normalization',
        type=str,
        default='standard',
        choices=['standard', 'minmax'],
        help='Normalization method (default: standard)'
    )
    parser.add_argument(
        '--add-features',
        action='store_true',
        help='Add simple engineered features (5 features)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory (default: data/processed/features/)'
    )
    
    args = parser.parse_args()
    
    # Set up paths
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = PROJECT_ROOT / 'data' / 'processed' / 'features'
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine which splits to process
    if args.split == 'all':
        splits = ['train', 'val', 'test']
    else:
        splits = [args.split]
    
    # Get input paths
    data_dir = PROJECT_ROOT / 'data' / 'synthetic'
    input_paths = {
        'train': data_dir / 'training' / 'train.parquet',
        'val': data_dir / 'validation' / 'val.parquet',
        'test': data_dir / 'testing' / 'test.parquet'
    }
    
    # Print configuration
    print("=" * 80)
    print("TABULAR DATA PREPROCESSING - PHASE 2.1.2")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Splits to process: {', '.join(splits)}")
    print(f"  Normalization: {args.normalization}")
    print(f"  Add engineered features: {args.add_features}")
    print(f"  Output directory: {output_dir}")
    
    # Process each split
    all_stats = []
    scaler = None
    total_start_time = time.time()
    
    for split in splits:
        input_path = input_paths[split]
        
        if not input_path.exists():
            print(f"\n⚠️ WARNING: Input file not found: {input_path}")
            print(f"Skipping {split} split")
            continue
        
        try:
            # Fit scaler on training data, transform on val/test
            fit_scaler = (split == 'train')
            
            preprocessed_df, scaler, stats = preprocess_split(
                split_name=split,
                input_path=input_path,
                output_dir=output_dir,
                scaler=scaler,
                fit_scaler=fit_scaler,
                normalization_method=args.normalization,
                add_features=args.add_features,
                verbose=True
            )
            
            all_stats.append(stats)
            
            # Save scaler after training split
            if split == 'train':
                scaler_path = output_dir / 'scaler.pkl'
                with open(scaler_path, 'wb') as f:
                    pickle.dump(scaler, f)
                print(f"\n   ✓ Saved scaler to: {scaler_path}")
                
                # Save feature metadata
                metadata_path = output_dir / 'feature_metadata.json'
                metadata = {
                    'n_features': stats['n_features'],
                    'normalization_method': args.normalization,
                    'engineered_features_added': args.add_features,
                    'scaler_path': str(scaler_path)
                }
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
                print(f"   ✓ Saved metadata to: {metadata_path}")
        
        except Exception as e:
            print(f"\n❌ ERROR processing {split} split: {e}")
            import traceback
            traceback.print_exc()
    
    total_time = time.time() - total_start_time
    
    # Print summary
    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE")
    print("=" * 80)
    
    if all_stats:
        print("\nSummary:")
        print(f"  Splits processed: {len(all_stats)}")
        print(f"  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        
        print("\nDetails:")
        for stats in all_stats:
            print(f"\n  {stats['split'].upper()} Split:")
            print(f"    Samples: {stats['n_samples']:,}")
            print(f"    Features: {stats['n_features']}")
            print(f"    File size: {stats['file_size_mb']:.2f} MB")
            print(f"    Output: {stats['output_path']}")
            
            # Quality report
            qr = stats['quality_report']
            print(f"    Quality:")
            print(f"      Nulls: {qr['total_nulls']}")
            print(f"      Infinites: {qr['total_infs']}")
            print(f"      Duplicates: {qr['duplicate_rows']}")
        
        # Save summary
        summary_path = output_dir / 'preprocessing_summary.json'
        
        # Convert numpy types to Python types for JSON serialization
        def convert_to_python_types(obj):
            if isinstance(obj, dict):
                return {k: convert_to_python_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_python_types(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            else:
                return obj
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'configuration': {
                'normalization_method': args.normalization,
                'engineered_features_added': args.add_features
            },
            'splits': convert_to_python_types(all_stats),
            'total_time_seconds': total_time
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Summary saved to: {summary_path}")
        
        print("\n" + "=" * 80)
        print("✅ SUCCESS - Data ready for Phase 2.2 (Model Training)")
        print("=" * 80)
        print("\nNext steps:")
        print("  1. Review preprocessed data in: data/processed/features/")
        print("  2. Check feature_metadata.json for feature details")
        print("  3. Proceed to Phase 2.2 - Train baseline models")
        print("=" * 80)
    else:
        print("\n⚠️ No splits were processed")
    
    print()


if __name__ == '__main__':
    main()
