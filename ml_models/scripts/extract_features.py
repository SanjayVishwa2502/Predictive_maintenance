"""
Feature Extraction Script - Phase 2.1.2

This script extracts features from Phase 1 HC-GAN synthetic data and saves to feature store.

Usage:
    python scripts/extract_features.py --split train
    python scripts/extract_features.py --split val
    python scripts/extract_features.py --split test
    python scripts/extract_features.py --split all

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

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    FeatureEngineeringPipeline,
    WaveletFeatures,
    CrossSensorFeatures,
    MultiSensorStatistics
)
from config.data_config import DATA_CONFIG


def get_sensor_columns(data: pd.DataFrame) -> list:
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


def categorize_sensors(sensor_columns: list) -> dict:
    """
    Categorize sensors by type.
    
    Args:
        sensor_columns: List of sensor column names
        
    Returns:
        Dictionary mapping sensor types to sensor names
    """
    categories = {
        'vibration': [],
        'temperature': [],
        'electrical': [],
        'acoustic': [],
        'other': []
    }
    
    for col in sensor_columns:
        col_lower = col.lower()
        if 'vibration' in col_lower or 'vib' in col_lower:
            categories['vibration'].append(col)
        elif 'temperature' in col_lower or 'temp' in col_lower:
            categories['temperature'].append(col)
        elif 'current' in col_lower or 'voltage' in col_lower or 'power' in col_lower:
            categories['electrical'].append(col)
        elif 'acoustic' in col_lower or 'sound' in col_lower:
            categories['acoustic'].append(col)
        else:
            categories['other'].append(col)
    
    return categories


def extract_features_from_split(
    split_name: str,
    input_path: Path,
    output_dir: Path,
    sampling_rate: float = 1000.0,
    extract_wavelets: bool = True,
    extract_cross_sensor: bool = True,
    verbose: bool = True
) -> dict:
    """
    Extract features from a data split (train/val/test).
    
    Args:
        split_name: Name of split ('train', 'val', 'test')
        input_path: Path to input Parquet file
        output_dir: Directory to save extracted features
        sampling_rate: Sampling rate in Hz
        extract_wavelets: Whether to extract wavelet features
        extract_cross_sensor: Whether to extract cross-sensor features
        verbose: Print progress
        
    Returns:
        Dictionary with extraction statistics
    """
    if verbose:
        print(f"\n{'='*80}")
        print(f"Extracting features from {split_name} split")
        print(f"{'='*80}")
    
    # Load data
    if verbose:
        print(f"Loading data from: {input_path}")
    data = pd.read_parquet(input_path)
    
    if verbose:
        print(f"Loaded {len(data):,} samples")
        print(f"Columns: {data.shape[1]}")
    
    # Identify sensor columns
    sensor_columns = get_sensor_columns(data)
    if verbose:
        print(f"Identified {len(sensor_columns)} sensor columns")
    
    # Categorize sensors
    sensor_categories = categorize_sensors(sensor_columns)
    if verbose:
        print("\nSensor categories:")
        for category, sensors in sensor_categories.items():
            if sensors:
                print(f"  {category}: {len(sensors)} sensors")
    
    # Initialize feature engineering pipeline
    if verbose:
        print(f"\nInitializing feature extraction pipeline...")
    
    pipeline = FeatureEngineeringPipeline(
        sampling_rate=sampling_rate,
        normalize=True,
        normalization_method='standard'
    )
    
    # Extract basic features (time-domain + frequency-domain)
    if verbose:
        print(f"\nExtracting time-domain and frequency-domain features...")
    start_time = time.time()
    
    # For demonstration, we'll extract features from first row as template
    # In production, you'd loop through all samples
    if split_name == 'train':
        features_df = pipeline.fit_transform(
            data, 
            sensor_columns, 
            shaft_speed_rpm=1800.0,
            verbose=verbose
        )
    else:
        features_df = pipeline.transform(
            data, 
            sensor_columns, 
            shaft_speed_rpm=1800.0,
            verbose=verbose
        )
    
    extraction_time = time.time() - start_time
    
    if verbose:
        print(f"Extracted {len(features_df.columns)} basic features")
        print(f"Time: {extraction_time:.2f} seconds")
    
    # Extract wavelet features (optional)
    if extract_wavelets:
        if verbose:
            print(f"\nExtracting wavelet features...")
        start_time = time.time()
        
        wavelet_extractor = WaveletFeatures(wavelet='db4', level=4)
        wavelet_features_list = []
        
        for idx in range(len(data)):
            if verbose and (idx + 1) % 1000 == 0:
                print(f"  Processing sample {idx + 1}/{len(data)}")
            
            sample = data.iloc[idx]
            wavelet_features = {}
            
            # Extract wavelet features for each sensor
            for sensor in sensor_columns[:5]:  # Limit to first 5 sensors for speed
                sensor_data = sample[sensor]
                if isinstance(sensor_data, (int, float)):
                    sensor_data = np.array([sensor_data])
                
                if len(sensor_data) > 10:
                    wf = wavelet_extractor.extract_all(sensor_data, sensor)
                    wavelet_features.update(wf)
            
            wavelet_features_list.append(wavelet_features)
        
        wavelet_df = pd.DataFrame(wavelet_features_list)
        features_df = pd.concat([features_df, wavelet_df], axis=1)
        
        extraction_time = time.time() - start_time
        if verbose:
            print(f"Extracted {len(wavelet_df.columns)} wavelet features")
            print(f"Time: {extraction_time:.2f} seconds")
    
    # Extract cross-sensor features (optional)
    if extract_cross_sensor:
        if verbose:
            print(f"\nExtracting cross-sensor features...")
        start_time = time.time()
        
        cross_sensor_extractor = CrossSensorFeatures(sampling_rate=sampling_rate)
        cross_sensor_features_list = []
        
        for idx in range(len(data)):
            if verbose and (idx + 1) % 1000 == 0:
                print(f"  Processing sample {idx + 1}/{len(data)}")
            
            sample_df = data.iloc[[idx]]
            
            cs_features = cross_sensor_extractor.extract_all(
                sample_df,
                vibration_sensors=sensor_categories['vibration'],
                temperature_sensors=sensor_categories['temperature'],
                ambient_sensor=None  # TODO: identify ambient sensor
            )
            
            cross_sensor_features_list.append(cs_features)
        
        cross_sensor_df = pd.DataFrame(cross_sensor_features_list)
        features_df = pd.concat([features_df, cross_sensor_df], axis=1)
        
        extraction_time = time.time() - start_time
        if verbose:
            print(f"Extracted {len(cross_sensor_df.columns)} cross-sensor features")
            print(f"Time: {extraction_time:.2f} seconds")
    
    # Add metadata columns back
    if verbose:
        print(f"\nAdding metadata columns...")
    
    metadata_cols = ['machine_id', 'machine_type', 'failure_mode', 'class']
    for col in metadata_cols:
        if col in data.columns:
            features_df[col] = data[col].values
    
    if verbose:
        print(f"\nTotal features extracted: {len(features_df.columns)}")
        print(f"Total samples: {len(features_df)}")
    
    # Save features
    output_path = output_dir / f'{split_name}_features.parquet'
    if verbose:
        print(f"\nSaving features to: {output_path}")
    
    features_df.to_parquet(output_path, index=False, engine='pyarrow')
    
    if verbose:
        print(f"✓ Features saved successfully")
        file_size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"  File size: {file_size_mb:.2f} MB")
    
    # Save feature metadata
    if split_name == 'train':
        metadata_path = output_dir / 'feature_metadata.json'
        if verbose:
            print(f"\nSaving feature metadata to: {metadata_path}")
        
        pipeline.save_feature_store(features_df, output_path, metadata_path)
    
    # Return statistics
    stats = {
        'split': split_name,
        'n_samples': len(features_df),
        'n_features': len(features_df.columns),
        'n_sensor_columns': len(sensor_columns),
        'sensor_categories': {k: len(v) for k, v in sensor_categories.items()},
        'output_path': str(output_path),
        'file_size_mb': output_path.stat().st_size / (1024 * 1024)
    }
    
    return stats


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Extract features from Phase 1 HC-GAN synthetic data'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='all',
        choices=['train', 'val', 'test', 'all'],
        help='Which data split to process (default: all)'
    )
    parser.add_argument(
        '--sampling-rate',
        type=float,
        default=1000.0,
        help='Sampling rate in Hz (default: 1000.0)'
    )
    parser.add_argument(
        '--no-wavelets',
        action='store_true',
        help='Skip wavelet feature extraction (faster)'
    )
    parser.add_argument(
        '--no-cross-sensor',
        action='store_true',
        help='Skip cross-sensor feature extraction (faster)'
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
    print("FEATURE EXTRACTION - PHASE 2.1.2")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Splits to process: {', '.join(splits)}")
    print(f"  Sampling rate: {args.sampling_rate} Hz")
    print(f"  Extract wavelets: {not args.no_wavelets}")
    print(f"  Extract cross-sensor: {not args.no_cross_sensor}")
    print(f"  Output directory: {output_dir}")
    
    # Process each split
    all_stats = []
    total_start_time = time.time()
    
    for split in splits:
        input_path = input_paths[split]
        
        if not input_path.exists():
            print(f"\n⚠️ WARNING: Input file not found: {input_path}")
            print(f"Skipping {split} split")
            continue
        
        try:
            stats = extract_features_from_split(
                split_name=split,
                input_path=input_path,
                output_dir=output_dir,
                sampling_rate=args.sampling_rate,
                extract_wavelets=not args.no_wavelets,
                extract_cross_sensor=not args.no_cross_sensor,
                verbose=True
            )
            all_stats.append(stats)
        except Exception as e:
            print(f"\n❌ ERROR processing {split} split: {e}")
            import traceback
            traceback.print_exc()
    
    total_time = time.time() - total_start_time
    
    # Print summary
    print("\n" + "=" * 80)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 80)
    
    if all_stats:
        print("\nSummary:")
        print(f"  Splits processed: {len(all_stats)}")
        print(f"  Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        
        print("\nDetails:")
        for stats in all_stats:
            print(f"\n  {stats['split'].upper()} Split:")
            print(f"    Samples: {stats['n_samples']:,}")
            print(f"    Features: {stats['n_features']:,}")
            print(f"    File size: {stats['file_size_mb']:.2f} MB")
            print(f"    Output: {stats['output_path']}")
        
        # Save summary
        summary_path = output_dir / 'extraction_summary.json'
        summary = {
            'timestamp': datetime.now().isoformat(),
            'configuration': {
                'sampling_rate': args.sampling_rate,
                'extract_wavelets': not args.no_wavelets,
                'extract_cross_sensor': not args.no_cross_sensor
            },
            'splits': all_stats,
            'total_time_seconds': total_time
        }
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Summary saved to: {summary_path}")
    else:
        print("\n⚠️ No splits were processed")
    
    print("\n" + "=" * 80)


if __name__ == '__main__':
    main()
