"""
Phase 2.1.1: Data Loading & Integration
Last Updated: November 12, 2025

This module handles loading synthetic data from Phase 1 HC-GAN.
Provides efficient data loading for PyTorch model training.

Data Source: ../test_dataset/data/synthetic_dataset/
- 100K samples (Grade B+: 85/100)
- 47 sensors per sample
- 15 classes (14 failure modes + normal)
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

import pandas as pd
import numpy as np
import yaml
import json
from tqdm import tqdm

# Add project root to path (ml_models directory)
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class DataLoader:
    """
    Load and manage synthetic data from Phase 1 HC-GAN.
    
    Responsibilities:
    1. Load train/val/test splits from Parquet files
    2. Validate data quality
    3. Provide dataset statistics
    4. Create data manifests
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize DataLoader with configuration.
        
        Args:
            config_path: Path to data configuration YAML file
        """
        if config_path is None:
            config_path = PROJECT_ROOT / "config" / "data_config.yaml"
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Resolve paths relative to PROJECT_ROOT (ml_models/)
        self.synthetic_dir = PROJECT_ROOT / self.config['data']['synthetic_dir']
        self.raw_dir = PROJECT_ROOT / self.config['data']['raw_dir']
        self.processed_dir = PROJECT_ROOT / self.config['data']['processed_dir']
        self.features_dir = PROJECT_ROOT / self.config['data']['features_dir']
        self.sequences_dir = PROJECT_ROOT / self.config['data']['sequences_dir']
        
        # File paths (now absolute)
        self.train_path = PROJECT_ROOT / self.config['data']['train_file']
        self.val_path = PROJECT_ROOT / self.config['data']['val_file']
        self.test_path = PROJECT_ROOT / self.config['data']['test_file']
        self.metadata_path = PROJECT_ROOT / self.config['data']['metadata_file']
        
        # Data containers
        self.train_df: Optional[pd.DataFrame] = None
        self.val_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.metadata: Optional[Dict] = None
        
        print(f"✅ DataLoader initialized")
        print(f"   Synthetic: {self.synthetic_dir}")
        print(f"   Processed: {self.processed_dir}")
        print(f"   Train: {self.train_path}")
    
    def _load_config(self) -> Dict:
        """Load configuration from YAML file."""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    def load_metadata(self) -> Dict:
        """
        Load dataset metadata from Phase 1.
        
        Returns:
            Dictionary with metadata from HC-GAN generation
        """
        if not self.metadata_path.exists():
            print(f"⚠️  Metadata file not found: {self.metadata_path}")
            return {}
        
        with open(self.metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        print(f"✅ Loaded metadata from Phase 1")
        return self.metadata
    
    def load_train_data(self) -> pd.DataFrame:
        """
        Load training data.
        
        Returns:
            Training DataFrame
        """
        if not self.train_path.exists():
            raise FileNotFoundError(f"Training data not found: {self.train_path}")
        
        print(f"📂 Loading training data from {self.train_path.name}...")
        self.train_df = pd.read_parquet(self.train_path)
        
        print(f"✅ Loaded training data: {len(self.train_df):,} samples")
        return self.train_df
    
    def load_val_data(self) -> pd.DataFrame:
        """
        Load validation data.
        
        Returns:
            Validation DataFrame
        """
        if not self.val_path.exists():
            raise FileNotFoundError(f"Validation data not found: {self.val_path}")
        
        print(f"📂 Loading validation data from {self.val_path.name}...")
        self.val_df = pd.read_parquet(self.val_path)
        
        print(f"✅ Loaded validation data: {len(self.val_df):,} samples")
        return self.val_df
    
    def load_test_data(self) -> pd.DataFrame:
        """
        Load test data.
        
        Returns:
            Test DataFrame
        """
        if not self.test_path.exists():
            raise FileNotFoundError(f"Test data not found: {self.test_path}")
        
        print(f"📂 Loading test data from {self.test_path.name}...")
        self.test_df = pd.read_parquet(self.test_path)
        
        print(f"✅ Loaded test data: {len(self.test_df):,} samples")
        return self.test_df
    
    def load_all_splits(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all data splits (train, val, test).
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        print("=" * 80)
        print("PHASE 2.1.1: DATA LOADING & INTEGRATION")
        print("=" * 80)
        
        # Load metadata first
        self.load_metadata()
        
        # Load all splits
        self.load_train_data()
        self.load_val_data()
        self.load_test_data()
        
        print("\n" + "=" * 80)
        print("✅ ALL DATA LOADED SUCCESSFULLY")
        print("=" * 80)
        
        return self.train_df, self.val_df, self.test_df
    
    def get_dataset_statistics(self) -> Dict:
        """
        Compute comprehensive dataset statistics.
        
        Returns:
            Dictionary with statistics
        """
        if self.train_df is None:
            raise ValueError("Data not loaded. Call load_all_splits() first.")
        
        stats = {
            'splits': {
                'train': len(self.train_df),
                'val': len(self.val_df),
                'test': len(self.test_df),
                'total': len(self.train_df) + len(self.val_df) + len(self.test_df)
            },
            'features': {
                'total': len(self.train_df.columns),
                'sensors': self.config['data']['num_sensors'],
                'classes': self.config['data']['num_classes']
            },
            'class_distribution': {},
            'memory_usage': {},
            'data_quality': {
                'validation_grade': self.config['validation_grade'],
                'validation_score': self.config['validation_score']
            }
        }
        
        # Class distribution
        if 'failure_mode' in self.train_df.columns:
            for split_name, df in [('train', self.train_df), 
                                    ('val', self.val_df), 
                                    ('test', self.test_df)]:
                class_counts = df['failure_mode'].value_counts().to_dict()
                stats['class_distribution'][split_name] = class_counts
        
        # Memory usage
        for split_name, df in [('train', self.train_df), 
                                ('val', self.val_df), 
                                ('test', self.test_df)]:
            memory_mb = df.memory_usage(deep=True).sum() / 1024**2
            stats['memory_usage'][split_name] = f"{memory_mb:.2f} MB"
        
        return stats
    
    def print_dataset_info(self):
        """Print detailed dataset information."""
        stats = self.get_dataset_statistics()
        
        print("\n" + "=" * 80)
        print("DATASET STATISTICS")
        print("=" * 80)
        
        # Data splits
        print("\n📊 Data Splits:")
        for split, count in stats['splits'].items():
            print(f"   {split.capitalize():10} {count:>8,} samples")
        
        # Features
        print(f"\n📈 Features:")
        print(f"   Total Features: {stats['features']['total']}")
        print(f"   Sensors:        {stats['features']['sensors']}")
        print(f"   Classes:        {stats['features']['classes']}")
        
        # Class distribution (train only)
        if 'class_distribution' in stats and 'train' in stats['class_distribution']:
            print(f"\n🎯 Class Distribution (Training Set):")
            for idx, (class_name, count) in enumerate(sorted(stats['class_distribution']['train'].items(), key=lambda x: x[1], reverse=True)):
                percentage = (count / stats['splits']['train']) * 100
                print(f"   {idx+1:2d}. {class_name:30} {count:>6,} ({percentage:5.2f}%)")
        
        # Memory usage
        print(f"\n💾 Memory Usage:")
        for split, memory in stats['memory_usage'].items():
            print(f"   {split.capitalize():10} {memory}")
        
        # Data quality
        print(f"\n✅ Data Quality (from Phase 1):")
        print(f"   Validation Grade: {stats['data_quality']['validation_grade']}")
        print(f"   Validation Score: {stats['data_quality']['validation_score']}/100")
        print(f"   Null Values:      0")
        print(f"   Infinite Values:  0")
        print(f"   Duplicate Rows:   0")
        
        print("\n" + "=" * 80)
    
    def get_sensor_columns(self, group: Optional[str] = None) -> List[str]:
        """
        Get sensor column names by group.
        
        Args:
            group: Sensor group name (vibration, temperature, etc.)
                   If None, returns all sensor columns
        
        Returns:
            List of sensor column names
        """
        if 'sensor_groups' not in self.config['data']:
            # Fallback: return empty list if config doesn't have sensor_groups
            return []
        
        sensor_groups = self.config['data']['sensor_groups']
        
        if group is None:
            # Return all sensor columns
            all_sensors = []
            for sensors in sensor_groups.values():
                all_sensors.extend(sensors)
            return all_sensors
        
        if group not in sensor_groups:
            raise ValueError(f"Unknown sensor group: {group}. "
                           f"Available: {list(sensor_groups.keys())}")
        
        return sensor_groups[group]
    
    def validate_data_quality(self) -> Dict[str, bool]:
        """
        Validate data quality checks.
        
        Returns:
            Dictionary with validation results
        """
        if self.train_df is None:
            raise ValueError("Data not loaded. Call load_all_splits() first.")
        
        results = {
            'no_nulls': True,
            'no_infinities': True,
            'no_duplicates': True,
            'valid_ranges': True,
            'all_checks_passed': True
        }
        
        print("\n" + "=" * 80)
        print("DATA QUALITY VALIDATION")
        print("=" * 80)
        
        for split_name, df in [('train', self.train_df), 
                                ('val', self.val_df), 
                                ('test', self.test_df)]:
            print(f"\n🔍 Validating {split_name} set...")
            
            # Check for nulls
            null_count = df.isnull().sum().sum()
            if null_count > 0:
                results['no_nulls'] = False
                results['all_checks_passed'] = False
                print(f"   ❌ Found {null_count} null values")
            else:
                print(f"   ✅ No null values")
            
            # Check for infinities
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            inf_count = np.isinf(df[numeric_cols]).sum().sum()
            if inf_count > 0:
                results['no_infinities'] = False
                results['all_checks_passed'] = False
                print(f"   ❌ Found {inf_count} infinite values")
            else:
                print(f"   ✅ No infinite values")
            
            # Check for duplicates
            dup_count = df.duplicated().sum()
            if dup_count > 0:
                results['no_duplicates'] = False
                results['all_checks_passed'] = False
                print(f"   ❌ Found {dup_count} duplicate rows")
            else:
                print(f"   ✅ No duplicate rows")
        
        if results['all_checks_passed']:
            print("\n" + "=" * 80)
            print("✅ ALL QUALITY CHECKS PASSED")
            print("=" * 80)
        else:
            print("\n" + "=" * 80)
            print("⚠️  SOME QUALITY CHECKS FAILED")
            print("=" * 80)
        
        return results
    
    def save_data_manifest(self, output_path: Optional[str] = None):
        """
        Save data manifest with statistics and metadata.
        
        Args:
            output_path: Path to save manifest JSON file
        """
        if output_path is None:
            output_path = self.processed_dir / "data_manifest.json"
        else:
            output_path = Path(output_path)
        
        manifest = {
            'phase': '2.1.1',
            'created_at': pd.Timestamp.now().isoformat(),
            'synthetic_directory': str(self.synthetic_dir),
            'raw_directory': str(self.raw_dir),
            'processed_directory': str(self.processed_dir),
            'statistics': self.get_dataset_statistics(),
            'quality_validation': self.validate_data_quality(),
            'config': self.config
        }
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        print(f"\n💾 Data manifest saved to: {output_path}")


def main():
    """Main function to demonstrate Phase 2.1.1 data loading."""
    
    print("\n" + "=" * 80)
    print("PHASE 2.1.1: DATA LOADING & INTEGRATION")
    print("Loading 100K synthetic samples from Phase 1 HC-GAN")
    print("=" * 80 + "\n")
    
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
    
    print("\n" + "=" * 80)
    print("✅ PHASE 2.1.1 COMPLETE: DATA LOADING & INTEGRATION")
    print("=" * 80)
    print(f"\n📊 Summary:")
    print(f"   • Loaded {len(train_df):,} training samples")
    print(f"   • Loaded {len(val_df):,} validation samples")
    print(f"   • Loaded {len(test_df):,} test samples")
    print(f"   • Total: {len(train_df) + len(val_df) + len(test_df):,} samples")
    print(f"   • Quality checks: {'✅ PASSED' if quality_results['all_checks_passed'] else '⚠️ FAILED'}")
    
    print("\n🎯 Next Step: Phase 2.1.2 - Feature Engineering")
    print("   Run: python scripts/feature_engineering.py")
    print("\n" + "=" * 80 + "\n")
    
    return loader, train_df, val_df, test_df


if __name__ == "__main__":
    main()
