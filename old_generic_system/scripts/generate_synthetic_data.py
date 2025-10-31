"""
Synthetic Data Generator for Rotating Machinery Predictive Maintenance
Uses CTGAN (Conditional Tabular GAN) to generate realistic multi-modal sensor data

Author: Generated for Predictive Maintenance Project
Date: October 2025
"""

import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import pickle
import os
import sys
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from config.data_schema import (
    SensorRanges, 
    FailureModeDefinitions, 
    DataFieldDefinitions
)

# CTGAN imports
try:
    from ctgan import CTGAN
    from sdv.metadata import SingleTableMetadata
except ImportError:
    print("ERROR: Please install required packages:")
    print("pip install sdv ctgan")
    sys.exit(1)


class SyntheticDataGenerator:
    """Generate synthetic sensor data for rotating machinery"""
    
    def __init__(self, random_seed=42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.failure_modes = FailureModeDefinitions.FAILURE_MODES
        
    def generate_seed_dataset(self, n_samples_per_mode=100):
        """
        Generate a small seed dataset from the defined ranges
        This serves as training data for the CTGAN
        """
        print(f"\n📊 Generating seed dataset ({n_samples_per_mode} samples per failure mode)...")
        
        all_samples = []
        
        for mode_name, mode_config in tqdm(self.failure_modes.items(), desc="Failure modes"):
            for _ in range(n_samples_per_mode):
                sample = self._generate_single_sample(mode_name, mode_config)
                all_samples.append(sample)
        
        df = pd.DataFrame(all_samples)
        print(f"✓ Seed dataset created: {len(df)} samples, {len(df.columns)} features")
        return df
    
    def _generate_single_sample(self, mode_name, mode_config):
        """Generate a single realistic sample for a given failure mode"""
        
        sample = {}
        
        # Metadata
        sample['equipment_id'] = f"EQ_{np.random.randint(1000, 9999)}"
        sample['equipment_type'] = np.random.choice(['Motor', 'Pump', 'Fan', 'Compressor'])
        sample['running_speed_rpm'] = np.random.uniform(*SensorRanges.RUNNING_SPEED)
        sample['runtime_hours'] = np.random.uniform(*SensorRanges.RUNTIME_HOURS)
        sample['start_stop_cycles'] = np.random.randint(*SensorRanges.START_STOP_CYCLES)
        sample['failure_mode'] = mode_name
        sample['failure_label'] = mode_config['label']
        sample['severity'] = mode_config['severity']
        
        # Get sensor ranges for this failure mode
        sensor_ranges = mode_config.get('sensors', {})
        
        # Generate vibration features
        sample['vibration_rms'] = self._sample_from_range(
            sensor_ranges.get('vibration_rms', SensorRanges.VIBRATION_RMS_NORMAL)
        )
        sample['vibration_peak'] = sample['vibration_rms'] * np.random.uniform(3, 6)
        sample['vibration_peak_to_peak'] = sample['vibration_peak'] * 2
        
        sample['crest_factor'] = self._sample_from_range(
            sensor_ranges.get('crest_factor', SensorRanges.CREST_FACTOR_NORMAL)
        )
        sample['kurtosis'] = self._sample_from_range(
            sensor_ranges.get('kurtosis', SensorRanges.KURTOSIS_NORMAL)
        )
        sample['skewness'] = np.random.uniform(-1, 1)
        
        # Frequency domain features
        sample['freq_1x_amplitude'] = self._sample_from_range(
            sensor_ranges.get('freq_1x', SensorRanges.FREQ_1X_NORMAL)
        )
        sample['freq_2x_amplitude'] = self._sample_from_range(
            sensor_ranges.get('freq_2x', SensorRanges.FREQ_2X_NORMAL)
        )
        sample['freq_3x_amplitude'] = self._sample_from_range(
            sensor_ranges.get('freq_3x', SensorRanges.FREQ_3X_NORMAL)
        )
        sample['freq_4x_amplitude'] = sample['freq_3x_amplitude'] * np.random.uniform(0.3, 0.7)
        
        # Bearing frequencies
        sample['bpfo_amplitude'] = self._sample_from_range(
            sensor_ranges.get('bpfo', SensorRanges.BPFO_NORMAL)
        )
        sample['bpfi_amplitude'] = self._sample_from_range(
            sensor_ranges.get('bpfi', SensorRanges.BPFI_NORMAL)
        )
        sample['bsf_amplitude'] = self._sample_from_range(
            sensor_ranges.get('bsf', SensorRanges.BSF_NORMAL)
        )
        sample['ftf_amplitude'] = self._sample_from_range(
            sensor_ranges.get('ftf', SensorRanges.FTF_NORMAL)
        )
        
        # High frequency energy (sum of high-freq components)
        sample['high_freq_energy'] = (
            sample['bpfo_amplitude'] + sample['bpfi_amplitude'] + 
            sample['bsf_amplitude'] + np.random.uniform(0, 2)
        )
        
        # Thermal features
        ambient = np.random.uniform(*SensorRanges.AMBIENT_TEMP)
        sample['ambient_temp'] = ambient
        
        sample['bearing_temp'] = self._sample_from_range(
            sensor_ranges.get('bearing_temp', SensorRanges.BEARING_TEMP_NORMAL)
        )
        sample['motor_temp'] = self._sample_from_range(
            sensor_ranges.get('motor_temp', SensorRanges.MOTOR_TEMP_NORMAL)
        )
        sample['temp_rise_bearing'] = sample['bearing_temp'] - ambient
        sample['temp_rise_motor'] = sample['motor_temp'] - ambient
        sample['max_hotspot_temp'] = max(sample['bearing_temp'], sample['motor_temp']) + np.random.uniform(0, 5)
        
        # Acoustic features
        sample['acoustic_rms'] = self._sample_from_range(
            sensor_ranges.get('acoustic_level', SensorRanges.ACOUSTIC_RMS_NORMAL)
        )
        sample['acoustic_peak'] = sample['acoustic_rms'] + np.random.uniform(5, 15)
        sample['ultrasonic_level'] = self._sample_from_range(
            sensor_ranges.get('ultrasonic', SensorRanges.ULTRASONIC_NORMAL)
        )
        sample['acoustic_frequency_peak'] = np.random.uniform(500, 5000)
        
        # Electrical features
        sample['current_rms'] = self._sample_from_range(
            sensor_ranges.get('current', SensorRanges.CURRENT_NORMAL)
        )
        sample['voltage_rms'] = np.random.uniform(*SensorRanges.VOLTAGE_NORMAL)
        sample['power_factor'] = self._sample_from_range(
            sensor_ranges.get('power_factor', SensorRanges.POWER_FACTOR_NORMAL)
        )
        sample['phase_imbalance'] = self._sample_from_range(
            sensor_ranges.get('phase_imbalance', SensorRanges.PHASE_IMBALANCE_NORMAL)
        )
        sample['thd_current'] = self._sample_from_range(
            sensor_ranges.get('thd', SensorRanges.THD_NORMAL)
        )
        
        # Power calculations
        sample['active_power'] = (
            sample['voltage_rms'] * sample['current_rms'] * 
            sample['power_factor'] * 1.732 / 1000  # 3-phase, convert to kW
        )
        sample['reactive_power'] = (
            sample['active_power'] * np.tan(np.arccos(sample['power_factor']))
        )
        
        # Operational features
        sample['load_percentage'] = self._sample_from_range(
            sensor_ranges.get('load', SensorRanges.LOAD_NORMAL)
        )
        sample['pressure'] = self._sample_from_range(
            sensor_ranges.get('pressure', SensorRanges.PRESSURE_NORMAL)
        )
        sample['flow_rate'] = self._sample_from_range(
            sensor_ranges.get('flow_rate', SensorRanges.FLOW_RATE_NORMAL)
        )
        
        # Efficiency (simple model: degrades with faults)
        base_efficiency = 0.90
        severity_penalty = mode_config['severity'] * 0.01
        sample['efficiency'] = base_efficiency - severity_penalty + np.random.uniform(-0.02, 0.02)
        sample['efficiency'] = np.clip(sample['efficiency'], 0.5, 0.95)
        
        return sample
    
    def _sample_from_range(self, value_range):
        """Sample a value from a given range tuple"""
        if isinstance(value_range, tuple) and len(value_range) == 2:
            return np.random.uniform(value_range[0], value_range[1])
        else:
            return np.random.uniform(0, 1)
    
    def train_ctgan(self, seed_data, epochs=300, batch_size=500):
        """Train CTGAN model on seed data"""
        print(f"\n🤖 Training CTGAN model...")
        print(f"   Epochs: {epochs}, Batch size: {batch_size}")
        
        # Create metadata for CTGAN
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(seed_data)
        
        # Update metadata to specify discrete columns
        metadata.update_column('failure_mode', sdtype='categorical')
        metadata.update_column('failure_label', sdtype='categorical')
        metadata.update_column('equipment_type', sdtype='categorical')
        metadata.update_column('equipment_id', sdtype='categorical')
        
        # Initialize CTGAN
        self.ctgan = CTGAN(
            epochs=epochs,
            batch_size=batch_size,
            verbose=True,
            cuda=False  # Set to True if GPU available
        )
        
        # Train the model
        print("\nTraining in progress...")
        self.ctgan.fit(seed_data, discrete_columns=[
            'failure_mode', 'failure_label', 'equipment_type', 'equipment_id', 'severity'
        ])
        
        print("✓ CTGAN training complete!")
        return self.ctgan
    
    def generate_samples(self, n_samples, normal_ratio=0.7):
        """
        Generate synthetic samples using trained CTGAN
        
        Args:
            n_samples: Total number of samples to generate
            normal_ratio: Proportion of normal samples (default 70%)
        """
        print(f"\n🎲 Generating {n_samples:,} synthetic samples...")
        print(f"   Normal operation: {normal_ratio*100:.0f}%")
        print(f"   Fault conditions: {(1-normal_ratio)*100:.0f}%")
        
        n_normal = int(n_samples * normal_ratio)
        n_faults = n_samples - n_normal
        
        # Get fault mode names (excluding 'normal')
        fault_modes = [k for k in self.failure_modes.keys() if k != 'normal']
        n_fault_modes = len(fault_modes)
        
        all_samples = []
        
        # Generate normal samples
        if n_normal > 0:
            print(f"\n   Generating {n_normal:,} normal samples...")
            normal_samples = self.ctgan.sample(
                n_normal,
                condition_column='failure_mode',
                condition_value='normal'
            )
            all_samples.append(normal_samples)
        
        # Generate fault samples (distributed across fault modes)
        samples_per_fault = n_faults // n_fault_modes
        remainder = n_faults % n_fault_modes
        
        for i, fault_mode in enumerate(tqdm(fault_modes, desc="   Fault modes")):
            n_this_fault = samples_per_fault + (1 if i < remainder else 0)
            
            if n_this_fault > 0:
                fault_samples = self.ctgan.sample(
                    n_this_fault,
                    condition_column='failure_mode',
                    condition_value=fault_mode
                )
                all_samples.append(fault_samples)
        
        # Combine all samples
        df_synthetic = pd.concat(all_samples, ignore_index=True)
        
        # Add timestamps
        start_date = datetime(2024, 1, 1)
        timestamps = [
            start_date + timedelta(minutes=i*5) 
            for i in range(len(df_synthetic))
        ]
        df_synthetic.insert(0, 'timestamp', timestamps)
        
        # Shuffle the dataset
        df_synthetic = df_synthetic.sample(frac=1, random_state=self.random_seed).reset_index(drop=True)
        
        print(f"\n✓ Generated {len(df_synthetic):,} samples!")
        print(f"\nFailure mode distribution:")
        print(df_synthetic['failure_mode'].value_counts().to_string())
        
        return df_synthetic
    
    def save_model(self, filepath):
        """Save trained CTGAN model"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.ctgan, f)
        print(f"\n💾 Model saved to: {filepath}")
    
    def load_model(self, filepath):
        """Load trained CTGAN model"""
        with open(filepath, 'rb') as f:
            self.ctgan = pickle.load(f)
        print(f"📂 Model loaded from: {filepath}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic sensor data for rotating machinery predictive maintenance'
    )
    parser.add_argument(
        '--samples', 
        type=int, 
        default=50000,
        help='Total number of samples to generate (default: 50000)'
    )
    parser.add_argument(
        '--normal-ratio', 
        type=float, 
        default=0.7,
        help='Ratio of normal samples (default: 0.7 = 70%%)'
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default='data/synthetic_dataset.csv',
        help='Output CSV file path'
    )
    parser.add_argument(
        '--seed-samples', 
        type=int, 
        default=200,
        help='Samples per failure mode for seed dataset (default: 200)'
    )
    parser.add_argument(
        '--epochs', 
        type=int, 
        default=300,
        help='CTGAN training epochs (default: 300)'
    )
    parser.add_argument(
        '--save-model', 
        type=str, 
        default='models/ctgan_model.pkl',
        help='Path to save trained model'
    )
    parser.add_argument(
        '--load-model', 
        type=str, 
        default=None,
        help='Path to load pre-trained model (skip training)'
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("  SYNTHETIC DATA GENERATOR - Rotating Machinery PdM")
    print("="*70)
    
    # Initialize generator
    generator = SyntheticDataGenerator(random_seed=42)
    
    # Load or train model
    if args.load_model and os.path.exists(args.load_model):
        generator.load_model(args.load_model)
    else:
        # Generate seed dataset
        seed_data = generator.generate_seed_dataset(n_samples_per_mode=args.seed_samples)
        
        # Train CTGAN
        generator.train_ctgan(seed_data, epochs=args.epochs)
        
        # Save model
        if args.save_model:
            generator.save_model(args.save_model)
    
    # Generate synthetic samples
    df_synthetic = generator.generate_samples(
        n_samples=args.samples,
        normal_ratio=args.normal_ratio
    )
    
    # Save to CSV
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df_synthetic.to_csv(args.output, index=False)
    
    print(f"\n✅ Dataset saved to: {args.output}")
    print(f"   Shape: {df_synthetic.shape}")
    print(f"   Size: {os.path.getsize(args.output) / 1024 / 1024:.2f} MB")
    
    print("\n" + "="*70)
    print("  Generation complete! 🎉")
    print("="*70)
    print(f"\nNext steps:")
    print(f"  1. Validate data: python scripts/validate_dataset.py --input {args.output}")
    print(f"  2. Use for VLM training pipeline")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
