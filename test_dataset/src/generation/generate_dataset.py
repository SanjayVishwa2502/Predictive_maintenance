"""
Generate synthetic predictive maintenance dataset using trained HC-GAN
Phase 4.3: Dataset Generation
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
from tqdm import tqdm
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.generator import HCGANGenerator
from models.embeddings import CategoryEmbedding, MachineEmbedding, FailureEmbedding, ContextEncoder, ProfileEncoder
from utils.profile_loader import ProfileLoader

class DatasetGenerator:
    """Generate synthetic dataset from trained HC-GAN"""
    
    def __init__(self, checkpoint_path, profiles_dir):
        """
        Args:
            checkpoint_path: Path to trained model checkpoint
            profiles_dir: Directory containing machine profiles
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load profiles
        self.profile_loader = ProfileLoader(profiles_dir)
        self.machines = self.profile_loader.list_available_profiles()
        
        print(f"[*] Loading trained model from {checkpoint_path}")
        print(f"[*] Found {len(self.machines)} machine profiles")
        print(f"[*] Using device: {self.device}")
        
        # Initialize model components
        self._init_model()
        
        # Load checkpoint
        self._load_checkpoint(checkpoint_path)
        
        self.generator.eval()
        
    def _init_model(self):
        """Initialize generator and embeddings"""
        # Categories (11 total)
        self.categories = [
            'motor', 'pump', 'fan', 'compressor', 'conveyor',
            'robot', 'cnc', 'hydraulic', 'transformer', 'cooling_tower', 'multi_modal'
        ]
        
        # Failure modes (14 total)
        self.failure_modes = [
            'normal', 'bearing_outer_race', 'bearing_inner_race', 'bearing_ball',
            'unbalance', 'misalignment', 'looseness', 'electrical_fault',
            'lubrication_failure', 'overheating', 'cavitation', 'seal_failure',
            'blade_damage', 'motor_fault'
        ]
        
        # Initialize generator (includes all embeddings internally)
        self.generator = HCGANGenerator(
            noise_dim=128,
            num_categories=len(self.categories),
            num_machines=len(self.machines),
            num_failure_modes=len(self.failure_modes),
            context_dim=10,
            profile_dim=20,
            output_dim=57
        ).to(self.device)
        
    def _load_checkpoint(self, checkpoint_path):
        """Load trained model weights"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Generator contains all embeddings internally
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        
        epoch = checkpoint.get('epoch', 'unknown')
        print(f"[OK] Loaded checkpoint from epoch {epoch}")
        
    def generate_samples(self, num_samples, normal_ratio=0.7, output_path=None, checkpoint_path=None):
        """
        Generate synthetic dataset
        
        Args:
            num_samples: Total number of samples to generate
            normal_ratio: Ratio of normal samples (0.7 = 70% normal, 30% fault)
            output_path: Path to save generated dataset (CSV)
            checkpoint_path: Path to checkpoint (for metadata)
            
        Returns:
            DataFrame with generated samples
        """
        print(f"\n[*] Generating {num_samples:,} synthetic samples...")
        print(f"    Normal ratio: {normal_ratio:.1%}")
        
        all_samples = []
        
        with torch.no_grad():
            for _ in tqdm(range(num_samples), desc="Generating"):
                # Random machine selection
                machine_idx = np.random.randint(0, len(self.machines))
                machine_id = self.machines[machine_idx]
                profile = self.profile_loader.load_profile(machine_id)
                
                # Category from profile (map specific to broad category)
                category = profile['category'].lower()
                category_idx = self._map_category(category)
                
                # Failure mode selection (based on normal_ratio)
                if np.random.random() < normal_ratio:
                    failure_idx = 0  # normal
                    severity = 0.0
                else:
                    failure_idx = np.random.randint(1, len(self.failure_modes))
                    severity = np.random.uniform(1.0, 10.0)
                
                # Generate context
                context = self._generate_context(profile)
                
                # Get profile features
                profile_features = self._extract_profile_features(profile)
                
                # Generate sample
                sample_data = self._generate_single_sample(
                    category_idx, machine_idx, failure_idx,
                    severity, context, profile_features
                )
                
                # Create record
                record = {
                    'machine_id': machine_id,
                    'category': category,
                    'failure_mode': self.failure_modes[failure_idx],
                    'severity': severity,
                    'load_percent': context[0],
                    'ambient_temp': context[1],
                    'humidity': context[2],
                    'operating_hours': context[3],
                    'age_years': context[4],
                    'maintenance_hours': context[5],
                    'startup_time': context[6],
                    'vibration_history': context[7],
                    'temp_history': context[8],
                    'load_changes': context[9]
                }
                
                # Add sensor data with descriptive names
                sensor_names = [
                    'vibration_x_axis', 'vibration_y_axis', 'vibration_z_axis',
                    'vibration_rms', 'vibration_peak_to_peak', 'vibration_velocity', 'vibration_acceleration',
                    'temperature_bearing_de', 'temperature_bearing_nde', 'temperature_winding',
                    'temperature_casing', 'temperature_oil', 'temperature_ambient', 'temperature_coolant',
                    'current_phase_a', 'current_phase_b', 'current_phase_c',
                    'voltage', 'power_kw', 'power_factor',
                    'acoustic_ultrasound', 'acoustic_emission', 'acoustic_noise_db', 'acoustic_frequency_spectrum',
                    'pressure_inlet', 'pressure_outlet', 'pressure_differential', 'pressure_hydraulic',
                    'flow_rate', 'flow_velocity', 'flow_mass',
                    'displacement_shaft', 'displacement_bearing_clearance', 'displacement_rotor_position',
                    'speed_rpm', 'speed_angular_velocity',
                    'torque', 'force_axial',
                    'oil_viscosity', 'oil_contamination', 'oil_moisture',
                    'environment_humidity', 'environment_temperature', 'environment_pressure',
                    'performance_efficiency', 'performance_index', 'performance_health_score'
                ]
                
                for i, sensor_name in enumerate(sensor_names):
                    record[sensor_name] = sample_data[i]
                
                all_samples.append(record)
        
        # Create DataFrame
        df = pd.DataFrame(all_samples)
        
        # Save if output path provided
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
            print(f"[OK] Saved dataset to {output_path}")
            print(f"     Size: {len(df):,} samples, {len(df.columns)} features")
            
            # Save metadata
            metadata = {
                'generated_at': datetime.now().isoformat(),
                'num_samples': len(df),
                'num_features': len(df.columns),
                'normal_ratio': normal_ratio,
                'machines': self.machines,
                'categories': self.categories,
                'failure_modes': self.failure_modes,
                'checkpoint': str(checkpoint_path)
            }
            
            metadata_path = output_path.parent / f"{output_path.stem}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"[OK] Saved metadata to {metadata_path}")
        
        return df
    
    def _map_category(self, specific_category):
        """Map specific category to broad category index"""
        category_lower = specific_category.lower()
        
        # Mapping rules
        if 'motor' in category_lower:
            return self.categories.index('motor')
        elif 'pump' in category_lower:
            return self.categories.index('pump')
        elif 'fan' in category_lower or 'blower' in category_lower:
            return self.categories.index('fan')
        elif 'compressor' in category_lower:
            return self.categories.index('compressor')
        elif 'conveyor' in category_lower:
            return self.categories.index('conveyor')
        elif 'robot' in category_lower:
            return self.categories.index('robot')
        elif 'cnc' in category_lower or 'lathe' in category_lower or 'mill' in category_lower:
            return self.categories.index('cnc')
        elif 'hydraulic' in category_lower or 'press' in category_lower:
            return self.categories.index('hydraulic')
        elif 'transformer' in category_lower:
            return self.categories.index('transformer')
        elif 'cooling' in category_lower or 'tower' in category_lower:
            return self.categories.index('cooling_tower')
        else:
            return self.categories.index('multi_modal')
    
    def _generate_context(self, profile):
        """Generate realistic operating context"""
        # Load distribution (0-100%)
        load_percent = np.random.uniform(25, 100)
        
        # Ambient conditions
        ambient_temp = np.random.uniform(15, 35)  # °C
        humidity = np.random.uniform(30, 80)  # %
        
        # Operating history
        operating_hours = np.random.uniform(100, 50000)
        age_years = np.random.uniform(0.5, 20)
        maintenance_hours = np.random.uniform(0, 5000)
        
        # Startup time (cold start vs warm)
        startup_time = np.random.uniform(0, 120)  # minutes since startup
        
        # Historical trends
        vibration_history = np.random.uniform(0.8, 1.2)
        temp_history = np.random.uniform(0.9, 1.1)
        load_changes = np.random.uniform(0, 20)  # changes per hour
        
        return np.array([
            load_percent, ambient_temp, humidity,
            operating_hours, age_years, maintenance_hours,
            startup_time, vibration_history, temp_history, load_changes
        ], dtype=np.float32)
    
    def _extract_profile_features(self, profile):
        """Extract 20-dim baseline summary from profile"""
        baseline = profile.get('baseline_normal', {})
        specs = profile.get('specifications', {})
        
        features = []
        
        # Vibration baseline (1)
        vib = baseline.get('vibration_rms', {})
        features.append(vib.get('typical', 1.0))
        
        # Temperature baselines (4)
        features.append(baseline.get('bearing_temp_de', {}).get('typical', 50))
        features.append(baseline.get('bearing_temp_nde', {}).get('typical', 50))
        features.append(baseline.get('winding_temp', {}).get('typical', 70))
        features.append(baseline.get('casing_temp', {}).get('typical', 40))
        
        # Current/load baselines (4)
        features.append(baseline.get('current_25pct_load', 3.0))
        features.append(baseline.get('current_50pct_load', 6.0))
        features.append(baseline.get('current_75pct_load', 9.0))
        features.append(baseline.get('current_100pct_load', 12.0))
        
        # Power/speed (2)
        features.append(specs.get('power_rating_kw', 10.0))
        features.append(specs.get('rated_speed_rpm', 1500.0) / 3600.0)  # normalize
        
        # Efficiency and frame (2)
        features.append(baseline.get('efficiency_100pct', 0.9))
        features.append(specs.get('weight_kg', 100.0) / 1000.0)  # normalize
        
        # Bearing specs (2)
        features.append(1.0)  # bearing type encoding
        features.append(1.0)  # bearing size encoding
        
        # Fault progression (2)
        features.append(240.0)  # typical fault progression hours
        features.append(3.0)  # typical vibration multiplier
        
        # Machine age/condition (1)
        features.append(1.0)  # normalized machine condition factor
        
        # Reserved (2)
        features.extend([0.0, 0.0])
        
        return np.array(features[:20], dtype=np.float32)
    
    def _generate_single_sample(self, category_idx, machine_idx, failure_idx,
                                severity, context, profile_features):
        """Generate single sample using trained generator"""
        # Noise
        noise = torch.randn(1, 128, device=self.device)
        
        # Conditioning indices
        category_idx_t = torch.tensor([category_idx], device=self.device, dtype=torch.long)
        machine_idx_t = torch.tensor([machine_idx], device=self.device, dtype=torch.long)
        failure_idx_t = torch.tensor([failure_idx], device=self.device, dtype=torch.long)
        severity_t = torch.tensor([severity], device=self.device)
        
        # Context and profile
        context_t = torch.from_numpy(context).unsqueeze(0).to(self.device)
        profile_t = torch.from_numpy(profile_features).unsqueeze(0).to(self.device)
        
        # Generate (generator handles embedding internally)
        generated = self.generator(
            noise, category_idx_t, machine_idx_t, failure_idx_t,
            severity_t, context_t, profile_t
        )
        
        # Return first 47 features (sensors)
        return generated[0, :47].cpu().numpy()


def split_dataset(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """
    Split dataset into train/val/test with stratification on failure_mode
    
    Args:
        df: Full dataset
        train_ratio: Training set ratio (default 0.7)
        val_ratio: Validation set ratio (default 0.15)
        test_ratio: Test set ratio (default 0.15)
        random_state: Random seed for reproducibility
        
    Returns:
        (train_df, val_df, test_df)
    """
    from sklearn.model_selection import train_test_split
    
    # First split: train vs (val+test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df['failure_mode'],
        random_state=random_state
    )
    
    # Second split: val vs test
    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_ratio_adjusted),
        stratify=temp_df['failure_mode'],
        random_state=random_state
    )
    
    return train_df, val_df, test_df


def main():
    """Generate synthetic dataset with train/val/test splits in Parquet format"""
    
    # Configuration - use project root
    project_root = Path(__file__).parent.parent.parent
    checkpoint_path = project_root / 'checkpoints/checkpoint_epoch_500.pth'
    profiles_dir = project_root / 'data/real_machines/profiles'
    output_dir = project_root / 'data/synthetic_dataset'
    
    # Check if checkpoint exists
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("   Using latest_model.pth instead...")
        checkpoint_path = project_root / 'checkpoints/latest_model.pth'
    
    # Initialize generator
    generator = DatasetGenerator(checkpoint_path, profiles_dir)
    
    # Generate full dataset (no output path - we'll split first)
    print("\n" + "="*60)
    print("SYNTHETIC DATASET GENERATION")
    print("="*60)
    
    df = generator.generate_samples(
        num_samples=100000,
        normal_ratio=0.7,
        output_path=None,  # Don't save yet
        checkpoint_path=checkpoint_path
    )
    
    # Split into train/val/test
    print("\n[*] Splitting dataset into train/val/test (70%/15%/15%)...")
    train_df, val_df, test_df = split_dataset(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save complete dataset first
    full_path = output_dir / 'full_dataset.parquet'
    
    print(f"\n[*] Saving complete dataset as Parquet...")
    try:
        df.to_parquet(full_path, index=False, compression='snappy', engine='pyarrow')
        print(f"    Successfully saved full dataset with snappy compression")
    except Exception as e:
        print(f"    Snappy compression failed: {e}")
        print(f"    Trying without compression...")
        df.to_parquet(full_path, index=False, compression=None, engine='pyarrow')
        print(f"    Successfully saved full dataset without compression")
    
    # Save as split Parquet files
    train_path = output_dir / 'train.parquet'
    val_path = output_dir / 'val.parquet'
    test_path = output_dir / 'test.parquet'
    
    print(f"\n[*] Saving train/val/test splits as Parquet...")
    try:
        # Try with snappy compression
        train_df.to_parquet(train_path, index=False, compression='snappy', engine='pyarrow')
        val_df.to_parquet(val_path, index=False, compression='snappy', engine='pyarrow')
        test_df.to_parquet(test_path, index=False, compression='snappy', engine='pyarrow')
        print(f"    Successfully saved with snappy compression")
    except Exception as e:
        print(f"    Snappy compression failed: {e}")
        print(f"    Trying without compression...")
        # Fallback: no compression
        train_df.to_parquet(train_path, index=False, compression=None, engine='pyarrow')
        val_df.to_parquet(val_path, index=False, compression=None, engine='pyarrow')
        test_df.to_parquet(test_path, index=False, compression=None, engine='pyarrow')
        print(f"    Successfully saved without compression")
    
    # Summary statistics
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    print(f"Total samples: {len(df):,}")
    print(f"  • Train: {len(train_df):,} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  • Val:   {len(val_df):,} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  • Test:  {len(test_df):,} ({len(test_df)/len(df)*100:.1f}%)")
    
    print(f"\nCategory distribution (overall):")
    print(df['category'].value_counts())
    print(f"\nFailure mode distribution (overall):")
    print(df['failure_mode'].value_counts())
    print(f"\nMachine distribution (overall):")
    print(df['machine_id'].value_counts())
    
    # Save metadata
    metadata = {
        'generated_at': datetime.now().isoformat(),
        'total_samples': len(df),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'num_features': len(df.columns),
        'normal_ratio': 0.7,
        'machines': generator.machines,
        'categories': generator.categories,
        'failure_modes': generator.failure_modes,
        'checkpoint': str(checkpoint_path),
        'format': 'parquet',
        'compression': 'snappy',
        'split_ratios': {'train': 0.7, 'val': 0.15, 'test': 0.15},
        'stratified_by': 'failure_mode'
    }
    
    metadata_path = output_dir / 'dataset_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Print summary
    print("\n[OK] Dataset generation complete!")
    print(f"\n[*] Files saved:")
    print(f"    - Full dataset: {full_path} ({len(df):,} samples)")
    print(f"    - Train: {train_path} ({len(train_df):,} samples)")
    print(f"    - Val:   {val_path} ({len(val_df):,} samples)")
    print(f"    - Test:  {test_path} ({len(test_df):,} samples)")
    print(f"    - Metadata: {metadata_path}")
    
    print("\n[*] Next: Run validation suite with:")
    print("    python validate.py")


if __name__ == '__main__':
    main()
