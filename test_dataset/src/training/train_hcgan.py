"""
Phase 4.1 - HC-GAN Training Script
Train HC-GAN for 500 epochs with curriculum learning

Features:
- 4-stage curriculum learning
- Real machine profile conditioning
- Checkpoint every 10 epochs
- Training progress monitoring
- CUDA GPU acceleration
"""

import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import json
from typing import Dict, List, Tuple
import sys
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.generator import HCGANGenerator
from models.discriminator import HCGANDiscriminator
from models.trainer import HCGANTrainer
from training.callbacks import (
    ModelCheckpoint, LossLogger, 
    EarlyStopping, ValidationCallback
)


class MachineProfileDataset(Dataset):
    """
    Dataset that loads machine profiles and generates conditioning information.
    """
    
    def __init__(self, profile_dir: str, num_samples: int = 10000):
        """
        Args:
            profile_dir: Directory containing machine profile JSON files
            num_samples: Number of synthetic samples to generate per epoch
        """
        self.profile_dir = Path(profile_dir)
        self.num_samples = num_samples
        
        # Load all machine profiles
        self.profiles = self._load_profiles()
        self.machine_names = list(self.profiles.keys())
    
    def _load_profiles(self) -> Dict:
        """Load all JSON profiles from directory."""
        profiles = {}
        
        profile_files = list(self.profile_dir.glob("*.json"))
        
        for profile_path in profile_files:
            try:
                with open(profile_path, 'r') as f:
                    profile = json.load(f)
                    machine_id = profile.get('machine_id', profile_path.stem)
                    profiles[machine_id] = profile
            except Exception as e:
                print(f"⚠️  Error loading {profile_path}: {e}")
                continue
        
        return profiles
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Generate random conditioning for training sample.
        
        Returns:
            Dictionary with:
            - category: Machine category index
            - machine_id: Machine ID index
            - failure_mode: Failure mode index
            - context: Contextual features (10D)
            - profile: Profile features (varies by machine)
        """
        # Randomly select a machine
        machine_name = np.random.choice(self.machine_names)
        profile = self.profiles[machine_name]
        
        # Get machine metadata
        category = profile.get('category', 'unknown')
        
        # Map categories to indices
        category_map = {
            'cnc_machine': 0,
            'robot_arm': 1, 
            'conveyor_belt': 2,
            'compressor': 3,
            'pump': 4,
            'turbofan': 5,
            'transformer': 6
        }
        category_idx = category_map.get(category, 0)
        
        # Machine ID (index in machine list)
        machine_idx = self.machine_names.index(machine_name)
        
        # Random failure mode (0=normal, 1-5=various failures)
        failure_idx = np.random.randint(0, 6)
        
        # Random contextual features (normalized 0-1)
        context = np.random.rand(10).astype(np.float32)
        
        # Extract baseline features from profile
        baselines = profile.get('baseline_ranges', {})
        
        # 47 sensor names for full sensor data
        sensor_names = [
            'motor_current', 'voltage', 'power_consumption',
            'temperature_motor', 'temperature_bearing', 'temperature_ambient',
            'vibration_x', 'vibration_y', 'vibration_z', 'vibration_rms',
            'spindle_speed', 'feed_rate', 'cutting_force',
            'acoustic_emission', 'pressure', 'flow_rate',
            'humidity', 'cycle_time', 'position_x', 'position_y', 'position_z'
        ]
        
        # Extend to 47 sensors
        while len(sensor_names) < 47:
            sensor_names.append(f'sensor_{len(sensor_names)}')
        
        # Create 20-dimensional profile feature vector (baselines summary)
        # These are the key baseline statistics that define the machine
        profile_features = []
        profile_sensor_keys = [
            'vibration_rms', 'vibration_x', 'vibration_y', 'vibration_z',  # 4 vibration
            'temperature_motor', 'temperature_bearing', 'temperature_ambient', 'temperature_ambient',  # 4 temp (duplicate last)
            'motor_current', 'voltage', 'power_consumption',  # 3 electrical
            'spindle_speed',  # 1 speed
            'acoustic_emission',  # 1 acoustic
            'pressure', 'pressure',  # 2 pressure (duplicate)
            'flow_rate', 'flow_rate', 'flow_rate',  # 3 flow (duplicate)
            'power_consumption', 'motor_current'  # 2 efficiency (reuse)
        ]
        
        for sensor in profile_sensor_keys:
            if sensor in baselines:
                baseline = baselines[sensor]
                mean_val = (baseline['min'] + baseline['max']) / 2
                profile_features.append(mean_val)
            else:
                profile_features.append(0.5)  # Default
        
        profile_features = np.array(profile_features, dtype=np.float32)
        
        # Generate realistic sensor data based on baselines
        sensor_data = []
        for i in range(47):
            if i < len(sensor_names):
                sensor = sensor_names[i]
                if sensor in baselines:
                    baseline = baselines[sensor]
                    # Add some noise around baseline
                    value = np.random.uniform(baseline['min'], baseline['max'])
                    sensor_data.append(value)
                else:
                    sensor_data.append(np.random.randn() * 0.1 + 0.5)
            else:
                sensor_data.append(np.random.randn() * 0.1 + 0.5)
        
        sensor_data = np.array(sensor_data, dtype=np.float32)
        
        # Add 10 contextual features for total of 57
        full_data = np.concatenate([sensor_data, context])
        
        return {
            'data': torch.from_numpy(full_data),
            'category_idx': torch.tensor(category_idx, dtype=torch.long),
            'machine_idx': torch.tensor(machine_idx, dtype=torch.long),
            'failure_idx': torch.tensor(failure_idx, dtype=torch.long),
            'severity': torch.tensor(failure_idx / 5.0, dtype=torch.float32),  # Normalize 0-1
            'context': torch.from_numpy(context),
            'profile': torch.from_numpy(profile_features)
        }


def create_dataloaders(profile_dir: str, 
                       batch_size: int = 32,
                       num_samples: int = 10000) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders.
    
    Args:
        profile_dir: Directory with machine profiles
        batch_size: Batch size
        num_samples: Samples per epoch
        
    Returns:
        (train_loader, val_loader)
    """
    # Training dataset
    train_dataset = MachineProfileDataset(
        profile_dir=profile_dir,
        num_samples=num_samples
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Windows doesn't support multiprocessing well
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Validation dataset (smaller)
    val_dataset = MachineProfileDataset(
        profile_dir=profile_dir,
        num_samples=num_samples // 10
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, val_loader


def main():
    """Main training function."""
    
    print("\n🚀 HC-GAN PHASE 4.1 - FULL TRAINING\n")
    
    # Get project root
    project_root = Path(__file__).parent.parent.parent
    
    # Configuration
    config = {
        'num_epochs': 500,
        'batch_size': 32,
        'samples_per_epoch': 10000,
        'checkpoint_every': 10,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'profile_dir': str(project_root / 'data/real_machines/profiles'),
        'checkpoint_dir': str(project_root / 'checkpoints'),
        'log_dir': str(project_root / 'logs'),
    }
    
    # Create directories
    Path(config['checkpoint_dir']).mkdir(exist_ok=True, parents=True)
    Path(config['log_dir']).mkdir(exist_ok=True, parents=True)
    
    # Auto-resume from latest checkpoint if it exists
    checkpoint_dir = Path(config['checkpoint_dir'])
    checkpoint_files = list(checkpoint_dir.glob('checkpoint_epoch_*.pth'))
    
    if checkpoint_files:
        # Sort by epoch number (not alphabetically!)
        def get_epoch_num(path):
            try:
                return int(path.stem.split('_')[-1])
            except:
                return 0
        
        checkpoint_files.sort(key=get_epoch_num)
        latest_checkpoint = checkpoint_files[-1]
        config['resume_from'] = str(latest_checkpoint)
        print(f"🔄 Found existing checkpoint: {latest_checkpoint.name}")
        print(f"   Will resume training from this point")
    else:
        config['resume_from'] = None
        print(f"🆕 No existing checkpoints found")
        print(f"   Starting fresh training from epoch 1")
    
    # Check GPU
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {device_name} | Epochs: {config['num_epochs']} | Batch: {config['batch_size']}")
    
    # Load machine profiles
    profile_dir = Path(config['profile_dir'])
    if not profile_dir.exists():
        print(f"❌ Profile directory not found: {profile_dir}")
        print("   Please ensure machine profiles are in data/real_machines/profiles/")
        return
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        profile_dir=str(profile_dir),
        batch_size=config['batch_size'],
        num_samples=config['samples_per_epoch']
    )
    
    # Initialize models
    generator = HCGANGenerator()
    discriminator = HCGANDiscriminator()
    
    # Setup callbacks
    callbacks = [
        ModelCheckpoint(
            checkpoint_dir=config['checkpoint_dir'],
            save_frequency=config['checkpoint_every'],
            save_best_only=False,
            monitor='G/loss_total',
            mode='min',
            verbose=False
        ),
        LossLogger(
            log_dir=config['log_dir'],
            log_frequency=100  # Only log every 100 batches (less terminal output)
        )
        # Removed EarlyStopping - let it train full 500 epochs
        # Removed ValidationCallback - causes gradient issues
    ]
    
    trainer = HCGANTrainer(
        generator=generator,
        discriminator=discriminator,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        device=config['device'],
        use_curriculum=True,
        callbacks=callbacks
    )
    
    # Resume from checkpoint if specified
    if config.get('resume_from') and Path(config['resume_from']).exists():
        print(f"📂 Resuming from checkpoint: {config['resume_from']}")
        trainer.load_checkpoint(config['resume_from'])
        start_epoch = trainer.current_epoch + 1
        print(f"   Resuming from epoch {start_epoch}")
    else:
        start_epoch = 1
    
    try:
        # Train from start_epoch to num_epochs
        remaining_epochs = config['num_epochs'] - (start_epoch - 1)
        print(f"   Training {remaining_epochs} more epochs ({start_epoch} → {config['num_epochs']})\n")
        trainer.train(num_epochs=config['num_epochs'])
        
        print("\n✅ TRAINING COMPLETE! Next: validation suite")
        
    except KeyboardInterrupt:
        print()
        print("⚠️  Training interrupted by user")
        print(f"   Progress saved at epoch {trainer.current_epoch}")
        
    except Exception as e:
        print()
        print(f"❌ Training failed with error:")
        print(f"   {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
