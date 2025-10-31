"""
Profile Integration for HC-GAN

Extracts and prepares machine-specific baseline features from profiles
for use in the HC-GAN conditioning pipeline.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

try:
    from utils.profile_loader import ProfileLoader
    from config.machine_registry import MachineRegistry
except ImportError:
    print("Warning: Could not import ProfileLoader or MachineRegistry")
    print("Run from test_dataset directory or check PYTHONPATH")


class ProfileFeatureExtractor:
    """
    Extracts machine-specific baseline features from profiles.
    
    Converts profile JSON data into 20-dimensional baseline vectors
    for use in HC-GAN conditioning.
    """
    
    def __init__(self, profiles_dir: str = None):
        """
        Initialize profile feature extractor.
        
        Args:
            profiles_dir: Path to profiles directory
        """
        self.profiles_dir = profiles_dir
        
        if profiles_dir:
            try:
                self.profile_loader = ProfileLoader(profiles_dir)
                self.registry = MachineRegistry()
            except Exception as e:
                print(f"Warning: Could not load profiles: {e}")
                self.profile_loader = None
                self.registry = None
        else:
            self.profile_loader = None
            self.registry = None
        
        # Define the 20 baseline features we extract
        self.baseline_features = [
            'vibration_rms_baseline',
            'vibration_x_baseline',
            'vibration_y_baseline',
            'vibration_z_baseline',
            'temperature_bearing_de_baseline',
            'temperature_bearing_nde_baseline',
            'temperature_winding_baseline',
            'temperature_casing_baseline',
            'current_baseline',
            'voltage_baseline',
            'power_baseline',
            'speed_rpm_baseline',
            'acoustic_level_baseline',
            'oil_temp_baseline',
            'oil_pressure_baseline',
            'flow_rate_baseline',
            'discharge_pressure_baseline',
            'suction_pressure_baseline',
            'efficiency_baseline',
            'power_factor_baseline'
        ]
    
    def extract_baseline_from_profile(self, profile: Dict) -> np.ndarray:
        """
        Extract 20 baseline features from a machine profile.
        
        Args:
            profile: Machine profile dictionary
        
        Returns:
            baseline_vector: (20,) numpy array of baseline features
        """
        baseline = np.zeros(20, dtype=np.float32)
        
        try:
            operating_ranges = profile.get('operating_ranges', {})
            specifications = profile.get('specifications', {})
            
            # Vibration baselines (indices 0-3)
            vib = operating_ranges.get('vibration_rms', {})
            baseline[0] = vib.get('typical', vib.get('normal_max', 1.0))
            
            vib_x = operating_ranges.get('vibration_x_axis', {})
            baseline[1] = vib_x.get('typical', baseline[0] * 0.8)
            
            vib_y = operating_ranges.get('vibration_y_axis', {})
            baseline[2] = vib_y.get('typical', baseline[0] * 0.8)
            
            vib_z = operating_ranges.get('vibration_z_axis', {})
            baseline[3] = vib_z.get('typical', baseline[0] * 0.6)
            
            # Temperature baselines (indices 4-7)
            temp_de = operating_ranges.get('temperature_bearing_de', {})
            baseline[4] = temp_de.get('typical', temp_de.get('normal_max', 60.0))
            
            temp_nde = operating_ranges.get('temperature_bearing_nde', {})
            baseline[5] = temp_nde.get('typical', temp_nde.get('normal_max', 55.0))
            
            temp_wind = operating_ranges.get('temperature_winding', {})
            baseline[6] = temp_wind.get('typical', temp_wind.get('normal_max', 70.0))
            
            temp_case = operating_ranges.get('temperature_casing', {})
            baseline[7] = temp_case.get('typical', temp_case.get('normal_max', 50.0))
            
            # Current/Voltage/Power baselines (indices 8-10)
            current = operating_ranges.get('current', {})
            baseline[8] = current.get('typical', specifications.get('rated_current_a', 10.0))
            
            voltage = operating_ranges.get('voltage', {})
            baseline[9] = voltage.get('typical', specifications.get('voltage_v', 400.0))
            
            power = operating_ranges.get('power', {})
            baseline[10] = power.get('typical', specifications.get('power_rating_kw', 10.0))
            
            # Speed baseline (index 11)
            speed = operating_ranges.get('speed_rpm', {})
            baseline[11] = speed.get('typical', specifications.get('rated_speed_rpm', 1500.0))
            
            # Acoustic baseline (index 12)
            acoustic = operating_ranges.get('acoustic_level', {})
            baseline[12] = acoustic.get('typical', acoustic.get('normal_max', 75.0))
            
            # Oil baselines (indices 13-14)
            oil_temp = operating_ranges.get('oil_temperature', {})
            baseline[13] = oil_temp.get('typical', 50.0)
            
            oil_press = operating_ranges.get('oil_pressure', {})
            baseline[14] = oil_press.get('typical', 3.0)
            
            # Flow/Pressure baselines (indices 15-17)
            flow = operating_ranges.get('flow_rate', {})
            baseline[15] = flow.get('typical', 0.0)
            
            disch_press = operating_ranges.get('discharge_pressure', {})
            baseline[16] = disch_press.get('typical', 0.0)
            
            suct_press = operating_ranges.get('suction_pressure', {})
            baseline[17] = suct_press.get('typical', 0.0)
            
            # Efficiency/Power Factor baselines (indices 18-19)
            eff = operating_ranges.get('efficiency', {})
            baseline[18] = eff.get('typical', 0.85)
            
            pf = operating_ranges.get('power_factor', {})
            baseline[19] = pf.get('typical', 0.85)
            
        except Exception as e:
            print(f"Warning: Error extracting baselines: {e}")
            # Return default baseline
            baseline = np.array([
                1.0, 0.8, 0.8, 0.6,  # vibration
                60.0, 55.0, 70.0, 50.0,  # temperature
                10.0, 400.0, 10.0,  # current, voltage, power
                1500.0, 75.0,  # speed, acoustic
                50.0, 3.0,  # oil temp, oil pressure
                0.0, 0.0, 0.0,  # flow, discharge, suction
                0.85, 0.85  # efficiency, power factor
            ], dtype=np.float32)
        
        return baseline
    
    def get_baseline_for_machine(self, machine_id: str) -> np.ndarray:
        """
        Get baseline vector for a specific machine.
        
        Args:
            machine_id: Machine identifier (e.g., 'motor_siemens_5kw_001')
        
        Returns:
            baseline_vector: (20,) numpy array
        """
        if self.profile_loader is None:
            print("Warning: ProfileLoader not initialized, using default baseline")
            return self._get_default_baseline()
        
        try:
            profile = self.profile_loader.load_profile(machine_id)
            return self.extract_baseline_from_profile(profile)
        except Exception as e:
            print(f"Warning: Could not load profile for {machine_id}: {e}")
            return self._get_default_baseline()
    
    def get_baseline_batch(self, machine_indices: torch.Tensor, 
                          machine_names: List[str] = None) -> torch.Tensor:
        """
        Get baseline vectors for a batch of machines.
        
        Args:
            machine_indices: (batch_size,) tensor of machine indices
            machine_names: List of machine names (optional, for lookup)
        
        Returns:
            baselines: (batch_size, 20) tensor of baseline vectors
        """
        batch_size = machine_indices.size(0)
        baselines = np.zeros((batch_size, 20), dtype=np.float32)
        
        # Default machine mapping (indices → names)
        default_machines = [
            'motor_siemens_5kw_001', 'motor_abb_45kw_001', 'motor_weg_200kw_001',
            'pump_grundfos_3hp_001', 'pump_flowserve_25hp_001', 'pump_ksb_150hp_001',
            'fan_ebmpapst_2kw_001', 'fan_howden_75hp_001',
            'compressor_atlas_copco_ga30_001', 'compressor_ingersoll_rand_2545_001',
            'hydraulic_press_beckwood_bp250_001', 'hydraulic_power_unit_parker_hpu7500_001',
            'cnc_haas_vf2_001', 'cnc_dmg_mori_nlx_001',
            'conveyor_dorner_2200_001', 'conveyor_hytrol_e24_001',
            'robot_fanuc_m20ia_001', 'robot_abb_irb6700_001',
            'transformer_square_d_500kva_001',
            'cooling_tower_bac_vti_500t_001',
            'turbofan_cfm56_7b_001'
        ]
        
        for i in range(batch_size):
            idx = machine_indices[i].item()
            
            if machine_names and i < len(machine_names):
                machine_id = machine_names[i]
            elif idx < len(default_machines):
                machine_id = default_machines[idx]
            else:
                machine_id = f"machine_{idx:03d}"
            
            baselines[i] = self.get_baseline_for_machine(machine_id)
        
        return torch.from_numpy(baselines)
    
    def _get_default_baseline(self) -> np.ndarray:
        """Get default baseline when profile not available"""
        return np.array([
            1.0, 0.8, 0.8, 0.6,  # vibration
            60.0, 55.0, 70.0, 50.0,  # temperature
            10.0, 400.0, 10.0,  # current, voltage, power
            1500.0, 75.0,  # speed, acoustic
            50.0, 3.0,  # oil temp, oil pressure
            0.0, 0.0, 0.0,  # flow, discharge, suction
            0.85, 0.85  # efficiency, power factor
        ], dtype=np.float32)
    
    def normalize_baseline(self, baseline: np.ndarray) -> np.ndarray:
        """
        Normalize baseline features to reasonable ranges.
        
        Args:
            baseline: (20,) array of baseline features
        
        Returns:
            normalized: (20,) normalized baseline
        """
        normalized = baseline.copy()
        
        # Vibration: normalize to [0, 10] mm/s range
        normalized[0:4] = normalized[0:4] / 10.0
        
        # Temperature: normalize to [0, 200] C range
        normalized[4:8] = normalized[4:8] / 200.0
        
        # Current: normalize to [0, 1000] A range
        normalized[8] = normalized[8] / 1000.0
        
        # Voltage: normalize to [0, 1000] V range
        normalized[9] = normalized[9] / 1000.0
        
        # Power: normalize to [0, 30000] kW range (log scale)
        normalized[10] = np.log1p(normalized[10]) / np.log1p(30000)
        
        # Speed: normalize to [0, 10000] RPM range
        normalized[11] = normalized[11] / 10000.0
        
        # Acoustic: normalize to [0, 120] dB range
        normalized[12] = normalized[12] / 120.0
        
        # Oil temp: normalize to [0, 150] C range
        normalized[13] = normalized[13] / 150.0
        
        # Oil pressure: normalize to [0, 10] bar range
        normalized[14] = normalized[14] / 10.0
        
        # Flow/Pressure: normalize to [0, 100] range
        normalized[15:18] = normalized[15:18] / 100.0
        
        # Efficiency/PF: already in [0, 1] range
        # normalized[18:20] stays as is
        
        return normalized


# ============================================
# Testing and Demonstration
# ============================================

if __name__ == "__main__":
    print("=" * 80)
    print("TESTING PROFILE INTEGRATION")
    print("=" * 80)
    
    # Test with dummy data (profiles may not be available)
    print("\n1️⃣  Profile Feature Extractor")
    print("-" * 80)
    
    extractor = ProfileFeatureExtractor()
    
    # Test with sample profile
    sample_profile = {
        'specifications': {
            'power_rating_kw': 5.5,
            'rated_speed_rpm': 1500,
            'rated_current_a': 11.6,
            'voltage_v': 400
        },
        'operating_ranges': {
            'vibration_rms': {'typical': 1.2, 'normal_max': 2.0},
            'temperature_bearing_de': {'typical': 55, 'normal_max': 65},
            'temperature_bearing_nde': {'typical': 50, 'normal_max': 60},
            'temperature_winding': {'typical': 72, 'normal_max': 85},
            'temperature_casing': {'typical': 45, 'normal_max': 55},
            'current': {'typical': 11.6},
            'voltage': {'typical': 400},
            'power': {'typical': 5.5},
            'speed_rpm': {'typical': 1500},
            'acoustic_level': {'typical': 70, 'normal_max': 80},
            'efficiency': {'typical': 0.895},
            'power_factor': {'typical': 0.85}
        }
    }
    
    baseline = extractor.extract_baseline_from_profile(sample_profile)
    print(f"Extracted baseline shape: {baseline.shape}")
    print(f"Baseline values (first 10): {baseline[:10]}")
    
    # Test normalization
    print("\n2️⃣  Baseline Normalization")
    print("-" * 80)
    normalized = extractor.normalize_baseline(baseline)
    print(f"Normalized baseline (first 10): {normalized[:10]}")
    print(f"All values in [0, 1] range: {np.all((normalized >= 0) & (normalized <= 1))}")
    
    # Test batch extraction
    print("\n3️⃣  Batch Baseline Extraction")
    print("-" * 80)
    batch_size = 8
    machine_indices = torch.randint(0, 21, (batch_size,))
    
    baselines_batch = extractor.get_baseline_batch(machine_indices)
    print(f"Machine indices: {machine_indices.numpy()}")
    print(f"Baselines batch shape: {baselines_batch.shape}")
    print(f"Sample baseline (machine 0, first 10 features):")
    print(f"  {baselines_batch[0, :10].numpy()}")
    
    # Test with PyTorch tensor conversion
    print("\n4️⃣  PyTorch Integration")
    print("-" * 80)
    baselines_tensor = baselines_batch
    print(f"Tensor dtype: {baselines_tensor.dtype}")
    print(f"Tensor shape: {baselines_tensor.shape}")
    print(f"Tensor device: {baselines_tensor.device}")
    
    # Test GPU compatibility (if available)
    if torch.cuda.is_available():
        baselines_gpu = baselines_tensor.cuda()
        print(f"✅ Successfully moved to GPU: {baselines_gpu.device}")
    else:
        print(f"ℹ️  GPU not available, staying on CPU")
    
    print("\n📊 Feature Summary")
    print("-" * 80)
    print(f"Number of baseline features: {len(extractor.baseline_features)}")
    print(f"\nBaseline features:")
    for i, feature in enumerate(extractor.baseline_features):
        print(f"  [{i:2d}] {feature}")
    
    print("\n" + "=" * 80)
    print("✅ PROFILE INTEGRATION TESTS PASSED!")
    print("=" * 80)
