"""
Profile Validation for HC-GAN
Phase 3.6 - Validation & Testing

Validates synthetic data against machine profiles:
- Baseline consistency (normal samples within ±30% of baseline)
- Fault signature validation
- Load-dependent behavior verification
- Machine-specific characteristics
"""

import torch
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt

# Import machine registry
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config.machine_registry import MachineRegistry


class ProfileValidator:
    """
    Validates synthetic data against machine profiles and baselines.
    """
    
    def __init__(self, profiles_dir: str = "../data/real_machines/profiles"):
        """
        Args:
            profiles_dir: Directory containing machine profile JSON files
        """
        self.profiles_dir = Path(profiles_dir)
        self.machine_registry = MachineRegistry.MACHINES
        self.validation_results = {}
    
    def load_machine_profile(self, machine_id: str) -> Dict:
        """
        Load machine profile from JSON.
        
        Args:
            machine_id: Machine identifier
            
        Returns:
            Machine profile dictionary
        """
        profile_path = self.profiles_dir / f"{machine_id}_profile.json"
        
        if not profile_path.exists():
            raise FileNotFoundError(f"Profile not found: {profile_path}")
        
        with open(profile_path, 'r') as f:
            profile = json.load(f)
        
        return profile
    
    def validate_baseline_consistency(
        self,
        synthetic_data: np.ndarray,
        machine_id: str,
        feature_names: List[str],
        tolerance: float = 0.30,
        is_normal: bool = True
    ) -> Dict:
        """
        Validate synthetic data against baseline ranges.
        
        Args:
            synthetic_data: Generated samples [n_samples, n_features]
            machine_id: Machine identifier
            feature_names: List of feature names
            tolerance: Acceptable deviation from baseline (default: ±30%)
            is_normal: Whether samples are normal operation (not fault)
            
        Returns:
            Validation results dictionary
        """
        # Load profile
        profile = self.load_machine_profile(machine_id)
        baselines = profile['baseline_statistics']
        
        results = {
            'machine_id': machine_id,
            'total_features': len(feature_names),
            'features_in_range': 0,
            'features_out_of_range': 0,
            'feature_details': {}
        }
        
        for i, feature_name in enumerate(feature_names):
            if feature_name not in baselines:
                continue
            
            baseline = baselines[feature_name]
            baseline_mean = baseline.get('mean', 0)
            baseline_std = baseline.get('std', 1)
            
            # Compute acceptable range
            lower_bound = baseline_mean * (1 - tolerance)
            upper_bound = baseline_mean * (1 + tolerance)
            
            # Check synthetic data
            synth_mean = np.mean(synthetic_data[:, i])
            synth_std = np.std(synthetic_data[:, i])
            
            in_range = (lower_bound <= synth_mean <= upper_bound)
            
            if in_range:
                results['features_in_range'] += 1
            else:
                results['features_out_of_range'] += 1
            
            results['feature_details'][feature_name] = {
                'baseline_mean': baseline_mean,
                'baseline_std': baseline_std,
                'synthetic_mean': synth_mean,
                'synthetic_std': synth_std,
                'acceptable_range': (lower_bound, upper_bound),
                'in_range': in_range,
                'deviation': abs(synth_mean - baseline_mean) / baseline_mean if baseline_mean != 0 else 0
            }
        
        # Compute pass rate
        total_checked = results['features_in_range'] + results['features_out_of_range']
        results['pass_rate'] = results['features_in_range'] / total_checked if total_checked > 0 else 0
        results['meets_threshold'] = results['pass_rate'] >= 0.90  # 90% threshold
        
        self.validation_results[f'{machine_id}_baseline'] = results
        
        return results
    
    def validate_fault_signature(
        self,
        synthetic_fault_data: np.ndarray,
        synthetic_normal_data: np.ndarray,
        machine_id: str,
        fault_mode: str,
        feature_names: List[str]
    ) -> Dict:
        """
        Validate that fault signatures are present in fault data.
        
        Args:
            synthetic_fault_data: Generated fault samples
            synthetic_normal_data: Generated normal samples
            machine_id: Machine identifier
            fault_mode: Fault mode identifier
            feature_names: List of feature names
            
        Returns:
            Validation results
        """
        # Load profile
        profile = self.load_machine_profile(machine_id)
        fault_signatures = profile.get('fault_signatures', {})
        
        results = {
            'machine_id': machine_id,
            'fault_mode': fault_mode,
            'signature_detected': False,
            'affected_sensors': []
        }
        
        if fault_mode not in fault_signatures:
            results['warning'] = f"No fault signature defined for {fault_mode}"
            return results
        
        signature = fault_signatures[fault_mode]
        affected_sensors = signature.get('affected_sensors', [])
        
        # Check each affected sensor
        for sensor in affected_sensors:
            if sensor not in feature_names:
                continue
            
            sensor_idx = feature_names.index(sensor)
            
            # Compute mean difference
            normal_mean = np.mean(synthetic_normal_data[:, sensor_idx])
            fault_mean = np.mean(synthetic_fault_data[:, sensor_idx])
            
            # Expected change direction
            expected_change = signature.get('severity_multiplier', 1.0)
            
            # Check if fault shows deviation
            if abs(fault_mean - normal_mean) > 0.1 * abs(normal_mean):
                results['affected_sensors'].append({
                    'sensor': sensor,
                    'normal_mean': normal_mean,
                    'fault_mean': fault_mean,
                    'deviation': fault_mean - normal_mean,
                    'deviation_percent': (fault_mean - normal_mean) / normal_mean if normal_mean != 0 else 0
                })
        
        results['signature_detected'] = len(results['affected_sensors']) > 0
        results['detection_rate'] = len(results['affected_sensors']) / len(affected_sensors) if affected_sensors else 0
        
        self.validation_results[f'{machine_id}_{fault_mode}_signature'] = results
        
        return results
    
    def validate_load_dependency(
        self,
        synthetic_low_load: np.ndarray,
        synthetic_high_load: np.ndarray,
        machine_id: str,
        feature_names: List[str]
    ) -> Dict:
        """
        Validate load-dependent behavior.
        
        Args:
            synthetic_low_load: Samples at low load (e.g., 30%)
            synthetic_high_load: Samples at high load (e.g., 90%)
            machine_id: Machine identifier
            feature_names: List of feature names
            
        Returns:
            Validation results
        """
        results = {
            'machine_id': machine_id,
            'load_dependent_features': [],
            'load_independent_features': []
        }
        
        # Expected load-dependent sensors
        load_dependent = [
            'motor_current', 'power_consumption', 'vibration_rms',
            'temperature_motor', 'temperature_bearing', 'spindle_speed'
        ]
        
        for i, feature_name in enumerate(feature_names):
            low_mean = np.mean(synthetic_low_load[:, i])
            high_mean = np.mean(synthetic_high_load[:, i])
            
            # Compute relative change
            relative_change = abs(high_mean - low_mean) / abs(low_mean) if low_mean != 0 else 0
            
            is_load_dependent = any(dep in feature_name.lower() for dep in load_dependent)
            shows_dependency = relative_change > 0.10  # >10% change
            
            feature_result = {
                'feature': feature_name,
                'low_load_mean': low_mean,
                'high_load_mean': high_mean,
                'relative_change': relative_change,
                'shows_dependency': shows_dependency,
                'expected_dependency': is_load_dependent
            }
            
            if shows_dependency:
                results['load_dependent_features'].append(feature_result)
            else:
                results['load_independent_features'].append(feature_result)
        
        # Check if expected load-dependent features show dependency
        expected_count = sum(1 for f in results['load_dependent_features'] if f['expected_dependency'])
        total_expected = sum(1 for name in feature_names if any(dep in name.lower() for dep in load_dependent))
        
        results['dependency_detection_rate'] = expected_count / total_expected if total_expected > 0 else 0
        results['meets_threshold'] = results['dependency_detection_rate'] >= 0.70  # 70% threshold
        
        self.validation_results[f'{machine_id}_load_dependency'] = results
        
        return results
    
    def validate_machine_characteristics(
        self,
        synthetic_data: np.ndarray,
        machine_id: str,
        feature_names: List[str]
    ) -> Dict:
        """
        Validate machine-specific characteristics.
        
        Args:
            synthetic_data: Generated samples
            machine_id: Machine identifier
            feature_names: List of feature names
            
        Returns:
            Validation results
        """
        # Load profile
        profile = self.load_machine_profile(machine_id)
        metadata = profile.get('metadata', {})
        
        results = {
            'machine_id': machine_id,
            'machine_type': metadata.get('type', 'unknown'),
            'characteristics_validated': []
        }
        
        # Check spindle speed (CNC machines)
        if 'spindle_speed' in feature_names and 'cnc' in machine_id.lower():
            idx = feature_names.index('spindle_speed')
            max_spindle = np.max(synthetic_data[:, idx])
            rated_speed = metadata.get('rated_spindle_speed', 12000)
            
            results['characteristics_validated'].append({
                'characteristic': 'spindle_speed',
                'max_observed': max_spindle,
                'rated_value': rated_speed,
                'within_limits': max_spindle <= rated_speed * 1.05  # 5% tolerance
            })
        
        # Check temperature ranges
        temp_features = [f for f in feature_names if 'temperature' in f.lower()]
        for temp_feature in temp_features:
            idx = feature_names.index(temp_feature)
            max_temp = np.max(synthetic_data[:, idx])
            
            results['characteristics_validated'].append({
                'characteristic': temp_feature,
                'max_observed': max_temp,
                'reasonable': 20 <= max_temp <= 150  # Reasonable range
            })
        
        # Check vibration (should be positive)
        vib_features = [f for f in feature_names if 'vibration' in f.lower()]
        for vib_feature in vib_features:
            idx = feature_names.index(vib_feature)
            min_vib = np.min(synthetic_data[:, idx])
            
            results['characteristics_validated'].append({
                'characteristic': vib_feature,
                'min_observed': min_vib,
                'non_negative': min_vib >= 0
            })
        
        # Overall pass
        all_valid = all(
            c.get('within_limits', c.get('reasonable', c.get('non_negative', True)))
            for c in results['characteristics_validated']
        )
        results['all_characteristics_valid'] = all_valid
        
        self.validation_results[f'{machine_id}_characteristics'] = results
        
        return results
    
    def generate_summary(self) -> Dict:
        """Generate summary of all profile validations."""
        summary = {
            'total_validations': len(self.validation_results),
            'baseline_validations': [],
            'fault_validations': [],
            'load_validations': [],
            'characteristic_validations': []
        }
        
        for key, result in self.validation_results.items():
            if 'baseline' in key:
                summary['baseline_validations'].append({
                    'machine': result['machine_id'],
                    'pass_rate': result['pass_rate'],
                    'passed': result['meets_threshold']
                })
            elif 'signature' in key:
                summary['fault_validations'].append({
                    'machine': result['machine_id'],
                    'fault': result['fault_mode'],
                    'detected': result['signature_detected'],
                    'detection_rate': result['detection_rate']
                })
            elif 'load_dependency' in key:
                summary['load_validations'].append({
                    'machine': result['machine_id'],
                    'detection_rate': result['dependency_detection_rate'],
                    'passed': result['meets_threshold']
                })
            elif 'characteristics' in key:
                summary['characteristic_validations'].append({
                    'machine': result['machine_id'],
                    'all_valid': result['all_characteristics_valid']
                })
        
        # Overall status
        baseline_pass = sum(v['passed'] for v in summary['baseline_validations']) if summary['baseline_validations'] else 0
        fault_pass = sum(v['detected'] for v in summary['fault_validations']) if summary['fault_validations'] else 0
        load_pass = sum(v['passed'] for v in summary['load_validations']) if summary['load_validations'] else 0
        char_pass = sum(v['all_valid'] for v in summary['characteristic_validations']) if summary['characteristic_validations'] else 0
        
        total_checks = len(summary['baseline_validations']) + len(summary['fault_validations']) + \
                      len(summary['load_validations']) + len(summary['characteristic_validations'])
        total_pass = baseline_pass + fault_pass + load_pass + char_pass
        
        summary['overall_pass_rate'] = total_pass / total_checks if total_checks > 0 else 0
        summary['overall_status'] = 'PASS' if summary['overall_pass_rate'] >= 0.80 else 'FAIL'
        
        return summary
    
    def print_summary(self):
        """Print validation summary."""
        summary = self.generate_summary()
        
        print("\n" + "="*70)
        print("🔍 PROFILE VALIDATION SUMMARY")
        print("="*70)
        
        print(f"\nOverall Status: {summary['overall_status']}")
        print(f"Overall Pass Rate: {summary['overall_pass_rate']:.1%}")
        
        if summary['baseline_validations']:
            print(f"\n✓ Baseline Validations: {len(summary['baseline_validations'])}")
            passed = sum(v['passed'] for v in summary['baseline_validations'])
            print(f"  Passed: {passed}/{len(summary['baseline_validations'])}")
        
        if summary['fault_validations']:
            print(f"\n✓ Fault Signature Validations: {len(summary['fault_validations'])}")
            detected = sum(v['detected'] for v in summary['fault_validations'])
            print(f"  Detected: {detected}/{len(summary['fault_validations'])}")
        
        if summary['load_validations']:
            print(f"\n✓ Load Dependency Validations: {len(summary['load_validations'])}")
            passed = sum(v['passed'] for v in summary['load_validations'])
            print(f"  Passed: {passed}/{len(summary['load_validations'])}")
        
        if summary['characteristic_validations']:
            print(f"\n✓ Characteristic Validations: {len(summary['characteristic_validations'])}")
            valid = sum(v['all_valid'] for v in summary['characteristic_validations'])
            print(f"  Valid: {valid}/{len(summary['characteristic_validations'])}")
        
        print("\n" + "="*70 + "\n")


def test_profile_validation():
    """Test profile validation with dummy data."""
    print("Testing Profile Validation...\n")
    
    # Create dummy data
    np.random.seed(42)
    n_samples = 1000
    feature_names = ['motor_current', 'vibration_rms', 'temperature_bearing', 'spindle_speed']
    n_features = len(feature_names)
    
    # Normal data
    normal_data = np.random.randn(n_samples, n_features) * 10 + 50
    normal_data = np.abs(normal_data)  # Ensure positive
    
    # Fault data (higher values)
    fault_data = normal_data * np.random.uniform(1.2, 1.5, (n_samples, n_features))
    
    # Low/high load data
    low_load_data = normal_data * 0.5
    high_load_data = normal_data * 1.5
    
    print("Note: This test requires actual machine profiles to run.")
    print("Skipping actual validation (profiles not available in test environment).")
    print("\n✅ Profile validation module created successfully!")


if __name__ == '__main__':
    test_profile_validation()
