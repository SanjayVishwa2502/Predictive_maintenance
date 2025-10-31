"""
Physics Validation for HC-GAN
Phase 3.6 - Validation & Testing

Validates synthetic data against physical constraints:
- Temperature consistency (monotonic, limits)
- Vibration physics (bearing frequencies, harmonics)
- Power balance equations
- Thermodynamic constraints
- Bearing frequency calculations (BPFO, BPFI, BSF, FTF)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


class PhysicsValidator:
    """
    Validates synthetic data against physical laws and constraints.
    """
    
    def __init__(self, tolerance: float = 0.10):
        """
        Args:
            tolerance: Acceptable deviation from physical constraints (10%)
        """
        self.tolerance = tolerance
        self.validation_results = {}
    
    def validate_temperature_consistency(
        self,
        synthetic_data: np.ndarray,
        feature_names: List[str],
        ambient_temps: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Validate temperature consistency and constraints.
        
        Args:
            synthetic_data: Generated samples [n_samples, n_features]
            feature_names: List of feature names
            ambient_temps: Ambient temperatures for each sample
            
        Returns:
            Validation results
        """
        results = {
            'temperature_features': [],
            'violations': [],
            'monotonicity_checks': []
        }
        
        # Find temperature features
        temp_indices = [
            i for i, name in enumerate(feature_names)
            if 'temperature' in name.lower() or 'temp' in name.lower()
        ]
        
        for idx in temp_indices:
            feature_name = feature_names[idx]
            temps = synthetic_data[:, idx]
            
            # Check 1: Reasonable range (0-200°C typical for industrial equipment)
            min_temp = np.min(temps)
            max_temp = np.max(temps)
            in_range = (0 <= min_temp) and (max_temp <= 200)
            
            # Check 2: Higher than ambient (if provided)
            if ambient_temps is not None:
                higher_than_ambient = np.all(temps >= ambient_temps)
            else:
                higher_than_ambient = np.all(temps >= 15)  # Assume min ambient 15°C
            
            # Check 3: No negative temperatures
            no_negatives = np.all(temps >= 0)
            
            result = {
                'feature': feature_name,
                'min': min_temp,
                'max': max_temp,
                'mean': np.mean(temps),
                'in_range': in_range,
                'higher_than_ambient': higher_than_ambient,
                'no_negatives': no_negatives,
                'valid': in_range and higher_than_ambient and no_negatives
            }
            
            results['temperature_features'].append(result)
            
            if not result['valid']:
                results['violations'].append(f"{feature_name}: Temperature constraint violated")
        
        # Check monotonicity: bearing temp >= motor temp >= ambient
        bearing_idx = next((i for i, n in enumerate(feature_names) if 'bearing' in n.lower() and 'temp' in n.lower()), None)
        motor_idx = next((i for i, n in enumerate(feature_names) if 'motor' in n.lower() and 'temp' in n.lower()), None)
        
        if bearing_idx is not None and motor_idx is not None:
            bearing_temps = synthetic_data[:, bearing_idx]
            motor_temps = synthetic_data[:, motor_idx]
            
            # Typically: bearing temp >= motor temp (bearing has more friction)
            monotonic = np.mean(bearing_temps >= motor_temps) > 0.70  # 70% of samples
            
            results['monotonicity_checks'].append({
                'check': 'bearing_temp >= motor_temp',
                'pass_rate': np.mean(bearing_temps >= motor_temps),
                'satisfied': monotonic
            })
        
        # Overall pass
        results['all_valid'] = all(t['valid'] for t in results['temperature_features'])
        results['pass_rate'] = sum(1 for t in results['temperature_features'] if t['valid']) / len(results['temperature_features']) if results['temperature_features'] else 0
        
        self.validation_results['temperature_consistency'] = results
        
        return results
    
    def validate_vibration_physics(
        self,
        synthetic_data: np.ndarray,
        feature_names: List[str],
        rpm: Optional[float] = None,
        bearing_params: Optional[Dict] = None
    ) -> Dict:
        """
        Validate vibration physics and bearing frequencies.
        
        Args:
            synthetic_data: Generated samples
            feature_names: Feature names
            rpm: Rotation speed (RPM)
            bearing_params: Bearing geometry parameters
            
        Returns:
            Validation results
        """
        results = {
            'vibration_features': [],
            'violations': [],
            'bearing_frequency_checks': []
        }
        
        # Find vibration features
        vib_indices = [
            i for i, name in enumerate(feature_names)
            if 'vibration' in name.lower() or 'vib' in name.lower()
        ]
        
        for idx in vib_indices:
            feature_name = feature_names[idx]
            vibs = synthetic_data[:, idx]
            
            # Check 1: Non-negative (vibration is magnitude)
            no_negatives = np.all(vibs >= 0)
            
            # Check 2: Reasonable range (0-20 mm/s RMS typical)
            in_range = np.all(vibs <= 50)  # Conservative upper bound
            
            # Check 3: Not all zeros
            not_all_zeros = np.any(vibs > 0.001)
            
            result = {
                'feature': feature_name,
                'min': np.min(vibs),
                'max': np.max(vibs),
                'mean': np.mean(vibs),
                'no_negatives': no_negatives,
                'in_range': in_range,
                'not_all_zeros': not_all_zeros,
                'valid': no_negatives and in_range and not_all_zeros
            }
            
            results['vibration_features'].append(result)
            
            if not result['valid']:
                results['violations'].append(f"{feature_name}: Vibration constraint violated")
        
        # Bearing frequency validation (if RPM and bearing params provided)
        if rpm is not None and bearing_params is not None:
            bearing_freqs = self._calculate_bearing_frequencies(rpm, bearing_params)
            
            # Check if vibration spectra contain expected frequencies
            # (This is simplified - would need FFT in real implementation)
            results['bearing_frequency_checks'].append({
                'expected_bpfo': bearing_freqs['bpfo'],
                'expected_bpfi': bearing_freqs['bpfi'],
                'expected_bsf': bearing_freqs['bsf'],
                'expected_ftf': bearing_freqs['ftf'],
                'note': 'Full frequency validation requires FFT analysis'
            })
        
        results['all_valid'] = all(v['valid'] for v in results['vibration_features'])
        results['pass_rate'] = sum(1 for v in results['vibration_features'] if v['valid']) / len(results['vibration_features']) if results['vibration_features'] else 0
        
        self.validation_results['vibration_physics'] = results
        
        return results
    
    def _calculate_bearing_frequencies(self, rpm: float, bearing_params: Dict) -> Dict:
        """
        Calculate characteristic bearing frequencies.
        
        Args:
            rpm: Rotation speed
            bearing_params: {
                'n_balls': Number of rolling elements,
                'pitch_diameter': Pitch diameter (mm),
                'ball_diameter': Ball diameter (mm),
                'contact_angle': Contact angle (degrees)
            }
            
        Returns:
            Dictionary of bearing frequencies
        """
        n = bearing_params['n_balls']
        pd = bearing_params['pitch_diameter']
        bd = bearing_params['ball_diameter']
        alpha = np.radians(bearing_params['contact_angle'])
        
        # Shaft frequency
        fs = rpm / 60  # Hz
        
        # Ball pass frequency outer race (BPFO)
        bpfo = (n * fs / 2) * (1 - (bd / pd) * np.cos(alpha))
        
        # Ball pass frequency inner race (BPFI)
        bpfi = (n * fs / 2) * (1 + (bd / pd) * np.cos(alpha))
        
        # Ball spin frequency (BSF)
        bsf = (pd * fs / (2 * bd)) * (1 - ((bd / pd) * np.cos(alpha))**2)
        
        # Fundamental train frequency (FTF) / Cage frequency
        ftf = (fs / 2) * (1 - (bd / pd) * np.cos(alpha))
        
        return {
            'bpfo': bpfo,
            'bpfi': bpfi,
            'bsf': bsf,
            'ftf': ftf
        }
    
    def validate_power_balance(
        self,
        synthetic_data: np.ndarray,
        feature_names: List[str]
    ) -> Dict:
        """
        Validate power balance constraints.
        
        Args:
            synthetic_data: Generated samples
            feature_names: Feature names
            
        Returns:
            Validation results
        """
        results = {
            'power_checks': [],
            'violations': []
        }
        
        # Find power-related features
        current_idx = next((i for i, n in enumerate(feature_names) if 'current' in n.lower()), None)
        voltage_idx = next((i for i, n in enumerate(feature_names) if 'voltage' in n.lower()), None)
        power_idx = next((i for i, n in enumerate(feature_names) if 'power' in n.lower()), None)
        
        if current_idx is not None and voltage_idx is not None and power_idx is not None:
            currents = synthetic_data[:, current_idx]
            voltages = synthetic_data[:, voltage_idx]
            powers = synthetic_data[:, power_idx]
            
            # Check: P ≈ V * I (within tolerance for single phase)
            expected_powers = voltages * currents
            actual_powers = powers
            
            # Relative error
            rel_errors = np.abs(actual_powers - expected_powers) / (expected_powers + 1e-6)
            
            # Check if within tolerance
            within_tolerance = np.mean(rel_errors <= self.tolerance)
            
            results['power_checks'].append({
                'check': 'P ≈ V * I',
                'mean_rel_error': np.mean(rel_errors),
                'within_tolerance_rate': within_tolerance,
                'satisfied': within_tolerance > 0.80  # 80% of samples
            })
            
            if within_tolerance < 0.80:
                results['violations'].append("Power balance constraint violated (P != V*I)")
        
        # Check: Power consumption increases with load
        power_idx = next((i for i, n in enumerate(feature_names) if 'power' in n.lower()), None)
        
        if power_idx is not None:
            powers = synthetic_data[:, power_idx]
            
            # Check non-negative
            no_negatives = np.all(powers >= 0)
            
            # Check reasonable range (assume kW, typical 0-100 kW for industrial)
            in_range = np.all(powers <= 500)  # 500 kW upper bound
            
            results['power_checks'].append({
                'check': 'Power non-negative and reasonable',
                'no_negatives': no_negatives,
                'in_range': in_range,
                'satisfied': no_negatives and in_range
            })
        
        results['all_valid'] = all(c['satisfied'] for c in results['power_checks'])
        
        self.validation_results['power_balance'] = results
        
        return results
    
    def validate_thermodynamic_constraints(
        self,
        synthetic_data: np.ndarray,
        feature_names: List[str]
    ) -> Dict:
        """
        Validate thermodynamic constraints (heat generation, dissipation).
        
        Args:
            synthetic_data: Generated samples
            feature_names: Feature names
            
        Returns:
            Validation results
        """
        results = {
            'thermodynamic_checks': [],
            'violations': []
        }
        
        # Check 1: Higher power → higher temperature
        power_idx = next((i for i, n in enumerate(feature_names) if 'power' in n.lower()), None)
        temp_idx = next((i for i, n in enumerate(feature_names) if 'temperature' in n.lower() and 'motor' in n.lower()), None)
        
        if power_idx is not None and temp_idx is not None:
            powers = synthetic_data[:, power_idx]
            temps = synthetic_data[:, temp_idx]
            
            # Correlation should be positive
            correlation = np.corrcoef(powers, temps)[0, 1]
            
            results['thermodynamic_checks'].append({
                'check': 'Power-Temperature correlation',
                'correlation': correlation,
                'satisfied': correlation > 0.3  # Moderate positive correlation
            })
            
            if correlation <= 0.3:
                results['violations'].append("Power-temperature correlation too weak")
        
        # Check 2: Higher RPM → higher vibration
        rpm_idx = next((i for i, n in enumerate(feature_names) if 'rpm' in n.lower() or 'speed' in n.lower()), None)
        vib_idx = next((i for i, n in enumerate(feature_names) if 'vibration' in n.lower()), None)
        
        if rpm_idx is not None and vib_idx is not None:
            rpms = synthetic_data[:, rpm_idx]
            vibs = synthetic_data[:, vib_idx]
            
            correlation = np.corrcoef(rpms, vibs)[0, 1]
            
            results['thermodynamic_checks'].append({
                'check': 'RPM-Vibration correlation',
                'correlation': correlation,
                'satisfied': correlation > 0.2
            })
        
        results['all_valid'] = all(c['satisfied'] for c in results['thermodynamic_checks'])
        
        self.validation_results['thermodynamic_constraints'] = results
        
        return results
    
    def validate_mechanical_constraints(
        self,
        synthetic_data: np.ndarray,
        feature_names: List[str],
        max_rpm: Optional[float] = None
    ) -> Dict:
        """
        Validate mechanical constraints.
        
        Args:
            synthetic_data: Generated samples
            feature_names: Feature names
            max_rpm: Maximum rated RPM
            
        Returns:
            Validation results
        """
        results = {
            'mechanical_checks': [],
            'violations': []
        }
        
        # Check RPM limits
        rpm_idx = next((i for i, n in enumerate(feature_names) if 'rpm' in n.lower() or 'spindle' in n.lower() and 'speed' in n.lower()), None)
        
        if rpm_idx is not None:
            rpms = synthetic_data[:, rpm_idx]
            
            # Non-negative
            no_negatives = np.all(rpms >= 0)
            
            # Within rated limits
            if max_rpm is not None:
                within_limits = np.all(rpms <= max_rpm * 1.05)  # 5% over-speed allowance
            else:
                within_limits = np.all(rpms <= 20000)  # Conservative default
            
            results['mechanical_checks'].append({
                'check': 'RPM constraints',
                'no_negatives': no_negatives,
                'within_limits': within_limits,
                'satisfied': no_negatives and within_limits
            })
            
            if not (no_negatives and within_limits):
                results['violations'].append("RPM constraint violated")
        
        # Check torque-power relationship: P = τ * ω
        torque_idx = next((i for i, n in enumerate(feature_names) if 'torque' in n.lower()), None)
        power_idx = next((i for i, n in enumerate(feature_names) if 'power' in n.lower()), None)
        
        if torque_idx is not None and power_idx is not None and rpm_idx is not None:
            torques = synthetic_data[:, torque_idx]
            powers = synthetic_data[:, power_idx]
            rpms = synthetic_data[:, rpm_idx]
            
            # P = τ * ω, where ω = 2π * RPM / 60
            omega = 2 * np.pi * rpms / 60
            expected_powers = torques * omega
            
            # Relative error
            rel_errors = np.abs(powers - expected_powers) / (expected_powers + 1e-6)
            within_tolerance = np.mean(rel_errors <= 0.20)  # 20% tolerance
            
            results['mechanical_checks'].append({
                'check': 'Torque-Power relationship',
                'mean_rel_error': np.mean(rel_errors),
                'within_tolerance_rate': within_tolerance,
                'satisfied': within_tolerance > 0.70
            })
        
        results['all_valid'] = all(c['satisfied'] for c in results['mechanical_checks'])
        
        self.validation_results['mechanical_constraints'] = results
        
        return results
    
    def generate_summary(self) -> Dict:
        """Generate summary of all physics validations."""
        summary = {
            'validations_run': len(self.validation_results),
            'overall_status': 'UNKNOWN'
        }
        
        valid_count = 0
        total_count = 0
        
        for val_name, val_result in self.validation_results.items():
            if 'all_valid' in val_result:
                total_count += 1
                if val_result['all_valid']:
                    valid_count += 1
                summary[val_name] = {
                    'valid': val_result['all_valid'],
                    'pass_rate': val_result.get('pass_rate', 1.0 if val_result['all_valid'] else 0.0)
                }
        
        summary['validity_rate'] = valid_count / total_count if total_count > 0 else 0
        summary['overall_status'] = 'PASS' if summary['validity_rate'] >= 0.95 else 'FAIL'  # 95% threshold
        
        return summary
    
    def print_summary(self):
        """Print summary of physics validations."""
        summary = self.generate_summary()
        
        print("\n" + "="*70)
        print("⚙️  PHYSICS VALIDATION SUMMARY")
        print("="*70)
        
        print(f"\nOverall Status: {summary['overall_status']}")
        print(f"Validity Rate: {summary['validity_rate']:.1%}")
        print(f"Validations Run: {summary['validations_run']}")
        
        for val_name in ['temperature_consistency', 'vibration_physics', 'power_balance', 
                        'thermodynamic_constraints', 'mechanical_constraints']:
            if val_name in summary:
                status = '✅ PASS' if summary[val_name]['valid'] else '❌ FAIL'
                print(f"  {val_name}: {status} (pass rate: {summary[val_name]['pass_rate']:.1%})")
        
        print("\n" + "="*70 + "\n")


def test_physics_validation():
    """Test physics validation with dummy data."""
    print("Testing Physics Validation...\n")
    
    # Create dummy data
    np.random.seed(42)
    n_samples = 1000
    feature_names = [
        'motor_current', 'voltage', 'power_consumption',
        'temperature_motor', 'temperature_bearing', 'temperature_ambient',
        'vibration_rms', 'spindle_speed'
    ]
    n_features = len(feature_names)
    
    # Generate physically reasonable data
    data = np.zeros((n_samples, n_features))
    
    # Current (A)
    data[:, 0] = np.random.uniform(5, 20, n_samples)
    # Voltage (V)
    data[:, 1] = np.random.uniform(200, 240, n_samples)
    # Power (W) = V * I * efficiency
    data[:, 2] = data[:, 0] * data[:, 1] * np.random.uniform(0.85, 0.95, n_samples)
    # Temperatures (°C)
    data[:, 3] = np.random.uniform(40, 80, n_samples)  # Motor
    data[:, 4] = data[:, 3] + np.random.uniform(5, 15, n_samples)  # Bearing (higher)
    data[:, 5] = np.random.uniform(15, 30, n_samples)  # Ambient
    # Vibration (mm/s)
    data[:, 6] = np.random.uniform(0.5, 5.0, n_samples)
    # Spindle speed (RPM)
    data[:, 7] = np.random.uniform(1000, 10000, n_samples)
    
    # Create validator
    validator = PhysicsValidator(tolerance=0.10)
    
    print("1. Validating Temperature Consistency...")
    temp_results = validator.validate_temperature_consistency(data, feature_names)
    print(f"  ✓ Checked {len(temp_results['temperature_features'])} temperature features")
    print(f"  ✓ All valid: {temp_results['all_valid']}")
    
    print("\n2. Validating Vibration Physics...")
    vib_results = validator.validate_vibration_physics(data, feature_names)
    print(f"  ✓ Checked {len(vib_results['vibration_features'])} vibration features")
    print(f"  ✓ All valid: {vib_results['all_valid']}")
    
    print("\n3. Validating Power Balance...")
    power_results = validator.validate_power_balance(data, feature_names)
    print(f"  ✓ Checked {len(power_results['power_checks'])} power constraints")
    print(f"  ✓ All valid: {power_results['all_valid']}")
    
    print("\n4. Validating Thermodynamic Constraints...")
    thermo_results = validator.validate_thermodynamic_constraints(data, feature_names)
    print(f"  ✓ Checked {len(thermo_results['thermodynamic_checks'])} thermodynamic constraints")
    print(f"  ✓ All valid: {thermo_results['all_valid']}")
    
    print("\n5. Validating Mechanical Constraints...")
    mech_results = validator.validate_mechanical_constraints(data, feature_names, max_rpm=12000)
    print(f"  ✓ Checked {len(mech_results['mechanical_checks'])} mechanical constraints")
    print(f"  ✓ All valid: {mech_results['all_valid']}")
    
    print("\n6. Generating Summary...")
    validator.print_summary()
    
    print("✅ Physics validation test complete!")


if __name__ == '__main__':
    test_physics_validation()
