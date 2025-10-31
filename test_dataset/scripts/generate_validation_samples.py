"""
Sample Data Generator for Phase 2.3 Validation

Generates sample datasets for all 21 machines using profile baselines.
Tests schema validation and field mappings.
"""

import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import random

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.machine_specific_schema import MachineSpecificDataPoint, FailureModeDefinitions
from config.machine_registry import MachineRegistry
from utils.profile_loader import ProfileLoader, ProfileValidator


class ProfileBasedDataGenerator:
    """Generate synthetic data based on machine profiles"""
    
    def __init__(self):
        self.loader = ProfileLoader()
        self.validator = ProfileValidator(self.loader)
        self.registry = MachineRegistry()
    
    def generate_normal_sample(self, machine_model: str, load_percent: float = 75.0) -> MachineSpecificDataPoint:
        """
        Generate a single sample representing normal operation
        
        Args:
            machine_model: Machine model ID
            load_percent: Operating load percentage (0-110%)
        
        Returns:
            MachineSpecificDataPoint with normal operation values
        """
        # Load profile
        profile = self.loader.load_profile(machine_model)
        entry = self.registry.get_entry(machine_model)
        
        # Create data point
        data_point = MachineSpecificDataPoint()
        
        # Set machine metadata
        data_point.machine_metadata.machine_model = machine_model
        data_point.machine_metadata.machine_category = entry.category
        data_point.machine_metadata.manufacturer = entry.manufacturer
        data_point.machine_metadata.model_number = entry.model_number
        data_point.machine_metadata.machine_age_years = random.uniform(0.5, 10.0)
        
        # Set operating context
        data_point.operating_context.load_condition = load_percent
        data_point.operating_context.ambient_temp = random.uniform(20, 30)
        data_point.operating_context.ambient_humidity = random.uniform(40, 60)
        data_point.operating_context.time_since_startup_min = random.uniform(60, 480)
        data_point.operating_context.days_since_last_maintenance = random.randint(1, 89)
        data_point.operating_context.days_until_next_maintenance = 90 - data_point.operating_context.days_since_last_maintenance
        
        # Extract baseline data
        baseline = profile.get('baseline_normal_operation', {})
        
        # Set sensor values from profile with some variation
        self._set_sensor_values_from_profile(data_point, baseline, variation_factor=0.15)
        
        # Set failure mode
        data_point.failure_mode = "normal"
        data_point.failure_severity = 0
        data_point.rul_hours = random.uniform(5000, 10000)
        
        return data_point
    
    def generate_fault_sample(self, machine_model: str, failure_mode: str, 
                             severity: int = 5) -> MachineSpecificDataPoint:
        """
        Generate a sample representing fault condition
        
        Args:
            machine_model: Machine model ID
            failure_mode: Failure mode name
            severity: Severity level (1-10)
        
        Returns:
            MachineSpecificDataPoint with fault characteristics
        """
        # Start with normal sample
        data_point = self.generate_normal_sample(machine_model, load_percent=random.uniform(60, 90))
        
        # Load fault signature
        profile = self.loader.load_profile(machine_model)
        fault_sigs = profile.get('fault_signatures', {})
        
        if failure_mode in fault_sigs:
            fault_sig = fault_sigs[failure_mode]
            
            # Apply fault-specific modifications
            if 'vibration_increase_factor' in fault_sig:
                factor = fault_sig['vibration_increase_factor']
                if isinstance(factor, dict):
                    factor = random.uniform(factor.get('min', 2.0), factor.get('max', 5.0))
                data_point.vibration_rms *= factor
                data_point.vibration_peak *= factor
            
            if 'temperature_increase_C' in fault_sig:
                temp_increase = fault_sig['temperature_increase_C']
                if isinstance(temp_increase, dict):
                    temp_increase = random.uniform(temp_increase.get('min', 10), temp_increase.get('max', 25))
                data_point.bearing_de_temp += temp_increase
                data_point.bearing_nde_temp += temp_increase * 0.8
        
        # Set failure mode
        data_point.failure_mode = failure_mode
        data_point.failure_severity = severity
        data_point.rul_hours = random.uniform(10, 500)  # Reduced RUL for faults
        
        return data_point
    
    def _set_sensor_values_from_profile(self, data_point: MachineSpecificDataPoint, 
                                       baseline: Dict, variation_factor: float = 0.15):
        """Set sensor values from profile baseline with random variation"""
        
        # Helper function to sample from profile range
        def sample_from_range(sensor_path: str, default: float = 1.0) -> float:
            """Sample value from profile range with variation"""
            parts = sensor_path.split('.')
            current = baseline
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    return default
            
            if isinstance(current, dict):
                typical = current.get('typical')
                min_val = current.get('min')
                max_val = current.get('max')
                
                if typical is not None:
                    # Sample around typical with variation
                    variation = typical * variation_factor
                    return np.random.normal(typical, variation)
                elif min_val is not None and max_val is not None:
                    # Sample from range
                    return random.uniform(min_val, max_val)
            
            return default
        
        # Vibration features
        data_point.vibration_rms = sample_from_range('vibration.rms_velocity_mm_s', 1.5)
        data_point.vibration_peak = sample_from_range('vibration.peak_velocity_mm_s', 5.0)
        data_point.crest_factor = sample_from_range('vibration.crest_factor', 3.2)
        data_point.kurtosis = sample_from_range('vibration.kurtosis', 3.0)
        
        # Temperature features
        data_point.bearing_de_temp = sample_from_range('temperature.bearing_de_temp_C', 55.0)
        data_point.bearing_nde_temp = sample_from_range('temperature.bearing_nde_temp_C', 50.0)
        data_point.winding_temp = sample_from_range('temperature.winding_temp_C', 72.0)
        data_point.casing_temp = sample_from_range('temperature.casing_temp_C', 50.0)
        data_point.ambient_temp_measured = data_point.operating_context.ambient_temp
        
        # Electrical features
        data_point.current_a = sample_from_range('electrical.current_A', 10.0)
        data_point.voltage_v = sample_from_range('electrical.voltage_V', 400.0)
        data_point.power_factor = sample_from_range('electrical.power_factor', 0.85)
        
        # Process features
        data_point.load_percent = data_point.operating_context.load_condition
        data_point.pressure_bar = sample_from_range('process.pressure_bar', 6.0)
        data_point.flow_rate_percent = sample_from_range('process.flow_rate_percent', 90.0)
    
    def generate_dataset(self, machine_model: str, n_samples: int = 100,
                        normal_ratio: float = 0.7) -> List[MachineSpecificDataPoint]:
        """
        Generate complete dataset for a machine
        
        Args:
            machine_model: Machine model ID
            n_samples: Total number of samples
            normal_ratio: Ratio of normal to fault samples (0-1)
        
        Returns:
            List of MachineSpecificDataPoint objects
        """
        dataset = []
        
        n_normal = int(n_samples * normal_ratio)
        n_fault = n_samples - n_normal
        
        # Generate normal samples with varied loads
        load_conditions = [25, 50, 75, 100]
        for i in range(n_normal):
            load = random.choice(load_conditions)
            sample = self.generate_normal_sample(machine_model, load_percent=load)
            dataset.append(sample)
        
        # Generate fault samples
        fault_modes = ['bearing_outer_race', 'bearing_inner_race', 'unbalance', 
                      'misalignment_parallel', 'lubrication_failure']
        for i in range(n_fault):
            fault_mode = random.choice(fault_modes)
            severity = random.randint(5, 9)
            try:
                sample = self.generate_fault_sample(machine_model, fault_mode, severity)
                dataset.append(sample)
            except Exception as e:
                # If fault generation fails, generate normal sample instead
                print(f"Warning: Failed to generate {fault_mode} for {machine_model}: {e}")
                sample = self.generate_normal_sample(machine_model)
                dataset.append(sample)
        
        return dataset
    
    def validate_dataset(self, machine_model: str, 
                        dataset: List[MachineSpecificDataPoint]) -> Dict:
        """
        Validate generated dataset against profile
        
        Args:
            machine_model: Machine model ID
            dataset: List of data points to validate
        
        Returns:
            Dictionary with validation statistics
        """
        stats = {
            'total_samples': len(dataset),
            'valid_samples': 0,
            'warning_samples': 0,
            'error_samples': 0,
            'sensor_coverage': {},
            'failure_mode_distribution': {}
        }
        
        for data_point in dataset:
            # Extract sensor values
            sensor_values = {
                'rms_velocity_mm_s': data_point.vibration_rms,
                'bearing_de_temp_C': data_point.bearing_de_temp,
                'current_A': data_point.current_a,
            }
            
            # Validate
            result = self.validator.validate_against_profile(machine_model, sensor_values, tolerance_factor=1.5)
            
            if result['valid'] and len(result['warnings']) == 0:
                stats['valid_samples'] += 1
            elif result['valid']:
                stats['warning_samples'] += 1
            else:
                stats['error_samples'] += 1
            
            # Track failure mode distribution
            fm = data_point.failure_mode
            stats['failure_mode_distribution'][fm] = stats['failure_mode_distribution'].get(fm, 0) + 1
        
        return stats


def generate_all_machines(samples_per_machine: int = 100, output_dir: str = None):
    """Generate datasets for all 21 machines"""
    
    generator = ProfileBasedDataGenerator()
    
    if output_dir is None:
        output_dir = Path(__file__).parent.parent / "data" / "validation_samples"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_machines = MachineRegistry.list_all_machines()
    
    print(f"Generating datasets for {len(all_machines)} machines...")
    print(f"Samples per machine: {samples_per_machine}")
    print(f"Output directory: {output_dir}")
    print("=" * 70)
    
    validation_results = {}
    
    for i, machine in enumerate(all_machines, 1):
        print(f"\n[{i}/{len(all_machines)}] Generating: {machine}")
        
        try:
            # Generate dataset
            dataset = generator.generate_dataset(machine, n_samples=samples_per_machine)
            
            # Validate
            stats = generator.validate_dataset(machine, dataset)
            validation_results[machine] = stats
            
            print(f"  Generated: {len(dataset)} samples")
            print(f"  Valid: {stats['valid_samples']}, Warnings: {stats['warning_samples']}, Errors: {stats['error_samples']}")
            print(f"  Failure modes: {stats['failure_mode_distribution']}")
            
            # Save to JSON
            output_file = output_dir / f"{machine}_samples.json"
            samples_data = [
                {
                    'machine_model': dp.machine_metadata.machine_model,
                    'load_percent': dp.operating_context.load_condition,
                    'vibration_rms': dp.vibration_rms,
                    'bearing_de_temp': dp.bearing_de_temp,
                    'current_a': dp.current_a,
                    'failure_mode': dp.failure_mode,
                    'failure_severity': dp.failure_severity,
                    'rul_hours': dp.rul_hours
                }
                for dp in dataset
            ]
            
            with open(output_file, 'w') as f:
                json.dump(samples_data, f, indent=2)
            
            print(f"  Saved to: {output_file.name}")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            validation_results[machine] = {'error': str(e)}
    
    # Save validation report
    report_file = output_dir / "validation_report.json"
    with open(report_file, 'w') as f:
        json.dump(validation_results, f, indent=2)
    
    print("\n" + "=" * 70)
    print(f"Generation complete!")
    print(f"Validation report saved to: {report_file}")
    
    return validation_results


if __name__ == "__main__":
    # Generate datasets for all machines
    results = generate_all_machines(samples_per_machine=100)
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    total_valid = sum(r.get('valid_samples', 0) for r in results.values())
    total_warnings = sum(r.get('warning_samples', 0) for r in results.values())
    total_errors = sum(r.get('error_samples', 0) for r in results.values())
    total_samples = sum(r.get('total_samples', 0) for r in results.values())
    
    print(f"\nTotal Machines: {len(results)}")
    print(f"Total Samples Generated: {total_samples}")
    print(f"  Valid: {total_valid} ({100*total_valid/total_samples:.1f}%)")
    print(f"  Warnings: {total_warnings} ({100*total_warnings/total_samples:.1f}%)")
    print(f"  Errors: {total_errors} ({100*total_errors/total_samples:.1f}%)")
