"""
Profile Loader Utility for Machine-Specific Data Generation

This module provides functions to:
1. Load machine profiles from JSON files
2. Extract baseline ranges for specific sensors
3. Validate data points against machine-specific baselines
4. Get machine specifications and operating parameters
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import warnings


class ProfileLoader:
    """Load and manage machine profiles"""
    
    def __init__(self, profiles_dir: Optional[str] = None):
        """
        Initialize ProfileLoader
        
        Args:
            profiles_dir: Path to directory containing machine profile JSONs
                         If None, uses default 'data/real_machines/profiles/'
        """
        if profiles_dir is None:
            # Default to profiles directory relative to this file
            base_dir = Path(__file__).parent.parent
            self.profiles_dir = base_dir / "data" / "real_machines" / "profiles"
        else:
            self.profiles_dir = Path(profiles_dir)
        
        if not self.profiles_dir.exists():
            raise FileNotFoundError(f"Profiles directory not found: {self.profiles_dir}")
        
        # Cache loaded profiles
        self._profile_cache: Dict[str, Dict[str, Any]] = {}
    
    def load_profile(self, machine_model: str) -> Dict[str, Any]:
        """
        Load machine profile from JSON file
        
        Args:
            machine_model: Machine model ID (e.g., "motor_siemens_1la7_001")
        
        Returns:
            Dictionary containing complete machine profile
        
        Raises:
            FileNotFoundError: If profile file doesn't exist
            json.JSONDecodeError: If profile file is invalid JSON
        """
        # Check cache first
        if machine_model in self._profile_cache:
            return self._profile_cache[machine_model]
        
        # Construct profile filename
        profile_file = self.profiles_dir / f"{machine_model}.json"
        
        if not profile_file.exists():
            raise FileNotFoundError(
                f"Profile not found for machine: {machine_model}\n"
                f"Expected file: {profile_file}"
            )
        
        # Load profile
        try:
            with open(profile_file, 'r') as f:
                profile = json.load(f)
            
            # Cache the profile
            self._profile_cache[machine_model] = profile
            
            return profile
        
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"Invalid JSON in profile file: {profile_file}",
                e.doc, e.pos
            )
    
    def get_baseline_range(self, 
                          machine_model: str, 
                          sensor_name: str) -> Optional[Tuple[float, float, float]]:
        """
        Get baseline range for specific sensor from machine profile
        
        Args:
            machine_model: Machine model ID
            sensor_name: Name of sensor (e.g., "bearing_de_temp", "vibration_rms", "temperature.bearing_de_temp_C")
        
        Returns:
            Tuple of (min, max, typical) values if found, None otherwise
        """
        profile = self.load_profile(machine_model)
        
        # Check baseline_normal_operation section
        baseline = profile.get("baseline_normal_operation", {})
        
        # Handle dot notation for nested paths (e.g., "temperature.bearing_de_temp_C")
        if '.' in sensor_name:
            parts = sensor_name.split('.')
            current = baseline
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    return None
            sensor_data = current
        else:
            # Try direct lookup first
            if sensor_name in baseline:
                sensor_data = baseline[sensor_name]
            else:
                # Try searching in nested categories
                for category in ['vibration', 'temperature', 'electrical', 'acoustic', 'process']:
                    if category in baseline:
                        cat_data = baseline[category]
                        if sensor_name in cat_data:
                            sensor_data = cat_data[sensor_name]
                            break
                else:
                    return None
        
        if isinstance(sensor_data, dict):
            return (
                sensor_data.get("min"),
                sensor_data.get("max"),
                sensor_data.get("typical")
            )
        else:
            # Single value - use as typical with ±10% range
            return (sensor_data * 0.9, sensor_data * 1.1, sensor_data)
        
        return None
    
    def get_specification(self, machine_model: str, spec_name: str) -> Any:
        """
        Get specific specification from machine profile
        
        Args:
            machine_model: Machine model ID
            spec_name: Specification name (e.g., "power_rating_kw", "rated_speed_rpm")
        
        Returns:
            Specification value if found, None otherwise
        """
        profile = self.load_profile(machine_model)
        specs = profile.get("specifications", {})
        return specs.get(spec_name)
    
    def get_fault_signature(self, 
                           machine_model: str, 
                           failure_mode: str) -> Optional[Dict[str, Any]]:
        """
        Get fault signature for specific failure mode
        
        Args:
            machine_model: Machine model ID
            failure_mode: Failure mode name (e.g., "bearing_outer_race")
        
        Returns:
            Dictionary containing fault signature parameters if found, None otherwise
        """
        profile = self.load_profile(machine_model)
        fault_sigs = profile.get("fault_signatures", {})
        return fault_sigs.get(failure_mode)
    
    def list_available_profiles(self) -> List[str]:
        """
        List all available machine profile IDs
        
        Returns:
            List of machine model IDs
        """
        profile_files = list(self.profiles_dir.glob("*.json"))
        return [f.stem for f in profile_files]
    
    def get_machine_category(self, machine_model: str) -> str:
        """
        Get machine category from profile
        
        Args:
            machine_model: Machine model ID
        
        Returns:
            Machine category (e.g., "motor", "pump", "fan")
        """
        profile = self.load_profile(machine_model)
        return profile.get("category", "unknown")


class ProfileValidator:
    """Validate data points against machine profiles"""
    
    def __init__(self, profile_loader: Optional[ProfileLoader] = None):
        """
        Initialize ProfileValidator
        
        Args:
            profile_loader: ProfileLoader instance. If None, creates new one.
        """
        self.loader = profile_loader if profile_loader else ProfileLoader()
    
    def validate_against_profile(self, 
                                 machine_model: str,
                                 sensor_values: Dict[str, float],
                                 tolerance_factor: float = 1.2) -> Dict[str, Any]:
        """
        Validate sensor values against machine profile baselines
        
        Args:
            machine_model: Machine model ID
            sensor_values: Dictionary of sensor_name -> value
            tolerance_factor: Multiplier for acceptable range beyond profile min/max
                            (e.g., 1.2 means allow 20% beyond profile range)
        
        Returns:
            Dictionary with validation results:
            {
                'valid': bool,
                'warnings': List[str],
                'errors': List[str],
                'sensor_status': Dict[sensor_name, status]
            }
        """
        result = {
            'valid': True,
            'warnings': [],
            'errors': [],
            'sensor_status': {}
        }
        
        profile = self.loader.load_profile(machine_model)
        baseline = profile.get("baseline_normal_operation", {})
        
        for sensor_name, value in sensor_values.items():
            if sensor_name not in baseline:
                result['sensor_status'][sensor_name] = 'unknown'
                result['warnings'].append(
                    f"No baseline data for sensor '{sensor_name}' in profile"
                )
                continue
            
            baseline_data = baseline[sensor_name]
            
            # Extract min/max/typical
            if isinstance(baseline_data, dict):
                min_val = baseline_data.get("min")
                max_val = baseline_data.get("max")
                typical = baseline_data.get("typical")
            else:
                # Single value
                typical = baseline_data
                min_val = typical * 0.8
                max_val = typical * 1.2
            
            # Apply tolerance factor
            extended_min = min_val / tolerance_factor if min_val else None
            extended_max = max_val * tolerance_factor if max_val else None
            
            # Validate
            if min_val and max_val:
                if min_val <= value <= max_val:
                    result['sensor_status'][sensor_name] = 'normal'
                elif extended_min <= value <= extended_max:
                    result['sensor_status'][sensor_name] = 'warning'
                    result['warnings'].append(
                        f"{sensor_name}={value:.2f} outside normal range "
                        f"[{min_val:.2f}, {max_val:.2f}] but within tolerance"
                    )
                else:
                    result['sensor_status'][sensor_name] = 'error'
                    result['errors'].append(
                        f"{sensor_name}={value:.2f} exceeds tolerance range "
                        f"[{extended_min:.2f}, {extended_max:.2f}]"
                    )
                    result['valid'] = False
        
        return result
    
    def check_physical_constraints(self, sensor_values: Dict[str, float]) -> List[str]:
        """
        Check physical constraints and consistency between sensors
        
        Args:
            sensor_values: Dictionary of sensor_name -> value
        
        Returns:
            List of constraint violation warnings
        """
        warnings = []
        
        # Temperature consistency checks
        if 'bearing_de_temp' in sensor_values and 'ambient_temp_measured' in sensor_values:
            temp_rise = sensor_values['bearing_de_temp'] - sensor_values['ambient_temp_measured']
            if temp_rise < 0:
                warnings.append(
                    f"Bearing temp ({sensor_values['bearing_de_temp']:.1f}°C) "
                    f"lower than ambient ({sensor_values['ambient_temp_measured']:.1f}°C)"
                )
            elif temp_rise > 100:
                warnings.append(
                    f"Excessive temperature rise: {temp_rise:.1f}°C "
                    f"(bearing temp - ambient)"
                )
        
        # Vibration physics checks
        if 'vibration_peak' in sensor_values and 'vibration_rms' in sensor_values:
            if sensor_values['vibration_rms'] > 0:
                crest = sensor_values['vibration_peak'] / sensor_values['vibration_rms']
                if crest < 1.4:
                    warnings.append(
                        f"Crest factor too low: {crest:.2f} (peak/RMS should be ≥ 1.414)"
                    )
                elif crest > 15:
                    warnings.append(
                        f"Crest factor very high: {crest:.2f} (indicates impulsive events)"
                    )
        
        # Power/load consistency
        if 'load_percent' in sensor_values and 'power_kw' in sensor_values:
            if sensor_values['load_percent'] < 10 and sensor_values['power_kw'] > 50:
                warnings.append(
                    f"Load {sensor_values['load_percent']:.0f}% inconsistent with "
                    f"power {sensor_values['power_kw']:.1f} kW"
                )
        
        return warnings


def load_profile(machine_model: str, profiles_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function to load a machine profile
    
    Args:
        machine_model: Machine model ID (e.g., "motor_siemens_1la7_001")
        profiles_dir: Optional custom profiles directory
    
    Returns:
        Dictionary containing machine profile
    """
    loader = ProfileLoader(profiles_dir)
    return loader.load_profile(machine_model)


def get_baseline_range(machine_model: str, 
                      sensor_name: str,
                      profiles_dir: Optional[str] = None) -> Optional[Tuple[float, float, float]]:
    """
    Convenience function to get baseline range for a sensor
    
    Args:
        machine_model: Machine model ID
        sensor_name: Sensor name
        profiles_dir: Optional custom profiles directory
    
    Returns:
        Tuple of (min, max, typical) or None
    """
    loader = ProfileLoader(profiles_dir)
    return loader.get_baseline_range(machine_model, sensor_name)


def validate_against_profile(machine_model: str,
                            sensor_values: Dict[str, float],
                            profiles_dir: Optional[str] = None,
                            tolerance_factor: float = 1.2) -> Dict[str, Any]:
    """
    Convenience function to validate sensor values against profile
    
    Args:
        machine_model: Machine model ID
        sensor_values: Dictionary of sensor readings
        profiles_dir: Optional custom profiles directory
        tolerance_factor: Acceptable range multiplier
    
    Returns:
        Validation result dictionary
    """
    loader = ProfileLoader(profiles_dir)
    validator = ProfileValidator(loader)
    return validator.validate_against_profile(machine_model, sensor_values, tolerance_factor)


if __name__ == "__main__":
    # Test the profile loader
    print("=" * 70)
    print("Profile Loader Test")
    print("=" * 70)
    
    loader = ProfileLoader()
    
    # List available profiles
    print("\nAvailable machine profiles:")
    profiles = loader.list_available_profiles()
    print(f"  Total: {len(profiles)} profiles")
    for p in sorted(profiles)[:5]:
        print(f"    - {p}")
    print(f"    ... and {len(profiles) - 5} more\n")
    
    # Test loading a specific profile
    if profiles:
        test_machine = profiles[0]
        print(f"Loading profile: {test_machine}")
        profile = loader.load_profile(test_machine)
        print(f"  Category: {profile.get('category')}")
        print(f"  Manufacturer: {profile.get('manufacturer')}")
        print(f"  Model: {profile.get('model_number')}")
        
        # Get baseline range
        baseline_range = loader.get_baseline_range(test_machine, "vibration_rms")
        if baseline_range:
            print(f"\n  Vibration RMS baseline:")
            print(f"    Min: {baseline_range[0]}")
            print(f"    Max: {baseline_range[1]}")
            print(f"    Typical: {baseline_range[2]}")
        
        # Test validation
        print(f"\nValidation test:")
        test_values = {
            'vibration_rms': baseline_range[2] if baseline_range else 1.5,
        }
        validator = ProfileValidator(loader)
        result = validator.validate_against_profile(test_machine, test_values)
        print(f"  Valid: {result['valid']}")
        print(f"  Warnings: {len(result['warnings'])}")
        print(f"  Errors: {len(result['errors'])}")
