"""
Example Usage: Profile Integration

Demonstrates how to use profile_loader and machine_registry 
to work with machine-specific data
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.profile_loader import ProfileLoader, ProfileValidator
from config.machine_registry import MachineRegistry
from config.machine_specific_schema import MachineSpecificDataPoint


def example_1_load_and_inspect_profile():
    """Example 1: Load a machine profile and inspect its contents"""
    print("=" * 70)
    print("EXAMPLE 1: Load and Inspect Profile")
    print("=" * 70)
    
    loader = ProfileLoader()
    
    # Load Siemens motor profile
    machine_model = "motor_siemens_1la7_001"
    profile = loader.load_profile(machine_model)
    
    print(f"\nMachine: {machine_model}")
    print(f"Category: {profile['category']}")
    print(f"Manufacturer: {profile['manufacturer']}")
    
    # Get specifications
    specs = profile['specifications']
    print(f"\nSpecifications:")
    print(f"  Power Rating: {specs.get('power_rating_kw')} kW")
    print(f"  Rated Speed: {specs.get('rated_speed_rpm')} RPM")
    print(f"  Rated Current: {specs.get('rated_current_a')} A")
    
    # Get baseline ranges
    baseline = profile['baseline_normal_operation']
    print(f"\nBaseline Normal Operation:")
    
    # Handle nested structure (vibration.rms_velocity_mm_s)
    vib_data = baseline.get('vibration', {})
    vib = vib_data.get('rms_velocity_mm_s', {})
    if vib:
        print(f"  Vibration RMS: {vib.get('min'):.1f} - {vib.get('max'):.1f} mm/s (typical: {vib.get('typical'):.1f})")
    
    temp_data = baseline.get('temperature', {})
    temp = temp_data.get('bearing_de_temp_C', {})
    if temp:
        print(f"  Bearing DE Temp: {temp.get('min'):.0f} - {temp.get('max'):.0f}°C (typical: {temp.get('typical'):.0f})")
    
    print("\n")


def example_2_validate_sensor_data():
    """Example 2: Validate sensor readings against profile baselines"""
    print("=" * 70)
    print("EXAMPLE 2: Validate Sensor Data Against Profile")
    print("=" * 70)
    
    loader = ProfileLoader()
    validator = ProfileValidator(loader)
    
    machine_model = "motor_siemens_1la7_001"
    
    # Test Case 1: Normal operation
    print(f"\nTest Case 1: Normal Operation for {machine_model}")
    normal_data = {
        'rms_velocity_mm_s': 1.2,  # Within normal range
        'bearing_de_temp_C': 55.0,  # Typical value
        'current_A': 9.1,  # 75% load current
    }
    
    result = validator.validate_against_profile(machine_model, normal_data)
    print(f"  Valid: {result['valid']}")
    print(f"  Sensor Status: {result['sensor_status']}")
    if result['warnings']:
        print(f"  Warnings: {result['warnings']}")
    
    # Test Case 2: Elevated vibration (fault condition)
    print(f"\nTest Case 2: Elevated Vibration (Fault)")
    fault_data = {
        'rms_velocity_mm_s': 4.5,  # 3-4x normal (bearing fault)
        'bearing_de_temp_C': 75.0,  # Elevated temp
        'current_A': 9.1,
    }
    
    result = validator.validate_against_profile(machine_model, fault_data)
    print(f"  Valid: {result['valid']}")
    print(f"  Sensor Status: {result['sensor_status']}")
    if result['warnings']:
        for w in result['warnings']:
            print(f"  Warning: {w}")
    if result['errors']:
        for e in result['errors']:
            print(f"  Error: {e}")
    
    print("\n")


def example_3_use_machine_registry():
    """Example 3: Use machine registry for quick lookups"""
    print("=" * 70)
    print("EXAMPLE 3: Machine Registry Lookups")
    print("=" * 70)
    
    # Get all motors
    print("\nAll Motors in Registry:")
    motors = MachineRegistry.list_by_category('motor')
    for motor in motors:
        entry = MachineRegistry.get_entry(motor)
        print(f"  {motor}")
        print(f"    Manufacturer: {entry.manufacturer}")
        print(f"    Power: {entry.power_rating_kw} kW")
    
    # Find machines by power range
    print("\nMachines with power 10-50 kW:")
    machines = MachineRegistry.get_machines_by_power_range(10, 50)
    for machine in machines:
        entry = MachineRegistry.get_entry(machine)
        print(f"  {machine}: {entry.power_rating_kw} kW ({entry.category})")
    
    # Get profile filename
    print("\nProfile File Lookup:")
    machine = "pump_grundfos_cr3_004"
    filename = MachineRegistry.get_profile_filename(machine)
    print(f"  Machine: {machine}")
    print(f"  Profile File: {filename}")
    
    print("\n")


def example_4_create_machine_specific_datapoint():
    """Example 4: Create data point with profile-based values"""
    print("=" * 70)
    print("EXAMPLE 4: Create Machine-Specific Data Point")
    print("=" * 70)
    
    loader = ProfileLoader()
    
    # Load profile
    machine_model = "motor_abb_m3bp_002"
    profile = loader.load_profile(machine_model)
    
    # Get registry entry
    entry = MachineRegistry.get_entry(machine_model)
    
    # Create data point
    data_point = MachineSpecificDataPoint()
    
    # Set machine metadata
    data_point.machine_metadata.machine_model = machine_model
    data_point.machine_metadata.machine_category = entry.category
    data_point.machine_metadata.manufacturer = entry.manufacturer
    data_point.machine_metadata.model_number = entry.model_number
    data_point.machine_metadata.machine_age_years = 5.2
    
    # Set operating context
    data_point.operating_context.load_condition = 75.0  # 75% load
    data_point.operating_context.ambient_temp = 25.0
    data_point.operating_context.ambient_humidity = 50.0
    data_point.operating_context.time_since_startup_min = 120.0
    data_point.operating_context.days_since_last_maintenance = 45
    
    # Set sensor values from profile baseline
    baseline = profile['baseline_normal_operation']
    specs = profile['specifications']
    
    # Extract from nested structure
    vib_data = baseline.get('vibration', {})
    temp_data = baseline.get('temperature', {})
    elec_data = baseline.get('electrical', {})
    
    data_point.vibration_rms = vib_data.get('rms_velocity_mm_s', {}).get('typical', 1.5)
    data_point.bearing_de_temp = temp_data.get('bearing_de_temp_C', {}).get('typical', 60.0)
    data_point.bearing_nde_temp = temp_data.get('bearing_nde_temp_C', {}).get('typical', 55.0)
    data_point.winding_temp = temp_data.get('winding_temp_C', {}).get('typical', 72.0)
    
    # Use rated current as approximation for 75% load
    current_data = elec_data.get('current_A', {})
    if isinstance(current_data, dict):
        data_point.current_a = current_data.get('typical', 9.0)
    else:
        data_point.current_a = specs.get('rated_current_A', 9.0) * 0.75
    
    # Set failure mode
    data_point.failure_mode = "normal"
    data_point.failure_severity = 0
    
    print(f"\nCreated Data Point:")
    print(f"  Machine: {data_point.machine_metadata.machine_model}")
    print(f"  Manufacturer: {data_point.machine_metadata.manufacturer}")
    print(f"  Age: {data_point.machine_metadata.machine_age_years} years")
    print(f"\n  Operating Context:")
    print(f"    Load: {data_point.operating_context.load_condition}%")
    print(f"    Ambient Temp: {data_point.operating_context.ambient_temp}°C")
    print(f"    Time Since Startup: {data_point.operating_context.time_since_startup_min} min")
    print(f"\n  Sensor Readings:")
    print(f"    Vibration RMS: {data_point.vibration_rms:.2f} mm/s")
    print(f"    Bearing DE Temp: {data_point.bearing_de_temp:.1f}°C")
    print(f"    Bearing NDE Temp: {data_point.bearing_nde_temp:.1f}°C")
    print(f"    Winding Temp: {data_point.winding_temp:.1f}°C")
    print(f"    Current: {data_point.current_a:.1f} A")
    print(f"\n  Failure Mode: {data_point.failure_mode} (severity: {data_point.failure_severity})")
    
    print("\n")


def example_5_compare_multiple_machines():
    """Example 5: Compare baseline ranges across similar machines"""
    print("=" * 70)
    print("EXAMPLE 5: Compare Baselines Across Machines")
    print("=" * 70)
    
    loader = ProfileLoader()
    
    # Compare all three motors
    motors = ['motor_siemens_1la7_001', 'motor_abb_m3bp_002', 'motor_weg_w22_003']
    
    print("\nVibration RMS Baselines (mm/s):")
    print(f"{'Machine':<30} {'Power (kW)':<12} {'Min':<8} {'Max':<8} {'Typical':<8}")
    print("-" * 70)
    
    for motor in motors:
        profile = loader.load_profile(motor)
        specs = profile['specifications']
        power = specs.get('power_rating_kW', specs.get('power_rating_kw', 0))
        
        vib_range = loader.get_baseline_range(motor, 'rms_velocity_mm_s')
        if vib_range:
            min_val, max_val, typical = vib_range
            print(f"{motor:<30} {power:<12.1f} {min_val:<8.2f} {max_val:<8.2f} {typical:<8.2f}")
    
    print("\n\nBearing DE Temperature Baselines (°C):")
    print(f"{'Machine':<30} {'Power (kW)':<12} {'Min':<8} {'Max':<8} {'Typical':<8}")
    print("-" * 70)
    
    for motor in motors:
        profile = loader.load_profile(motor)
        specs = profile['specifications']
        power = specs.get('power_rating_kW', specs.get('power_rating_kw', 0))
        
        temp_range = loader.get_baseline_range(motor, 'bearing_de_temp_C')
        if temp_range:
            min_val, max_val, typical = temp_range
            print(f"{motor:<30} {power:<12.1f} {min_val:<8.0f} {max_val:<8.0f} {typical:<8.0f}")
    
    print("\n")


if __name__ == "__main__":
    # Run all examples
    example_1_load_and_inspect_profile()
    example_2_validate_sensor_data()
    example_3_use_machine_registry()
    example_4_create_machine_specific_datapoint()
    example_5_compare_multiple_machines()
    
    print("=" * 70)
    print("All examples completed successfully!")
    print("=" * 70)
