"""
Parse NASA C-MAPSS dataset and extract baseline statistics for machine profiles.

This script processes the NASA C-MAPSS turbofan engine data to extract:
1. Sensor baseline ranges from "healthy" operation (first 50 cycles)
2. Degradation patterns from "failing" operation (last 50 cycles)
3. Operating condition profiles
4. Statistical distributions for each sensor
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path

# Define sensor column names based on NASA C-MAPSS documentation
COLUMNS = [
    'machine_id',      # Unit number
    'time_cycle',      # Time in cycles
    'op_setting_1',    # Operational setting 1 (altitude)
    'op_setting_2',    # Operational setting 2 (Mach number)
    'op_setting_3',    # Operational setting 3 (throttle resolver angle)
    'sensor_T2',       # Total temperature at fan inlet (°R)
    'sensor_T24',      # Total temperature at LPC outlet (°R)
    'sensor_T30',      # Total temperature at HPC outlet (°R)
    'sensor_T50',      # Total temperature at LPT outlet (°R)
    'sensor_P2',       # Pressure at fan inlet (psia)
    'sensor_P15',      # Total pressure in bypass-duct (psia)
    'sensor_P30',      # Total pressure at HPC outlet (psia)
    'sensor_Nf',       # Physical fan speed (rpm)
    'sensor_Nc',       # Physical core speed (rpm)
    'sensor_epr',      # Engine pressure ratio (P50/P2)
    'sensor_Ps30',     # Static pressure at HPC outlet (psia)
    'sensor_phi',      # Ratio of fuel flow to Ps30 (pps/psi)
    'sensor_NRf',      # Corrected fan speed (rpm)
    'sensor_NRc',      # Corrected core speed (rpm)
    'sensor_BPR',      # Bypass Ratio
    'sensor_farB',     # Burner fuel-air ratio
    'sensor_htBleed',  # Bleed Enthalpy
    'sensor_Nf_dmd',   # Demanded fan speed (rpm)
    'sensor_PCNfR_dmd',# Demanded corrected fan speed (rpm)
    'sensor_W31',      # HPT coolant bleed (lbm/s)
    'sensor_W32'       # LPT coolant bleed (lbm/s)
]

def load_cmapss_data(file_path):
    """Load C-MAPSS data file."""
    df = pd.read_csv(file_path, sep='\s+', header=None, names=COLUMNS)
    return df

def calculate_rul(df):
    """Calculate Remaining Useful Life (RUL) for each cycle."""
    df['RUL'] = 0
    for machine_id in df['machine_id'].unique():
        mask = df['machine_id'] == machine_id
        max_cycle = df[mask]['time_cycle'].max()
        df.loc[mask, 'RUL'] = max_cycle - df[mask]['time_cycle']
    
    # Add classification labels
    df['failure_label_30'] = (df['RUL'] <= 30).astype(int)
    df['failure_label_50'] = (df['RUL'] <= 50).astype(int)
    
    return df

def extract_baseline_statistics(df, healthy_cycles=50):
    """
    Extract baseline statistics from healthy operation cycles.
    
    Args:
        df: DataFrame with C-MAPSS data
        healthy_cycles: Number of initial cycles to consider as "healthy"
    
    Returns:
        Dictionary with baseline statistics for each sensor
    """
    # Filter to healthy cycles (early in engine life)
    healthy_data = df[df['time_cycle'] <= healthy_cycles].copy()
    
    baselines = {}
    
    # Extract statistics for each sensor
    sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
    
    for sensor in sensor_columns:
        baselines[sensor] = {
            'min': float(healthy_data[sensor].quantile(0.01)),
            'max': float(healthy_data[sensor].quantile(0.99)),
            'mean': float(healthy_data[sensor].mean()),
            'median': float(healthy_data[sensor].median()),
            'std': float(healthy_data[sensor].std()),
            'q25': float(healthy_data[sensor].quantile(0.25)),
            'q75': float(healthy_data[sensor].quantile(0.75))
        }
    
    # Extract operational settings statistics
    for setting in ['op_setting_1', 'op_setting_2', 'op_setting_3']:
        baselines[setting] = {
            'min': float(healthy_data[setting].min()),
            'max': float(healthy_data[setting].max()),
            'mean': float(healthy_data[setting].mean()),
            'std': float(healthy_data[setting].std())
        }
    
    return baselines

def extract_degradation_patterns(df, failing_cycles=50):
    """
    Extract degradation patterns from failing operation cycles.
    
    Args:
        df: DataFrame with C-MAPSS data
        failing_cycles: Number of cycles before failure to analyze
    
    Returns:
        Dictionary with degradation patterns for each sensor
    """
    degradation = {}
    
    # Filter to failing cycles (near end of life, RUL <= failing_cycles)
    failing_data = df[df['RUL'] <= failing_cycles].copy()
    
    sensor_columns = [col for col in df.columns if col.startswith('sensor_')]
    
    for sensor in sensor_columns:
        degradation[sensor] = {
            'min': float(failing_data[sensor].quantile(0.01)),
            'max': float(failing_data[sensor].quantile(0.99)),
            'mean': float(failing_data[sensor].mean()),
            'median': float(failing_data[sensor].median()),
            'std': float(failing_data[sensor].std())
        }
    
    return degradation

def main():
    """Main execution function."""
    # Define paths
    data_dir = Path(__file__).parent.parent / 'data' / 'datasamples'
    output_dir = Path(__file__).parent.parent / 'data' / 'real_machines' / 'profiles'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load NASA C-MAPSS FD002 (260 engines, 6 operating conditions)
    print("Loading NASA C-MAPSS FD002 dataset...")
    train_file = data_dir / 'train_FD002.txt'
    df = load_cmapss_data(train_file)
    
    print(f"Loaded {len(df)} data points from {df['machine_id'].nunique()} engines")
    
    # Calculate RUL
    print("Calculating Remaining Useful Life (RUL)...")
    df = calculate_rul(df)
    
    # Extract baseline statistics
    print("Extracting baseline statistics from healthy cycles...")
    baselines = extract_baseline_statistics(df, healthy_cycles=50)
    
    # Extract degradation patterns
    print("Extracting degradation patterns from failing cycles...")
    degradation = extract_degradation_patterns(df, failing_cycles=50)
    
    # Save statistics
    stats = {
        'dataset': 'NASA C-MAPSS FD002',
        'total_engines': int(df['machine_id'].nunique()),
        'total_data_points': int(len(df)),
        'healthy_cycles_threshold': 50,
        'failing_cycles_threshold': 50,
        'baselines': baselines,
        'degradation': degradation
    }
    
    output_file = output_dir / 'cmapss_statistics.json'
    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n✅ Statistics saved to: {output_file}")
    
    # Print summary
    print("\n" + "="*60)
    print("BASELINE STATISTICS SUMMARY (Healthy Operation)")
    print("="*60)
    
    key_sensors = ['sensor_T30', 'sensor_P30', 'sensor_Nf', 'sensor_Nc', 'sensor_T2', 'sensor_T50']
    for sensor in key_sensors:
        stats_sensor = baselines[sensor]
        print(f"\n{sensor}:")
        print(f"  Range: {stats_sensor['min']:.2f} - {stats_sensor['max']:.2f}")
        print(f"  Mean: {stats_sensor['mean']:.2f} ± {stats_sensor['std']:.2f}")
    
    print("\n" + "="*60)
    print("Sample processed data saved. Ready for profile creation!")
    print("="*60)

if __name__ == '__main__':
    main()
