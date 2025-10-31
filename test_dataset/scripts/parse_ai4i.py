"""
Parse AI4I 2020 Predictive Maintenance dataset and extract statistics for CNC machine profiles.

This script processes the AI4I 2020 milling machine data to extract:
1. Baseline statistics from normal operation
2. Failure mode trigger conditions
3. Tool wear progression patterns
4. Load-temperature relationships
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path

def load_ai4i_data(file_path):
    """Load AI4I 2020 dataset."""
    df = pd.read_csv(file_path)
    return df

def extract_baseline_statistics(df):
    """Extract baseline statistics from normal operation (no failures)."""
    normal_data = df[df['Machine failure'] == 0].copy()
    
    baselines = {}
    
    # Operational features
    features = [
        'Air temperature [K]',
        'Process temperature [K]',
        'Rotational speed [rpm]',
        'Torque [Nm]',
        'Tool wear [min]'
    ]
    
    for feature in features:
        baselines[feature] = {
            'min': float(normal_data[feature].min()),
            'max': float(normal_data[feature].max()),
            'mean': float(normal_data[feature].mean()),
            'median': float(normal_data[feature].median()),
            'std': float(normal_data[feature].std()),
            'q25': float(normal_data[feature].quantile(0.25)),
            'q75': float(normal_data[feature].quantile(0.75))
        }
    
    # Product type distribution
    baselines['Product_Type'] = normal_data['Type'].value_counts().to_dict()
    
    return baselines

def analyze_failure_modes(df):
    """Analyze failure mode characteristics and trigger conditions."""
    failure_modes = {}
    
    # Tool Wear Failure (TWF)
    twf_data = df[df['TWF'] == 1]
    failure_modes['TWF'] = {
        'description': 'Tool Wear Failure',
        'count': int(len(twf_data)),
        'trigger_rule': 'tool_wear > 200 + random(0, 40) minutes',
        'tool_wear_stats': {
            'min': float(twf_data['Tool wear [min]'].min()),
            'max': float(twf_data['Tool wear [min]'].max()),
            'mean': float(twf_data['Tool wear [min]'].mean()),
            'median': float(twf_data['Tool wear [min]'].median())
        }
    }
    
    # Heat Dissipation Failure (HDF)
    hdf_data = df[df['HDF'] == 1]
    hdf_data['temp_diff'] = hdf_data['Process temperature [K]'] - hdf_data['Air temperature [K]']
    failure_modes['HDF'] = {
        'description': 'Heat Dissipation Failure',
        'count': int(len(hdf_data)),
        'trigger_rule': 'temp_difference < 8.6K AND rotational_speed < 1380 rpm',
        'temp_diff_stats': {
            'min': float(hdf_data['temp_diff'].min()),
            'max': float(hdf_data['temp_diff'].max()),
            'mean': float(hdf_data['temp_diff'].mean())
        },
        'rpm_stats': {
            'min': float(hdf_data['Rotational speed [rpm]'].min()),
            'max': float(hdf_data['Rotational speed [rpm]'].max()),
            'mean': float(hdf_data['Rotational speed [rpm]'].mean())
        }
    }
    
    # Power Failure (PWF)
    pwf_data = df[df['PWF'] == 1]
    pwf_data['power_W'] = pwf_data['Torque [Nm]'] * pwf_data['Rotational speed [rpm]'] * 2 * np.pi / 60
    failure_modes['PWF'] = {
        'description': 'Power Failure',
        'count': int(len(pwf_data)),
        'trigger_rule': 'power = torque × rpm × 2π/60 NOT IN [3500, 9000] W',
        'power_stats': {
            'min': float(pwf_data['power_W'].min()),
            'max': float(pwf_data['power_W'].max()),
            'mean': float(pwf_data['power_W'].mean())
        },
        'torque_stats': {
            'min': float(pwf_data['Torque [Nm]'].min()),
            'max': float(pwf_data['Torque [Nm]'].max()),
            'mean': float(pwf_data['Torque [Nm]'].mean())
        },
        'rpm_stats': {
            'min': float(pwf_data['Rotational speed [rpm]'].min()),
            'max': float(pwf_data['Rotational speed [rpm]'].max()),
            'mean': float(pwf_data['Rotational speed [rpm]'].mean())
        }
    }
    
    # Overstrain Failure (OSF)
    osf_data = df[df['OSF'] == 1]
    osf_data['strain'] = osf_data['Tool wear [min]'] * osf_data['Torque [Nm]']
    failure_modes['OSF'] = {
        'description': 'Overstrain Failure',
        'count': int(len(osf_data)),
        'trigger_rule': 'tool_wear × torque > threshold (varies by product type)',
        'strain_stats': {
            'min': float(osf_data['strain'].min()),
            'max': float(osf_data['strain'].max()),
            'mean': float(osf_data['strain'].mean())
        },
        'tool_wear_stats': {
            'min': float(osf_data['Tool wear [min]'].min()),
            'max': float(osf_data['Tool wear [min]'].max()),
            'mean': float(osf_data['Tool wear [min]'].mean())
        },
        'torque_stats': {
            'min': float(osf_data['Torque [Nm]'].min()),
            'max': float(osf_data['Torque [Nm]'].max()),
            'mean': float(osf_data['Torque [Nm]'].mean())
        }
    }
    
    # Random Failures (RNF)
    rnf_data = df[df['RNF'] == 1]
    failure_modes['RNF'] = {
        'description': 'Random Failures',
        'count': int(len(rnf_data)),
        'trigger_rule': '0.1% probability independent of conditions',
        'rate': float(len(rnf_data) / len(df))
    }
    
    return failure_modes

def main():
    """Main execution function."""
    # Define paths
    data_dir = Path(__file__).parent.parent / 'data' / 'datasamples'
    output_dir = Path(__file__).parent.parent / 'data' / 'real_machines' / 'profiles'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load AI4I 2020 dataset
    print("Loading AI4I 2020 dataset...")
    data_file = data_dir / 'ai4i2020.csv'
    df = load_ai4i_data(data_file)
    
    print(f"Loaded {len(df)} samples")
    print(f"Normal operation: {len(df[df['Machine failure'] == 0])} samples")
    print(f"Failures: {len(df[df['Machine failure'] == 1])} samples")
    
    # Extract baseline statistics
    print("\nExtracting baseline statistics from normal operation...")
    baselines = extract_baseline_statistics(df)
    
    # Analyze failure modes
    print("Analyzing failure modes...")
    failure_modes = analyze_failure_modes(df)
    
    # Save statistics
    stats = {
        'dataset': 'AI4I 2020 Predictive Maintenance',
        'total_samples': int(len(df)),
        'normal_samples': int(len(df[df['Machine failure'] == 0])),
        'failure_samples': int(len(df[df['Machine failure'] == 1])),
        'baselines': baselines,
        'failure_modes': failure_modes
    }
    
    output_file = output_dir / 'ai4i_statistics.json'
    with open(output_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n✅ Statistics saved to: {output_file}")
    
    # Print summary
    print("\n" + "="*60)
    print("BASELINE STATISTICS SUMMARY (Normal Operation)")
    print("="*60)
    
    for feature, stats_data in baselines.items():
        if feature != 'Product_Type':
            print(f"\n{feature}:")
            print(f"  Range: {stats_data['min']:.2f} - {stats_data['max']:.2f}")
            print(f"  Mean: {stats_data['mean']:.2f} ± {stats_data['std']:.2f}")
    
    print("\n" + "="*60)
    print("FAILURE MODES SUMMARY")
    print("="*60)
    
    for mode, mode_data in failure_modes.items():
        print(f"\n{mode}: {mode_data['description']}")
        print(f"  Count: {mode_data['count']} failures")
        print(f"  Rule: {mode_data['trigger_rule']}")
    
    print("\n" + "="*60)
    print("Sample processed data saved. Ready for CNC profile creation!")
    print("="*60)

if __name__ == '__main__':
    main()
