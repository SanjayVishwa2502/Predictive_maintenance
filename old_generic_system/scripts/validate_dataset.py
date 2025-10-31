"""
Dataset Validation and Quality Assessment
Validates synthetic sensor data for statistical realism

Author: Generated for Predictive Maintenance Project
Date: October 2025
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config.data_schema import SensorRanges, FailureModeDefinitions


class DatasetValidator:
    """Validate synthetic dataset quality and realism"""
    
    def __init__(self, df):
        self.df = df
        self.failure_modes = FailureModeDefinitions.FAILURE_MODES
        
    def run_all_validations(self):
        """Run comprehensive validation suite"""
        print("="*70)
        print("  DATASET VALIDATION REPORT")
        print("="*70)
        
        self.validate_basic_stats()
        self.validate_failure_distribution()
        self.validate_sensor_ranges()
        self.validate_correlations()
        self.check_missing_values()
        self.validate_physical_constraints()
        
        print("\n" + "="*70)
        print("  VALIDATION COMPLETE ✓")
        print("="*70 + "\n")
    
    def validate_basic_stats(self):
        """Display basic dataset statistics"""
        print("\n📊 BASIC STATISTICS")
        print("-" * 70)
        print(f"Total samples: {len(self.df):,}")
        print(f"Total features: {len(self.df.columns)}")
        print(f"Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        print(f"Date range: {self.df['timestamp'].min()} to {self.df['timestamp'].max()}")
        
        # Numeric columns stats
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        print(f"\nNumeric features: {len(numeric_cols)}")
        print(f"Categorical features: {len(self.df.columns) - len(numeric_cols)}")
    
    def validate_failure_distribution(self):
        """Check failure mode distribution"""
        print("\n🎯 FAILURE MODE DISTRIBUTION")
        print("-" * 70)
        
        mode_counts = self.df['failure_mode'].value_counts()
        mode_percentages = self.df['failure_mode'].value_counts(normalize=True) * 100
        
        print(f"\n{'Mode':<30} {'Count':>10} {'Percentage':>12}")
        print("-" * 70)
        for mode, count in mode_counts.items():
            pct = mode_percentages[mode]
            severity = self.failure_modes[mode]['severity']
            print(f"{mode:<30} {count:>10,} {pct:>11.2f}% (severity: {severity})")
        
        # Check balance
        normal_pct = mode_percentages.get('normal', 0)
        fault_pct = 100 - normal_pct
        
        print("\n" + "-" * 70)
        print(f"Normal samples: {normal_pct:.1f}%")
        print(f"Fault samples:  {fault_pct:.1f}%")
        
        if 60 <= normal_pct <= 80:
            print("✓ Distribution is well-balanced")
        else:
            print("⚠ Distribution may be imbalanced (recommended: 60-80% normal)")
    
    def validate_sensor_ranges(self):
        """Validate sensor values are within realistic ranges"""
        print("\n📡 SENSOR RANGE VALIDATION")
        print("-" * 70)
        
        validations = [
            ('vibration_rms', 0, 25, 'mm/s'),
            ('bearing_temp', 20, 130, '°C'),
            ('motor_temp', 20, 140, '°C'),
            ('acoustic_rms', 30, 120, 'dB'),
            ('current_rms', 0, 100, 'A'),
            ('voltage_rms', 300, 500, 'V'),
            ('power_factor', 0.5, 1.0, ''),
            ('load_percentage', 0, 120, '%'),
            ('crest_factor', 1.5, 15, ''),
            ('kurtosis', 1.5, 20, ''),
        ]
        
        issues = 0
        for col, min_val, max_val, unit in validations:
            if col in self.df.columns:
                actual_min = self.df[col].min()
                actual_max = self.df[col].max()
                
                out_of_range = (
                    (self.df[col] < min_val) | (self.df[col] > max_val)
                ).sum()
                
                status = "✓" if out_of_range == 0 else "⚠"
                
                print(f"{status} {col:<25} Range: [{actual_min:7.2f}, {actual_max:7.2f}] {unit}")
                
                if out_of_range > 0:
                    pct = (out_of_range / len(self.df)) * 100
                    print(f"    → {out_of_range:,} values ({pct:.2f}%) outside [{min_val}, {max_val}]")
                    issues += 1
        
        if issues == 0:
            print("\n✓ All sensors within realistic ranges")
        else:
            print(f"\n⚠ {issues} sensor(s) have out-of-range values")
    
    def validate_correlations(self):
        """Check for expected correlations between sensors"""
        print("\n🔗 CORRELATION ANALYSIS")
        print("-" * 70)
        
        # Expected correlations
        expected = [
            ('vibration_rms', 'bearing_temp', 'Vibration should correlate with bearing temperature'),
            ('current_rms', 'load_percentage', 'Current should correlate with load'),
            ('bearing_temp', 'temp_rise_bearing', 'Bearing temp should correlate with temp rise'),
            ('freq_1x_amplitude', 'vibration_rms', '1X frequency should correlate with overall vibration'),
        ]
        
        for col1, col2, description in expected:
            if col1 in self.df.columns and col2 in self.df.columns:
                corr = self.df[col1].corr(self.df[col2])
                status = "✓" if abs(corr) > 0.3 else "⚠"
                print(f"{status} {col1} ↔ {col2}")
                print(f"    Correlation: {corr:.3f} - {description}")
    
    def check_missing_values(self):
        """Check for missing or invalid values"""
        print("\n🔍 DATA QUALITY CHECK")
        print("-" * 70)
        
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("✓ No missing values detected")
        else:
            print("⚠ Missing values found:")
            print(missing[missing > 0])
        
        # Check for infinite values
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        inf_count = np.isinf(self.df[numeric_cols]).sum().sum()
        
        if inf_count == 0:
            print("✓ No infinite values detected")
        else:
            print(f"⚠ {inf_count} infinite values found")
        
        # Check for duplicates
        duplicates = self.df.duplicated().sum()
        if duplicates == 0:
            print("✓ No duplicate rows")
        else:
            pct = (duplicates / len(self.df)) * 100
            print(f"⚠ {duplicates:,} duplicate rows ({pct:.2f}%)")
    
    def validate_physical_constraints(self):
        """Validate physics-based constraints"""
        print("\n⚙️  PHYSICAL CONSTRAINTS")
        print("-" * 70)
        
        checks_passed = 0
        checks_total = 0
        
        # 1. Temperature rise = sensor temp - ambient
        checks_total += 1
        temp_rise_calc = self.df['bearing_temp'] - self.df['ambient_temp']
        temp_rise_diff = (self.df['temp_rise_bearing'] - temp_rise_calc).abs()
        if temp_rise_diff.mean() < 1.0:
            print("✓ Bearing temperature rise is physically consistent")
            checks_passed += 1
        else:
            print(f"⚠ Bearing temp rise inconsistent (mean diff: {temp_rise_diff.mean():.2f}°C)")
        
        # 2. Peak > RMS for vibration
        checks_total += 1
        peak_vs_rms = (self.df['vibration_peak'] > self.df['vibration_rms']).sum()
        if peak_vs_rms == len(self.df):
            print("✓ Vibration peak > RMS (always true)")
            checks_passed += 1
        else:
            violations = len(self.df) - peak_vs_rms
            print(f"⚠ {violations} samples have peak ≤ RMS")
        
        # 3. Crest factor = Peak / RMS (approximately)
        checks_total += 1
        calc_crest = self.df['vibration_peak'] / self.df['vibration_rms']
        crest_diff = (self.df['crest_factor'] - calc_crest).abs()
        if crest_diff.mean() < 0.5:
            print("✓ Crest factor calculation is consistent")
            checks_passed += 1
        else:
            print(f"⚠ Crest factor inconsistent (mean diff: {crest_diff.mean():.2f})")
        
        # 4. Power factor between 0 and 1
        checks_total += 1
        pf_valid = ((self.df['power_factor'] >= 0) & (self.df['power_factor'] <= 1)).all()
        if pf_valid:
            print("✓ Power factor in valid range [0, 1]")
            checks_passed += 1
        else:
            print("⚠ Some power factor values outside [0, 1]")
        
        # 5. Active power calculation
        checks_total += 1
        # P = √3 × V × I × PF / 1000
        calc_power = (1.732 * self.df['voltage_rms'] * self.df['current_rms'] * 
                      self.df['power_factor'] / 1000)
        power_diff = (self.df['active_power'] - calc_power).abs()
        if power_diff.mean() < 1.0:
            print("✓ Active power calculation is consistent")
            checks_passed += 1
        else:
            print(f"⚠ Active power inconsistent (mean diff: {power_diff.mean():.2f} kW)")
        
        print(f"\nPhysical constraints passed: {checks_passed}/{checks_total}")
    
    def generate_visualizations(self, output_dir='reports'):
        """Generate validation plots"""
        print(f"\n📈 Generating visualizations in '{output_dir}/'...")
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 8)
        
        # 1. Failure mode distribution
        fig, ax = plt.subplots(figsize=(12, 6))
        mode_counts = self.df['failure_mode'].value_counts()
        mode_counts.plot(kind='bar', ax=ax, color='steelblue')
        ax.set_title('Failure Mode Distribution', fontsize=16, fontweight='bold')
        ax.set_xlabel('Failure Mode', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/failure_mode_distribution.png', dpi=150)
        plt.close()
        
        # 2. Sensor distributions for normal vs faults
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        sensors = ['vibration_rms', 'bearing_temp', 'acoustic_rms', 
                   'current_rms', 'freq_1x_amplitude', 'crest_factor']
        
        for idx, sensor in enumerate(sensors):
            ax = axes[idx // 3, idx % 3]
            
            normal_data = self.df[self.df['failure_mode'] == 'normal'][sensor]
            fault_data = self.df[self.df['failure_mode'] != 'normal'][sensor]
            
            ax.hist(normal_data, bins=50, alpha=0.6, label='Normal', color='green')
            ax.hist(fault_data, bins=50, alpha=0.6, label='Faults', color='red')
            ax.set_title(sensor.replace('_', ' ').title())
            ax.legend()
            ax.set_xlabel('Value')
            ax.set_ylabel('Frequency')
        
        plt.suptitle('Sensor Distributions: Normal vs Faults', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/sensor_distributions.png', dpi=150)
        plt.close()
        
        # 3. Correlation heatmap
        numeric_cols = ['vibration_rms', 'bearing_temp', 'motor_temp', 'acoustic_rms',
                        'current_rms', 'load_percentage', 'freq_1x_amplitude', 
                        'freq_2x_amplitude', 'crest_factor', 'kurtosis']
        
        corr_matrix = self.df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, square=True, ax=ax, cbar_kws={'shrink': 0.8})
        ax.set_title('Sensor Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/correlation_heatmap.png', dpi=150)
        plt.close()
        
        print(f"✓ Visualizations saved to '{output_dir}/'")


def main():
    parser = argparse.ArgumentParser(
        description='Validate synthetic sensor dataset'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input CSV file to validate'
    )
    parser.add_argument(
        '--plots',
        action='store_true',
        help='Generate validation plots'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='reports',
        help='Directory for validation reports and plots'
    )
    
    args = parser.parse_args()
    
    # Load dataset
    print(f"\n📂 Loading dataset: {args.input}")
    df = pd.read_csv(args.input)
    print(f"✓ Loaded {len(df):,} samples\n")
    
    # Run validations
    validator = DatasetValidator(df)
    validator.run_all_validations()
    
    # Generate plots if requested
    if args.plots:
        validator.generate_visualizations(output_dir=args.output_dir)
    
    print(f"\n💡 Tip: Run with --plots flag to generate visualizations")


if __name__ == '__main__':
    main()
