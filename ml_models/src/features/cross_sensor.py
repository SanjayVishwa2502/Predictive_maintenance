"""
Cross-Sensor Features Module - Phase 2.1.2

This module implements cross-sensor and multi-sensor feature extraction:
1. Correlation features (between vibration axes, temperature sensors, etc.)
2. Temperature gradients (bearing vs ambient, DE vs NDE)
3. Phase differences (electrical signals, multi-axis vibration)
4. Multi-sensor statistical features

Author: Phase 2.1.2 Feature Engineering
Date: November 12, 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import signal, stats
from scipy.fft import fft, fftfreq
import warnings
warnings.filterwarnings('ignore')


class CrossSensorFeatures:
    """
    Extract features from relationships between multiple sensors.
    
    Features extracted:
    - Correlation between sensor pairs
    - Temperature gradients
    - Phase differences in frequency domain
    - Coherence between signals
    """
    
    def __init__(self, sampling_rate: float = 1000.0):
        """
        Args:
            sampling_rate: Sampling rate in Hz
        """
        self.sampling_rate = sampling_rate
        self.feature_names = []
    
    def extract_correlation_features(
        self, 
        data: pd.DataFrame,
        sensor_pairs: List[Tuple[str, str]],
        prefix: str = ''
    ) -> Dict[str, float]:
        """
        Extract correlation features between sensor pairs.
        
        Args:
            data: DataFrame with sensor columns (single sample)
            sensor_pairs: List of (sensor1, sensor2) tuples
            prefix: Prefix for feature names
            
        Returns:
            Dictionary of correlation features
        """
        features = {}
        
        for sensor1, sensor2 in sensor_pairs:
            if sensor1 not in data.columns or sensor2 not in data.columns:
                continue
            
            # Get sensor values
            s1 = data[sensor1].values
            s2 = data[sensor2].values
            
            # Ensure 1D arrays
            if s1.ndim > 1:
                s1 = s1.flatten()
            if s2.ndim > 1:
                s2 = s2.flatten()
            
            # Pearson correlation
            if len(s1) > 1 and len(s2) > 1:
                corr, _ = stats.pearsonr(s1, s2)
                features[f'{prefix}corr_{sensor1}_{sensor2}'] = corr
                
                # Absolute correlation (strength regardless of direction)
                features[f'{prefix}abs_corr_{sensor1}_{sensor2}'] = np.abs(corr)
            else:
                features[f'{prefix}corr_{sensor1}_{sensor2}'] = 0.0
                features[f'{prefix}abs_corr_{sensor1}_{sensor2}'] = 0.0
        
        return features
    
    def extract_vibration_correlation_features(
        self, 
        data: pd.DataFrame,
        vibration_sensors: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Extract correlation features between vibration axes.
        
        Typically compares X, Y, Z axes or radial, axial, tangential directions.
        
        Args:
            data: DataFrame with vibration sensor columns
            vibration_sensors: List of vibration sensor names
            
        Returns:
            Dictionary of vibration correlation features
        """
        features = {}
        
        # Default vibration sensor groups
        if vibration_sensors is None:
            # Try common naming patterns
            vibration_sensors = [col for col in data.columns if 'vibration' in col.lower()]
        
        if len(vibration_sensors) < 2:
            return features
        
        # Create all pairs
        sensor_pairs = []
        for i in range(len(vibration_sensors)):
            for j in range(i + 1, len(vibration_sensors)):
                sensor_pairs.append((vibration_sensors[i], vibration_sensors[j]))
        
        # Extract correlations
        features.update(self.extract_correlation_features(
            data, sensor_pairs, prefix='vib_'
        ))
        
        return features
    
    def extract_temperature_gradients(
        self, 
        data: pd.DataFrame,
        temperature_sensors: Optional[List[str]] = None,
        ambient_sensor: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Extract temperature gradient features.
        
        Args:
            data: DataFrame with temperature sensor columns
            temperature_sensors: List of temperature sensor names
            ambient_sensor: Name of ambient temperature sensor
            
        Returns:
            Dictionary of temperature gradient features
        """
        features = {}
        
        # Default temperature sensor detection
        if temperature_sensors is None:
            temperature_sensors = [col for col in data.columns if 'temperature' in col.lower()]
        
        if len(temperature_sensors) == 0:
            return features
        
        # Get temperature values
        temp_values = {}
        for sensor in temperature_sensors:
            if sensor in data.columns:
                value = data[sensor].values
                if isinstance(value, np.ndarray):
                    value = value.item() if value.size == 1 else np.mean(value)
                temp_values[sensor] = value
        
        # Temperature gradients (differences between sensors)
        sensor_list = list(temp_values.keys())
        for i in range(len(sensor_list)):
            for j in range(i + 1, len(sensor_list)):
                sensor1, sensor2 = sensor_list[i], sensor_list[j]
                gradient = temp_values[sensor1] - temp_values[sensor2]
                features[f'temp_gradient_{sensor1}_{sensor2}'] = gradient
                features[f'temp_gradient_abs_{sensor1}_{sensor2}'] = np.abs(gradient)
        
        # Gradient relative to ambient
        if ambient_sensor and ambient_sensor in temp_values:
            ambient_temp = temp_values[ambient_sensor]
            for sensor in sensor_list:
                if sensor != ambient_sensor:
                    gradient = temp_values[sensor] - ambient_temp
                    features[f'temp_above_ambient_{sensor}'] = gradient
        
        # Temperature statistics across all sensors
        all_temps = list(temp_values.values())
        features['temp_mean'] = np.mean(all_temps)
        features['temp_std'] = np.std(all_temps)
        features['temp_min'] = np.min(all_temps)
        features['temp_max'] = np.max(all_temps)
        features['temp_range'] = np.ptp(all_temps)
        
        return features
    
    def extract_phase_differences(
        self, 
        data: pd.DataFrame,
        sensor_pairs: List[Tuple[str, str]]
    ) -> Dict[str, float]:
        """
        Extract phase difference features between sensor pairs.
        
        Phase differences are computed in the frequency domain using FFT.
        
        Args:
            data: DataFrame with sensor columns
            sensor_pairs: List of (sensor1, sensor2) tuples
            
        Returns:
            Dictionary of phase difference features
        """
        features = {}
        
        for sensor1, sensor2 in sensor_pairs:
            if sensor1 not in data.columns or sensor2 not in data.columns:
                continue
            
            # Get sensor values
            s1 = data[sensor1].values
            s2 = data[sensor2].values
            
            # Ensure 1D arrays with sufficient length
            if s1.ndim > 1:
                s1 = s1.flatten()
            if s2.ndim > 1:
                s2 = s2.flatten()
            
            if len(s1) < 10 or len(s2) < 10:
                continue
            
            # Compute FFT for both signals
            fft1 = fft(s1)
            fft2 = fft(s2)
            
            # Compute phase
            phase1 = np.angle(fft1)
            phase2 = np.angle(fft2)
            
            # Phase difference
            phase_diff = phase1 - phase2
            
            # Wrap phase difference to [-π, π]
            phase_diff = np.arctan2(np.sin(phase_diff), np.cos(phase_diff))
            
            # Use only positive frequencies
            n = len(phase_diff)
            phase_diff = phase_diff[:n//2]
            
            # Statistics of phase differences
            features[f'phase_diff_mean_{sensor1}_{sensor2}'] = np.mean(phase_diff)
            features[f'phase_diff_std_{sensor1}_{sensor2}'] = np.std(phase_diff)
            features[f'phase_diff_max_{sensor1}_{sensor2}'] = np.max(np.abs(phase_diff))
        
        return features
    
    def extract_coherence_features(
        self, 
        data: pd.DataFrame,
        sensor_pairs: List[Tuple[str, str]],
        nperseg: int = 256
    ) -> Dict[str, float]:
        """
        Extract coherence features between sensor pairs.
        
        Coherence measures the linear relationship between two signals
        as a function of frequency (0 = no relationship, 1 = perfect linear relationship).
        
        Args:
            data: DataFrame with sensor columns
            sensor_pairs: List of (sensor1, sensor2) tuples
            nperseg: Length of each segment for coherence estimation
            
        Returns:
            Dictionary of coherence features
        """
        features = {}
        
        for sensor1, sensor2 in sensor_pairs:
            if sensor1 not in data.columns or sensor2 not in data.columns:
                continue
            
            # Get sensor values
            s1 = data[sensor1].values
            s2 = data[sensor2].values
            
            # Ensure 1D arrays with sufficient length
            if s1.ndim > 1:
                s1 = s1.flatten()
            if s2.ndim > 1:
                s2 = s2.flatten()
            
            if len(s1) < nperseg or len(s2) < nperseg:
                continue
            
            # Compute coherence
            f, coh = signal.coherence(s1, s2, fs=self.sampling_rate, nperseg=nperseg)
            
            # Coherence statistics
            features[f'coherence_mean_{sensor1}_{sensor2}'] = np.mean(coh)
            features[f'coherence_max_{sensor1}_{sensor2}'] = np.max(coh)
            features[f'coherence_std_{sensor1}_{sensor2}'] = np.std(coh)
            
            # Peak coherence frequency
            peak_idx = np.argmax(coh)
            features[f'coherence_peak_freq_{sensor1}_{sensor2}'] = f[peak_idx]
        
        return features
    
    def extract_all(
        self, 
        data: pd.DataFrame,
        vibration_sensors: Optional[List[str]] = None,
        temperature_sensors: Optional[List[str]] = None,
        ambient_sensor: Optional[str] = None,
        sensor_pairs: Optional[List[Tuple[str, str]]] = None
    ) -> Dict[str, float]:
        """
        Extract all cross-sensor features.
        
        Args:
            data: DataFrame with sensor columns
            vibration_sensors: List of vibration sensor names
            temperature_sensors: List of temperature sensor names
            ambient_sensor: Name of ambient temperature sensor
            sensor_pairs: Custom sensor pairs for correlation/phase/coherence
            
        Returns:
            Dictionary of all cross-sensor features
        """
        features = {}
        
        # Vibration correlations
        features.update(self.extract_vibration_correlation_features(
            data, vibration_sensors
        ))
        
        # Temperature gradients
        features.update(self.extract_temperature_gradients(
            data, temperature_sensors, ambient_sensor
        ))
        
        # Phase differences and coherence (if sensor pairs provided)
        if sensor_pairs:
            features.update(self.extract_phase_differences(data, sensor_pairs))
            features.update(self.extract_coherence_features(data, sensor_pairs))
        
        self.feature_names = list(features.keys())
        return features


class MultiSensorStatistics:
    """
    Extract statistical features across multiple sensors.
    
    Features extracted:
    - Aggregate statistics (mean, std, min, max across all sensors)
    - Sensor diversity metrics
    - Outlier detection (sensors deviating from group)
    """
    
    def __init__(self):
        self.feature_names = []
    
    def extract_aggregate_statistics(
        self, 
        data: pd.DataFrame,
        sensor_columns: List[str]
    ) -> Dict[str, float]:
        """
        Extract aggregate statistics across all sensors.
        
        Args:
            data: DataFrame with sensor columns (single sample)
            sensor_columns: List of sensor column names
            
        Returns:
            Dictionary of aggregate statistics
        """
        features = {}
        
        # Get all sensor values
        sensor_values = []
        for sensor in sensor_columns:
            if sensor in data.columns:
                value = data[sensor].values
                if isinstance(value, np.ndarray):
                    value = value.item() if value.size == 1 else np.mean(value)
                sensor_values.append(value)
        
        if len(sensor_values) == 0:
            return features
        
        sensor_values = np.array(sensor_values)
        
        # Basic statistics
        features['multi_sensor_mean'] = np.mean(sensor_values)
        features['multi_sensor_std'] = np.std(sensor_values)
        features['multi_sensor_min'] = np.min(sensor_values)
        features['multi_sensor_max'] = np.max(sensor_values)
        features['multi_sensor_range'] = np.ptp(sensor_values)
        features['multi_sensor_median'] = np.median(sensor_values)
        
        # Percentiles
        features['multi_sensor_q25'] = np.percentile(sensor_values, 25)
        features['multi_sensor_q75'] = np.percentile(sensor_values, 75)
        features['multi_sensor_iqr'] = features['multi_sensor_q75'] - features['multi_sensor_q25']
        
        # Coefficient of variation
        mean_val = np.mean(sensor_values)
        if mean_val != 0:
            features['multi_sensor_cv'] = np.std(sensor_values) / np.abs(mean_val)
        else:
            features['multi_sensor_cv'] = 0.0
        
        # Skewness and kurtosis
        features['multi_sensor_skewness'] = stats.skew(sensor_values)
        features['multi_sensor_kurtosis'] = stats.kurtosis(sensor_values)
        
        return features
    
    def extract_sensor_diversity_features(
        self, 
        data: pd.DataFrame,
        sensor_groups: Dict[str, List[str]]
    ) -> Dict[str, float]:
        """
        Extract diversity features within sensor groups.
        
        Args:
            data: DataFrame with sensor columns
            sensor_groups: Dictionary mapping group names to sensor lists
                          e.g., {'vibration': [...], 'temperature': [...]}
            
        Returns:
            Dictionary of diversity features
        """
        features = {}
        
        for group_name, sensor_list in sensor_groups.items():
            # Get values for this group
            group_values = []
            for sensor in sensor_list:
                if sensor in data.columns:
                    value = data[sensor].values
                    if isinstance(value, np.ndarray):
                        value = value.item() if value.size == 1 else np.mean(value)
                    group_values.append(value)
            
            if len(group_values) < 2:
                continue
            
            group_values = np.array(group_values)
            
            # Diversity within group (coefficient of variation)
            mean_val = np.mean(group_values)
            if mean_val != 0:
                features[f'{group_name}_diversity_cv'] = np.std(group_values) / np.abs(mean_val)
            else:
                features[f'{group_name}_diversity_cv'] = 0.0
            
            # Range within group
            features[f'{group_name}_diversity_range'] = np.ptp(group_values)
            
            # IQR within group
            q25, q75 = np.percentile(group_values, [25, 75])
            features[f'{group_name}_diversity_iqr'] = q75 - q25
        
        return features
    
    def extract_outlier_features(
        self, 
        data: pd.DataFrame,
        sensor_columns: List[str],
        threshold: float = 2.0
    ) -> Dict[str, float]:
        """
        Extract outlier features (sensors deviating from group).
        
        Args:
            data: DataFrame with sensor columns
            sensor_columns: List of sensor column names
            threshold: Z-score threshold for outlier detection
            
        Returns:
            Dictionary of outlier features
        """
        features = {}
        
        # Get all sensor values
        sensor_values = []
        for sensor in sensor_columns:
            if sensor in data.columns:
                value = data[sensor].values
                if isinstance(value, np.ndarray):
                    value = value.item() if value.size == 1 else np.mean(value)
                sensor_values.append(value)
        
        if len(sensor_values) < 3:
            return features
        
        sensor_values = np.array(sensor_values)
        
        # Compute z-scores
        mean_val = np.mean(sensor_values)
        std_val = np.std(sensor_values)
        
        if std_val != 0:
            z_scores = (sensor_values - mean_val) / std_val
            
            # Count outliers
            n_outliers = np.sum(np.abs(z_scores) > threshold)
            features['n_sensor_outliers'] = n_outliers
            features['pct_sensor_outliers'] = n_outliers / len(sensor_values)
            
            # Maximum deviation
            features['max_sensor_z_score'] = np.max(np.abs(z_scores))
        else:
            features['n_sensor_outliers'] = 0
            features['pct_sensor_outliers'] = 0.0
            features['max_sensor_z_score'] = 0.0
        
        return features
    
    def extract_all(
        self, 
        data: pd.DataFrame,
        sensor_columns: List[str],
        sensor_groups: Optional[Dict[str, List[str]]] = None
    ) -> Dict[str, float]:
        """
        Extract all multi-sensor statistical features.
        
        Args:
            data: DataFrame with sensor columns
            sensor_columns: List of all sensor column names
            sensor_groups: Optional sensor groupings for diversity analysis
            
        Returns:
            Dictionary of all multi-sensor features
        """
        features = {}
        
        # Aggregate statistics
        features.update(self.extract_aggregate_statistics(data, sensor_columns))
        
        # Diversity features (if groups provided)
        if sensor_groups:
            features.update(self.extract_sensor_diversity_features(data, sensor_groups))
        
        # Outlier features
        features.update(self.extract_outlier_features(data, sensor_columns))
        
        self.feature_names = list(features.keys())
        return features


# Convenience functions
def extract_cross_sensor_features(
    data: pd.DataFrame,
    vibration_sensors: Optional[List[str]] = None,
    temperature_sensors: Optional[List[str]] = None,
    ambient_sensor: Optional[str] = None,
    sampling_rate: float = 1000.0
) -> Dict[str, float]:
    """
    Quick cross-sensor feature extraction.
    
    Args:
        data: DataFrame with sensor columns
        vibration_sensors: List of vibration sensor names
        temperature_sensors: List of temperature sensor names
        ambient_sensor: Name of ambient temperature sensor
        sampling_rate: Sampling rate in Hz
        
    Returns:
        Dictionary of cross-sensor features
    """
    extractor = CrossSensorFeatures(sampling_rate=sampling_rate)
    return extractor.extract_all(
        data, vibration_sensors, temperature_sensors, ambient_sensor
    )


def extract_multi_sensor_stats(
    data: pd.DataFrame,
    sensor_columns: List[str],
    sensor_groups: Optional[Dict[str, List[str]]] = None
) -> Dict[str, float]:
    """
    Quick multi-sensor statistics extraction.
    
    Args:
        data: DataFrame with sensor columns
        sensor_columns: List of sensor column names
        sensor_groups: Optional sensor groupings
        
    Returns:
        Dictionary of multi-sensor statistics
    """
    extractor = MultiSensorStatistics()
    return extractor.extract_all(data, sensor_columns, sensor_groups)


if __name__ == '__main__':
    # Example usage
    print("Cross-Sensor Features Module - Phase 2.1.2")
    print("=" * 60)
    print("\nThis module provides cross-sensor feature extraction:")
    print("1. Correlation features (between sensor pairs)")
    print("2. Temperature gradients (bearing vs ambient)")
    print("3. Phase differences (frequency domain)")
    print("4. Multi-sensor statistics (aggregate, diversity, outliers)")
    print("\nUsage:")
    print("  from src.features.cross_sensor import CrossSensorFeatures")
    print("  extractor = CrossSensorFeatures()")
    print("  features = extractor.extract_all(data, vibration_sensors, temperature_sensors)")
