"""
Feature Engineering Module - Phase 2.1.2

This module implements comprehensive feature extraction for time-series sensor data:
1. Time-domain features (statistical, shape, trend, variability)
2. Frequency-domain features (FFT, PSD, bearing frequencies, harmonics)
3. Statistical features (aggregations, distributions)
4. Feature engineering pipeline (orchestration, normalization, metadata)

Author: Phase 2.1.2 Feature Engineering
Date: November 12, 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')


class TimeDomainFeatures:
    """
    Extract time-domain features from sensor data.
    
    Features extracted:
    - Statistical: mean, std, min, max, median, IQR, range
    - Shape: skewness, kurtosis
    - Trend: linear regression slope
    - Variability: coefficient of variation, variance
    - Peak features: peak-to-peak, RMS, crest factor
    """
    
    def __init__(self):
        self.feature_names = []
    
    def extract_statistical_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract statistical features from time-series data.
        
        Args:
            data: 1D array of sensor values [n_timesteps]
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of statistical features
        """
        features = {}
        
        # Basic statistics
        features[f'{sensor_name}_mean'] = np.mean(data)
        features[f'{sensor_name}_std'] = np.std(data)
        features[f'{sensor_name}_min'] = np.min(data)
        features[f'{sensor_name}_max'] = np.max(data)
        features[f'{sensor_name}_median'] = np.median(data)
        features[f'{sensor_name}_range'] = np.ptp(data)
        
        # Percentiles and IQR
        q25, q75 = np.percentile(data, [25, 75])
        features[f'{sensor_name}_q25'] = q25
        features[f'{sensor_name}_q75'] = q75
        features[f'{sensor_name}_iqr'] = q75 - q25
        
        # Variance
        features[f'{sensor_name}_variance'] = np.var(data)
        
        # Coefficient of variation (std/mean)
        mean_val = np.mean(data)
        if mean_val != 0:
            features[f'{sensor_name}_cv'] = np.std(data) / np.abs(mean_val)
        else:
            features[f'{sensor_name}_cv'] = 0.0
        
        return features
    
    def extract_shape_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract shape features (skewness, kurtosis).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of shape features
        """
        features = {}
        
        # Skewness (asymmetry of distribution)
        features[f'{sensor_name}_skewness'] = stats.skew(data)
        
        # Kurtosis (tailedness of distribution)
        features[f'{sensor_name}_kurtosis'] = stats.kurtosis(data)
        
        return features
    
    def extract_trend_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract trend features (linear regression slope).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of trend features
        """
        features = {}
        
        # Linear regression slope
        n = len(data)
        x = np.arange(n).reshape(-1, 1)
        y = data.reshape(-1, 1)
        
        lr = LinearRegression()
        lr.fit(x, y)
        features[f'{sensor_name}_slope'] = lr.coef_[0][0]
        features[f'{sensor_name}_intercept'] = lr.intercept_[0]
        
        return features
    
    def extract_peak_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract peak-related features (RMS, peak-to-peak, crest factor).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of peak features
        """
        features = {}
        
        # RMS (Root Mean Square)
        features[f'{sensor_name}_rms'] = np.sqrt(np.mean(data**2))
        
        # Peak-to-peak
        features[f'{sensor_name}_peak_to_peak'] = np.ptp(data)
        
        # Crest factor (peak / RMS)
        rms = features[f'{sensor_name}_rms']
        if rms != 0:
            features[f'{sensor_name}_crest_factor'] = np.max(np.abs(data)) / rms
        else:
            features[f'{sensor_name}_crest_factor'] = 0.0
        
        # Shape factor (RMS / mean absolute)
        mean_abs = np.mean(np.abs(data))
        if mean_abs != 0:
            features[f'{sensor_name}_shape_factor'] = rms / mean_abs
        else:
            features[f'{sensor_name}_shape_factor'] = 0.0
        
        # Impulse factor (peak / mean absolute)
        if mean_abs != 0:
            features[f'{sensor_name}_impulse_factor'] = np.max(np.abs(data)) / mean_abs
        else:
            features[f'{sensor_name}_impulse_factor'] = 0.0
        
        return features
    
    def extract_all(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract all time-domain features.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of all time-domain features
        """
        features = {}
        features.update(self.extract_statistical_features(data, sensor_name))
        features.update(self.extract_shape_features(data, sensor_name))
        features.update(self.extract_trend_features(data, sensor_name))
        features.update(self.extract_peak_features(data, sensor_name))
        
        self.feature_names = list(features.keys())
        return features


class FrequencyDomainFeatures:
    """
    Extract frequency-domain features from sensor data.
    
    Features extracted:
    - FFT coefficients (dominant frequencies)
    - Power spectral density (PSD)
    - Bearing characteristic frequencies (BPFO, BPFI, BSF, FTF)
    - Harmonic ratios (1X, 2X, 3X RPM)
    - Spectral features (spectral centroid, bandwidth, entropy)
    """
    
    def __init__(self, sampling_rate: float = 1000.0):
        """
        Args:
            sampling_rate: Sampling rate in Hz (default: 1000 Hz)
        """
        self.sampling_rate = sampling_rate
        self.feature_names = []
    
    def extract_fft_features(
        self, 
        data: np.ndarray, 
        sensor_name: str, 
        n_peaks: int = 5
    ) -> Dict[str, float]:
        """
        Extract FFT-based features (dominant frequencies, magnitudes).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            n_peaks: Number of dominant frequency peaks to extract
            
        Returns:
            Dictionary of FFT features
        """
        features = {}
        
        # Compute FFT
        n = len(data)
        fft_vals = fft(data)
        fft_freq = fftfreq(n, 1/self.sampling_rate)
        
        # Get positive frequencies only
        positive_freq_idx = fft_freq > 0
        fft_vals = fft_vals[positive_freq_idx]
        fft_freq = fft_freq[positive_freq_idx]
        
        # Magnitude spectrum
        fft_magnitude = np.abs(fft_vals)
        
        # Find dominant frequency peaks
        peaks_idx = signal.find_peaks(fft_magnitude)[0]
        if len(peaks_idx) > 0:
            # Sort by magnitude
            sorted_peaks = sorted(
                zip(peaks_idx, fft_magnitude[peaks_idx]), 
                key=lambda x: x[1], 
                reverse=True
            )[:n_peaks]
            
            # Extract top N peak frequencies and magnitudes
            for i, (peak_idx, magnitude) in enumerate(sorted_peaks, 1):
                features[f'{sensor_name}_fft_peak{i}_freq'] = fft_freq[peak_idx]
                features[f'{sensor_name}_fft_peak{i}_mag'] = magnitude
        else:
            # No peaks found, use zeros
            for i in range(1, n_peaks + 1):
                features[f'{sensor_name}_fft_peak{i}_freq'] = 0.0
                features[f'{sensor_name}_fft_peak{i}_mag'] = 0.0
        
        # Mean FFT magnitude
        features[f'{sensor_name}_fft_mean_mag'] = np.mean(fft_magnitude)
        
        # Max FFT magnitude
        features[f'{sensor_name}_fft_max_mag'] = np.max(fft_magnitude)
        
        return features
    
    def extract_psd_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract Power Spectral Density (PSD) features.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of PSD features
        """
        features = {}
        
        # Compute PSD using Welch's method
        f, psd = signal.welch(data, fs=self.sampling_rate, nperseg=min(256, len(data)))
        
        # Total power
        features[f'{sensor_name}_psd_total_power'] = np.sum(psd)
        
        # Mean power
        features[f'{sensor_name}_psd_mean_power'] = np.mean(psd)
        
        # Max power
        features[f'{sensor_name}_psd_max_power'] = np.max(psd)
        
        # Dominant frequency
        max_idx = np.argmax(psd)
        features[f'{sensor_name}_psd_dominant_freq'] = f[max_idx]
        
        # Power in frequency bands
        # Low frequency (0-10 Hz)
        low_freq_idx = (f >= 0) & (f <= 10)
        features[f'{sensor_name}_psd_low_freq_power'] = np.sum(psd[low_freq_idx])
        
        # Mid frequency (10-100 Hz)
        mid_freq_idx = (f > 10) & (f <= 100)
        features[f'{sensor_name}_psd_mid_freq_power'] = np.sum(psd[mid_freq_idx])
        
        # High frequency (100+ Hz)
        high_freq_idx = f > 100
        features[f'{sensor_name}_psd_high_freq_power'] = np.sum(psd[high_freq_idx])
        
        return features
    
    def extract_bearing_frequencies(
        self, 
        data: np.ndarray, 
        sensor_name: str,
        shaft_speed_rpm: float = 1800.0,
        n_balls: int = 8,
        ball_diameter_mm: float = 7.5,
        pitch_diameter_mm: float = 40.0,
        contact_angle_deg: float = 0.0
    ) -> Dict[str, float]:
        """
        Extract bearing characteristic frequencies.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            shaft_speed_rpm: Shaft speed in RPM
            n_balls: Number of rolling elements
            ball_diameter_mm: Ball diameter in mm
            pitch_diameter_mm: Pitch diameter in mm
            contact_angle_deg: Contact angle in degrees
            
        Returns:
            Dictionary of bearing frequency features
        """
        features = {}
        
        # Convert RPM to Hz
        shaft_speed_hz = shaft_speed_rpm / 60.0
        
        # Calculate bearing frequencies
        contact_angle_rad = np.deg2rad(contact_angle_deg)
        bd_pd_ratio = ball_diameter_mm / pitch_diameter_mm
        
        # BPFO (Ball Pass Frequency Outer race)
        bpfo = (n_balls / 2) * shaft_speed_hz * (1 - bd_pd_ratio * np.cos(contact_angle_rad))
        features[f'{sensor_name}_bpfo'] = bpfo
        
        # BPFI (Ball Pass Frequency Inner race)
        bpfi = (n_balls / 2) * shaft_speed_hz * (1 + bd_pd_ratio * np.cos(contact_angle_rad))
        features[f'{sensor_name}_bpfi'] = bpfi
        
        # BSF (Ball Spin Frequency)
        bsf = (pitch_diameter_mm / (2 * ball_diameter_mm)) * shaft_speed_hz * \
              (1 - (bd_pd_ratio * np.cos(contact_angle_rad))**2)
        features[f'{sensor_name}_bsf'] = bsf
        
        # FTF (Fundamental Train Frequency / Cage frequency)
        ftf = (shaft_speed_hz / 2) * (1 - bd_pd_ratio * np.cos(contact_angle_rad))
        features[f'{sensor_name}_ftf'] = ftf
        
        # Compute FFT to find energy at bearing frequencies
        n = len(data)
        fft_vals = fft(data)
        fft_freq = fftfreq(n, 1/self.sampling_rate)
        
        positive_freq_idx = fft_freq > 0
        fft_vals = fft_vals[positive_freq_idx]
        fft_freq = fft_freq[positive_freq_idx]
        fft_magnitude = np.abs(fft_vals)
        
        # Find energy near each bearing frequency (±5% tolerance)
        tolerance = 0.05
        
        for freq_name, freq_val in [('bpfo', bpfo), ('bpfi', bpfi), ('bsf', bsf), ('ftf', ftf)]:
            freq_range = (fft_freq >= freq_val * (1 - tolerance)) & \
                        (fft_freq <= freq_val * (1 + tolerance))
            if np.any(freq_range):
                features[f'{sensor_name}_{freq_name}_energy'] = np.max(fft_magnitude[freq_range])
            else:
                features[f'{sensor_name}_{freq_name}_energy'] = 0.0
        
        return features
    
    def extract_harmonic_ratios(
        self, 
        data: np.ndarray, 
        sensor_name: str,
        fundamental_freq: Optional[float] = None
    ) -> Dict[str, float]:
        """
        Extract harmonic ratios (1X, 2X, 3X of fundamental frequency).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            fundamental_freq: Fundamental frequency (if None, use dominant frequency)
            
        Returns:
            Dictionary of harmonic ratio features
        """
        features = {}
        
        # Compute FFT
        n = len(data)
        fft_vals = fft(data)
        fft_freq = fftfreq(n, 1/self.sampling_rate)
        
        positive_freq_idx = fft_freq > 0
        fft_vals = fft_vals[positive_freq_idx]
        fft_freq = fft_freq[positive_freq_idx]
        fft_magnitude = np.abs(fft_vals)
        
        # Find fundamental frequency if not provided
        if fundamental_freq is None:
            max_idx = np.argmax(fft_magnitude)
            fundamental_freq = fft_freq[max_idx]
        
        features[f'{sensor_name}_fundamental_freq'] = fundamental_freq
        
        # Extract harmonics (1X, 2X, 3X)
        tolerance = 0.05  # ±5%
        for harmonic in [1, 2, 3]:
            harmonic_freq = fundamental_freq * harmonic
            freq_range = (fft_freq >= harmonic_freq * (1 - tolerance)) & \
                        (fft_freq <= harmonic_freq * (1 + tolerance))
            
            if np.any(freq_range):
                harmonic_mag = np.max(fft_magnitude[freq_range])
                features[f'{sensor_name}_{harmonic}x_harmonic'] = harmonic_mag
                
                # Harmonic ratio (harmonic / fundamental)
                fundamental_mag = fft_magnitude[np.argmax(fft_magnitude)]
                if fundamental_mag != 0:
                    features[f'{sensor_name}_{harmonic}x_ratio'] = harmonic_mag / fundamental_mag
                else:
                    features[f'{sensor_name}_{harmonic}x_ratio'] = 0.0
            else:
                features[f'{sensor_name}_{harmonic}x_harmonic'] = 0.0
                features[f'{sensor_name}_{harmonic}x_ratio'] = 0.0
        
        return features
    
    def extract_spectral_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract spectral features (centroid, bandwidth, entropy).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of spectral features
        """
        features = {}
        
        # Compute FFT
        n = len(data)
        fft_vals = fft(data)
        fft_freq = fftfreq(n, 1/self.sampling_rate)
        
        positive_freq_idx = fft_freq > 0
        fft_vals = fft_vals[positive_freq_idx]
        fft_freq = fft_freq[positive_freq_idx]
        fft_magnitude = np.abs(fft_vals)
        
        # Normalize magnitude
        fft_magnitude_norm = fft_magnitude / (np.sum(fft_magnitude) + 1e-10)
        
        # Spectral centroid (center of mass of spectrum)
        spectral_centroid = np.sum(fft_freq * fft_magnitude_norm)
        features[f'{sensor_name}_spectral_centroid'] = spectral_centroid
        
        # Spectral spread (standard deviation around centroid)
        spectral_spread = np.sqrt(np.sum(((fft_freq - spectral_centroid)**2) * fft_magnitude_norm))
        features[f'{sensor_name}_spectral_spread'] = spectral_spread
        
        # Spectral entropy
        spectral_entropy = -np.sum(fft_magnitude_norm * np.log2(fft_magnitude_norm + 1e-10))
        features[f'{sensor_name}_spectral_entropy'] = spectral_entropy
        
        # Spectral flatness (geometric mean / arithmetic mean)
        geometric_mean = np.exp(np.mean(np.log(fft_magnitude + 1e-10)))
        arithmetic_mean = np.mean(fft_magnitude)
        if arithmetic_mean != 0:
            features[f'{sensor_name}_spectral_flatness'] = geometric_mean / arithmetic_mean
        else:
            features[f'{sensor_name}_spectral_flatness'] = 0.0
        
        return features
    
    def extract_all(
        self, 
        data: np.ndarray, 
        sensor_name: str,
        n_fft_peaks: int = 5,
        shaft_speed_rpm: float = 1800.0
    ) -> Dict[str, float]:
        """
        Extract all frequency-domain features.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            n_fft_peaks: Number of FFT peaks to extract
            shaft_speed_rpm: Shaft speed in RPM for bearing frequencies
            
        Returns:
            Dictionary of all frequency-domain features
        """
        features = {}
        features.update(self.extract_fft_features(data, sensor_name, n_fft_peaks))
        features.update(self.extract_psd_features(data, sensor_name))
        features.update(self.extract_bearing_frequencies(data, sensor_name, shaft_speed_rpm))
        features.update(self.extract_harmonic_ratios(data, sensor_name))
        features.update(self.extract_spectral_features(data, sensor_name))
        
        self.feature_names = list(features.keys())
        return features


class StatisticalFeatures:
    """
    Extract statistical aggregation features across multiple sensors or time windows.
    
    Features extracted:
    - Cross-sensor statistics (mean, std, min, max across sensors)
    - Rolling window statistics (moving averages, rolling std)
    - Percentile-based features
    """
    
    def __init__(self):
        self.feature_names = []
    
    def extract_cross_sensor_stats(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str]
    ) -> Dict[str, float]:
        """
        Extract statistical features across multiple sensors.
        
        Args:
            data: DataFrame with sensor columns
            sensor_columns: List of sensor column names
            
        Returns:
            Dictionary of cross-sensor statistical features
        """
        features = {}
        
        sensor_data = data[sensor_columns].values
        
        # Mean across sensors (per timestep, then aggregate)
        features['cross_sensor_mean'] = np.mean(sensor_data)
        features['cross_sensor_std'] = np.std(sensor_data)
        features['cross_sensor_min'] = np.min(sensor_data)
        features['cross_sensor_max'] = np.max(sensor_data)
        features['cross_sensor_range'] = np.ptp(sensor_data)
        
        # Coefficient of variation
        mean_val = np.mean(sensor_data)
        if mean_val != 0:
            features['cross_sensor_cv'] = np.std(sensor_data) / np.abs(mean_val)
        else:
            features['cross_sensor_cv'] = 0.0
        
        return features
    
    def extract_rolling_stats(
        self, 
        data: np.ndarray, 
        sensor_name: str,
        window_size: int = 10
    ) -> Dict[str, float]:
        """
        Extract rolling window statistics.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            window_size: Size of rolling window
            
        Returns:
            Dictionary of rolling statistics
        """
        features = {}
        
        # Convert to pandas Series for rolling operations
        series = pd.Series(data)
        
        # Rolling mean
        rolling_mean = series.rolling(window=window_size).mean()
        features[f'{sensor_name}_rolling_mean_final'] = rolling_mean.iloc[-1]
        features[f'{sensor_name}_rolling_mean_std'] = rolling_mean.std()
        
        # Rolling std
        rolling_std = series.rolling(window=window_size).std()
        features[f'{sensor_name}_rolling_std_final'] = rolling_std.iloc[-1]
        features[f'{sensor_name}_rolling_std_mean'] = rolling_std.mean()
        
        # Rolling min/max
        rolling_min = series.rolling(window=window_size).min()
        rolling_max = series.rolling(window=window_size).max()
        features[f'{sensor_name}_rolling_range_final'] = rolling_max.iloc[-1] - rolling_min.iloc[-1]
        
        return features
    
    def extract_all(
        self, 
        data: Union[np.ndarray, pd.DataFrame], 
        sensor_name: Optional[str] = None,
        sensor_columns: Optional[List[str]] = None,
        window_size: int = 10
    ) -> Dict[str, float]:
        """
        Extract all statistical features.
        
        Args:
            data: 1D array or DataFrame
            sensor_name: Name of sensor (for 1D array)
            sensor_columns: List of sensor columns (for DataFrame)
            window_size: Rolling window size
            
        Returns:
            Dictionary of all statistical features
        """
        features = {}
        
        if isinstance(data, pd.DataFrame) and sensor_columns is not None:
            features.update(self.extract_cross_sensor_stats(data, sensor_columns))
        
        if isinstance(data, np.ndarray) and sensor_name is not None:
            features.update(self.extract_rolling_stats(data, sensor_name, window_size))
        
        self.feature_names = list(features.keys())
        return features


class FeatureEngineeringPipeline:
    """
    Orchestrate the entire feature engineering process.
    
    This pipeline:
    1. Loads raw sensor data
    2. Extracts time-domain features
    3. Extracts frequency-domain features
    4. Extracts statistical features
    5. Extracts cross-sensor features (via cross_sensor.py)
    6. Extracts wavelet features (via wavelet_features.py)
    7. Normalizes features
    8. Saves feature store
    """
    
    def __init__(
        self, 
        sampling_rate: float = 1000.0,
        normalize: bool = True,
        normalization_method: str = 'standard'
    ):
        """
        Args:
            sampling_rate: Sampling rate in Hz
            normalize: Whether to normalize features
            normalization_method: 'standard' (z-score) or 'minmax'
        """
        self.sampling_rate = sampling_rate
        self.normalize = normalize
        self.normalization_method = normalization_method
        
        # Initialize feature extractors
        self.time_domain = TimeDomainFeatures()
        self.freq_domain = FrequencyDomainFeatures(sampling_rate)
        self.statistical = StatisticalFeatures()
        
        # Initialize scaler
        if normalize:
            if normalization_method == 'standard':
                self.scaler = StandardScaler()
            elif normalization_method == 'minmax':
                self.scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unknown normalization method: {normalization_method}")
        else:
            self.scaler = None
        
        self.feature_names_ = []
        self.feature_metadata_ = {}
    
    def extract_features_single_sample(
        self, 
        sample: Union[np.ndarray, pd.Series], 
        sensor_columns: List[str],
        shaft_speed_rpm: float = 1800.0
    ) -> Dict[str, float]:
        """
        Extract all features from a single sample.
        
        Args:
            sample: 1D array or Series with sensor values [n_sensors]
            sensor_columns: List of sensor column names
            shaft_speed_rpm: Shaft speed in RPM
            
        Returns:
            Dictionary of all extracted features
        """
        all_features = {}
        
        if isinstance(sample, pd.Series):
            sample = sample.values
        
        # Extract features for each sensor
        for i, sensor_name in enumerate(sensor_columns):
            sensor_data = sample[i] if sample.ndim == 1 else sample[:, i]
            
            # Ensure sensor_data is 1D array
            if isinstance(sensor_data, (int, float)):
                sensor_data = np.array([sensor_data])
            
            # Time-domain features
            time_features = self.time_domain.extract_all(sensor_data, sensor_name)
            all_features.update(time_features)
            
            # Frequency-domain features (only for time-series data)
            if len(sensor_data) > 10:  # Need sufficient data for FFT
                freq_features = self.freq_domain.extract_all(
                    sensor_data, sensor_name, shaft_speed_rpm=shaft_speed_rpm
                )
                all_features.update(freq_features)
        
        return all_features
    
    def extract_features_batch(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        shaft_speed_rpm: float = 1800.0,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Extract features from a batch of samples.
        
        Args:
            data: DataFrame with sensor columns [n_samples, n_sensors]
            sensor_columns: List of sensor column names
            shaft_speed_rpm: Shaft speed in RPM
            verbose: Print progress
            
        Returns:
            DataFrame with extracted features [n_samples, n_features]
        """
        n_samples = len(data)
        features_list = []
        
        for idx in range(n_samples):
            if verbose and (idx + 1) % 1000 == 0:
                print(f"Processing sample {idx + 1}/{n_samples}")
            
            sample = data.iloc[idx][sensor_columns]
            features = self.extract_features_single_sample(
                sample, sensor_columns, shaft_speed_rpm
            )
            features_list.append(features)
        
        # Convert to DataFrame
        features_df = pd.DataFrame(features_list)
        
        # Store feature names
        self.feature_names_ = features_df.columns.tolist()
        
        return features_df
    
    def fit_transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        shaft_speed_rpm: float = 1800.0,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Extract and normalize features (fit scaler on training data).
        
        Args:
            data: DataFrame with sensor columns
            sensor_columns: List of sensor column names
            shaft_speed_rpm: Shaft speed in RPM
            verbose: Print progress
            
        Returns:
            DataFrame with normalized features
        """
        # Extract features
        features_df = self.extract_features_batch(
            data, sensor_columns, shaft_speed_rpm, verbose
        )
        
        # Normalize features
        if self.normalize and self.scaler is not None:
            features_normalized = self.scaler.fit_transform(features_df)
            features_df = pd.DataFrame(
                features_normalized, 
                columns=features_df.columns,
                index=features_df.index
            )
        
        # Generate feature metadata
        self._generate_feature_metadata(features_df)
        
        return features_df
    
    def transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        shaft_speed_rpm: float = 1800.0,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Extract and normalize features (use pre-fitted scaler).
        
        Args:
            data: DataFrame with sensor columns
            sensor_columns: List of sensor column names
            shaft_speed_rpm: Shaft speed in RPM
            verbose: Print progress
            
        Returns:
            DataFrame with normalized features
        """
        # Extract features
        features_df = self.extract_features_batch(
            data, sensor_columns, shaft_speed_rpm, verbose
        )
        
        # Normalize features using pre-fitted scaler
        if self.normalize and self.scaler is not None:
            features_normalized = self.scaler.transform(features_df)
            features_df = pd.DataFrame(
                features_normalized, 
                columns=features_df.columns,
                index=features_df.index
            )
        
        return features_df
    
    def _generate_feature_metadata(self, features_df: pd.DataFrame):
        """
        Generate metadata for extracted features.
        
        Args:
            features_df: DataFrame with extracted features
        """
        self.feature_metadata_ = {
            'n_features': len(features_df.columns),
            'feature_names': features_df.columns.tolist(),
            'feature_types': {},
            'feature_ranges': {}
        }
        
        # Categorize features by type
        for col in features_df.columns:
            if '_mean' in col or '_std' in col or '_min' in col or '_max' in col:
                self.feature_metadata_['feature_types'][col] = 'time_domain_statistical'
            elif '_skewness' in col or '_kurtosis' in col:
                self.feature_metadata_['feature_types'][col] = 'time_domain_shape'
            elif '_slope' in col or '_intercept' in col:
                self.feature_metadata_['feature_types'][col] = 'time_domain_trend'
            elif '_rms' in col or '_crest' in col or '_peak' in col:
                self.feature_metadata_['feature_types'][col] = 'time_domain_peak'
            elif '_fft' in col or '_psd' in col or '_spectral' in col:
                self.feature_metadata_['feature_types'][col] = 'frequency_domain'
            elif '_bpfo' in col or '_bpfi' in col or '_bsf' in col or '_ftf' in col:
                self.feature_metadata_['feature_types'][col] = 'bearing_frequency'
            elif '_harmonic' in col or '_ratio' in col:
                self.feature_metadata_['feature_types'][col] = 'harmonic'
            elif '_rolling' in col:
                self.feature_metadata_['feature_types'][col] = 'statistical_rolling'
            elif 'cross_sensor' in col:
                self.feature_metadata_['feature_types'][col] = 'cross_sensor'
            else:
                self.feature_metadata_['feature_types'][col] = 'other'
            
            # Feature ranges
            self.feature_metadata_['feature_ranges'][col] = {
                'min': features_df[col].min(),
                'max': features_df[col].max(),
                'mean': features_df[col].mean(),
                'std': features_df[col].std()
            }
    
    def save_feature_store(
        self, 
        features_df: pd.DataFrame, 
        output_path: str,
        metadata_path: Optional[str] = None
    ):
        """
        Save extracted features to feature store (Parquet format).
        
        Args:
            features_df: DataFrame with extracted features
            output_path: Path to save features (Parquet file)
            metadata_path: Path to save metadata (JSON file)
        """
        # Save features
        features_df.to_parquet(output_path, index=False, engine='pyarrow')
        print(f"Features saved to: {output_path}")
        
        # Save metadata
        if metadata_path is not None:
            import json
            with open(metadata_path, 'w') as f:
                # Convert numpy types to Python types for JSON serialization
                metadata_serializable = {}
                for key, value in self.feature_metadata_.items():
                    if isinstance(value, dict):
                        metadata_serializable[key] = {
                            k: (v.tolist() if isinstance(v, np.ndarray) else 
                                {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv 
                                 for kk, vv in v.items()} if isinstance(v, dict) else v)
                            for k, v in value.items()
                        }
                    else:
                        metadata_serializable[key] = value
                
                json.dump(metadata_serializable, f, indent=2)
            print(f"Feature metadata saved to: {metadata_path}")
    
    def get_feature_importance_groups(self) -> Dict[str, List[str]]:
        """
        Group features by type for analysis.
        
        Returns:
            Dictionary mapping feature types to feature names
        """
        groups = {}
        for feature_name, feature_type in self.feature_metadata_['feature_types'].items():
            if feature_type not in groups:
                groups[feature_type] = []
            groups[feature_type].append(feature_name)
        
        return groups


# Convenience function for quick feature extraction
def extract_features(
    data: pd.DataFrame,
    sensor_columns: List[str],
    sampling_rate: float = 1000.0,
    shaft_speed_rpm: float = 1800.0,
    normalize: bool = True,
    normalization_method: str = 'standard',
    verbose: bool = True
) -> pd.DataFrame:
    """
    Quick feature extraction function.
    
    Args:
        data: DataFrame with sensor columns
        sensor_columns: List of sensor column names
        sampling_rate: Sampling rate in Hz
        shaft_speed_rpm: Shaft speed in RPM
        normalize: Whether to normalize features
        normalization_method: 'standard' or 'minmax'
        verbose: Print progress
        
    Returns:
        DataFrame with extracted features
    """
    pipeline = FeatureEngineeringPipeline(
        sampling_rate=sampling_rate,
        normalize=normalize,
        normalization_method=normalization_method
    )
    
    features_df = pipeline.fit_transform(
        data, sensor_columns, shaft_speed_rpm, verbose
    )
    
    return features_df


if __name__ == '__main__':
    # Example usage
    print("Feature Engineering Module - Phase 2.1.2")
    print("=" * 60)
    print("\nThis module provides comprehensive feature extraction:")
    print("1. Time-domain features (statistical, shape, trend, peak)")
    print("2. Frequency-domain features (FFT, PSD, bearing frequencies)")
    print("3. Statistical features (cross-sensor, rolling windows)")
    print("\nUsage:")
    print("  from src.features.feature_engineering import FeatureEngineeringPipeline")
    print("  pipeline = FeatureEngineeringPipeline()")
    print("  features = pipeline.fit_transform(data, sensor_columns)")
