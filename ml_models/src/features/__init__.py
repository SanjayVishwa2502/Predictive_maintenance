"""
Features Module - Phase 2.1.2

This module provides comprehensive feature extraction for predictive maintenance:
- Time-domain features (statistical, shape, trend, peak)
- Frequency-domain features (FFT, PSD, bearing frequencies, harmonics)
- Wavelet features (DWT, CWT, WPD)
- Cross-sensor features (correlation, temperature gradients, phase differences)
- Multi-sensor statistics (aggregate, diversity, outliers)

Author: Phase 2.1.2 Feature Engineering
Date: November 12, 2025
"""

# Feature engineering
from .feature_engineering import (
    TimeDomainFeatures,
    FrequencyDomainFeatures,
    StatisticalFeatures,
    FeatureEngineeringPipeline,
    extract_features
)

# Wavelet features
from .wavelet_features import (
    WaveletFeatures,
    ContinuousWaveletFeatures,
    WaveletPacketFeatures,
    extract_dwt_features,
    extract_cwt_features,
    extract_wp_features
)

# Cross-sensor features
from .cross_sensor import (
    CrossSensorFeatures,
    MultiSensorStatistics,
    extract_cross_sensor_features,
    extract_multi_sensor_stats
)

__all__ = [
    # Feature engineering classes
    'TimeDomainFeatures',
    'FrequencyDomainFeatures',
    'StatisticalFeatures',
    'FeatureEngineeringPipeline',
    'extract_features',
    
    # Wavelet features
    'WaveletFeatures',
    'ContinuousWaveletFeatures',
    'WaveletPacketFeatures',
    'extract_dwt_features',
    'extract_cwt_features',
    'extract_wp_features',
    
    # Cross-sensor features
    'CrossSensorFeatures',
    'MultiSensorStatistics',
    'extract_cross_sensor_features',
    'extract_multi_sensor_stats',
]

__version__ = '1.0.0'
