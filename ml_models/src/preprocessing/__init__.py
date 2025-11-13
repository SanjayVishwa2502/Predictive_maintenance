"""
Preprocessing Module - Phase 2.1.3

This module provides comprehensive data preprocessing utilities:
1. cleaning.py - Missing values, outliers, noise filtering
2. normalization.py - Multiple scaling strategies
3. imbalance.py - Class imbalance handling (SMOTE, weights)
4. splits.py - Train/val/test split strategies

Author: Phase 2.1.3 Data Preprocessing & Normalization
Date: November 12, 2025
"""

from .cleaning import (
    DataCleaner,
    detect_outliers_iqr,
    detect_outliers_isolation_forest,
    handle_missing_values,
    filter_noise_moving_average,
    filter_noise_savitzky_golay
)

from .normalization import (
    MultiScaler,
    StandardScalerWrapper,
    MinMaxScalerWrapper,
    RobustScalerWrapper,
    PerMachineNormalizer
)

from .imbalance import (
    ClassImbalanceHandler,
    apply_smote,
    compute_class_weights,
    compute_focal_loss_weights,
    stratified_undersample,
    stratified_oversample,
    analyze_class_distribution
)

from .splits import (
    DataSplitter,
    stratified_split,
    temporal_split,
    per_machine_split,
    verify_no_data_leakage
)

__all__ = [
    # Cleaning
    'DataCleaner',
    'detect_outliers_iqr',
    'detect_outliers_isolation_forest',
    'handle_missing_values',
    'filter_noise_moving_average',
    'filter_noise_savitzky_golay',
    
    # Normalization
    'MultiScaler',
    'StandardScalerWrapper',
    'MinMaxScalerWrapper',
    'RobustScalerWrapper',
    'PerMachineNormalizer',
    
    # Imbalance
    'ClassImbalanceHandler',
    'apply_smote',
    'compute_class_weights',
    'compute_focal_loss_weights',
    'stratified_undersample',
    'stratified_oversample',
    'analyze_class_distribution',
    
    # Splits
    'DataSplitter',
    'stratified_split',
    'temporal_split',
    'per_machine_split',
    'verify_no_data_leakage'
]

__version__ = '1.0.0'
__author__ = 'Phase 2.1.3 Preprocessing Module'
