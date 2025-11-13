"""
Data Cleaning Module - Phase 2.1.3

This module provides data cleaning utilities:
1. Missing value detection and handling (interpolation, forward-fill, mean/median)
2. Outlier detection (IQR, Isolation Forest, Z-score)
3. Noise filtering (moving average, Savitzky-Golay)

Author: Phase 2.1.3 Data Preprocessing
Date: November 12, 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from scipy import signal
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')


class DataCleaner:
    """
    Comprehensive data cleaning pipeline.
    
    Features:
    - Missing value handling with multiple strategies
    - Outlier detection and removal/capping
    - Noise filtering for time-series sensors
    - Quality reporting
    """
    
    def __init__(
        self,
        missing_strategy: str = 'interpolate',
        outlier_method: str = 'iqr',
        outlier_action: str = 'cap',
        noise_filter: Optional[str] = None
    ):
        """
        Initialize data cleaner.
        
        Args:
            missing_strategy: How to handle missing values
                - 'interpolate': Linear interpolation
                - 'forward_fill': Forward fill
                - 'backward_fill': Backward fill
                - 'mean': Fill with column mean
                - 'median': Fill with column median
                - 'drop': Drop rows with missing values
            outlier_method: Method for outlier detection
                - 'iqr': Interquartile range
                - 'isolation_forest': Isolation Forest algorithm
                - 'zscore': Z-score based (>3 std)
                - 'none': No outlier detection
            outlier_action: What to do with outliers
                - 'cap': Cap at threshold
                - 'remove': Remove outlier rows
                - 'nan': Replace with NaN
            noise_filter: Noise filtering method
                - 'moving_average': Simple moving average
                - 'savgol': Savitzky-Golay filter
                - None: No filtering
        """
        self.missing_strategy = missing_strategy
        self.outlier_method = outlier_method
        self.outlier_action = outlier_action
        self.noise_filter = noise_filter
        self.outlier_params = {}
        self.quality_report = {}
        
    def fit(self, data: pd.DataFrame, sensor_columns: List[str]) -> 'DataCleaner':
        """
        Fit cleaner on training data to learn parameters.
        
        Args:
            data: Training DataFrame
            sensor_columns: List of sensor column names
            
        Returns:
            self
        """
        # Learn outlier parameters from training data
        if self.outlier_method == 'iqr':
            self.outlier_params = self._fit_iqr(data, sensor_columns)
        elif self.outlier_method == 'isolation_forest':
            self.outlier_params = self._fit_isolation_forest(data, sensor_columns)
        elif self.outlier_method == 'zscore':
            self.outlier_params = self._fit_zscore(data, sensor_columns)
            
        return self
    
    def transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Apply cleaning transformations.
        
        Args:
            data: DataFrame to clean
            sensor_columns: List of sensor column names
            
        Returns:
            Tuple of (cleaned_data, quality_report)
        """
        data_clean = data.copy()
        report = {
            'original_shape': data.shape,
            'missing_values': {},
            'outliers_detected': {},
            'outliers_handled': {},
            'noise_filtered': False
        }
        
        # 1. Handle missing values
        if data_clean[sensor_columns].isnull().any().any():
            missing_counts = data_clean[sensor_columns].isnull().sum()
            report['missing_values'] = missing_counts[missing_counts > 0].to_dict()
            data_clean = self._handle_missing(data_clean, sensor_columns)
        
        # 2. Detect and handle outliers
        if self.outlier_method != 'none':
            outlier_mask, outlier_counts = self._detect_outliers(data_clean, sensor_columns)
            report['outliers_detected'] = outlier_counts
            data_clean, outlier_handled = self._handle_outliers(
                data_clean, sensor_columns, outlier_mask
            )
            report['outliers_handled'] = outlier_handled
        
        # 3. Apply noise filtering
        if self.noise_filter is not None:
            data_clean = self._apply_noise_filter(data_clean, sensor_columns)
            report['noise_filtered'] = True
        
        report['final_shape'] = data_clean.shape
        report['rows_removed'] = data.shape[0] - data_clean.shape[0]
        
        self.quality_report = report
        return data_clean, report
    
    def fit_transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Fit and transform in one step.
        
        Args:
            data: DataFrame to clean
            sensor_columns: List of sensor column names
            
        Returns:
            Tuple of (cleaned_data, quality_report)
        """
        self.fit(data, sensor_columns)
        return self.transform(data, sensor_columns)
    
    def _handle_missing(self, data: pd.DataFrame, sensor_columns: List[str]) -> pd.DataFrame:
        """Handle missing values based on strategy."""
        if self.missing_strategy == 'interpolate':
            data[sensor_columns] = data[sensor_columns].interpolate(method='linear', limit_direction='both')
        elif self.missing_strategy == 'forward_fill':
            data[sensor_columns] = data[sensor_columns].fillna(method='ffill')
            # Backward fill remaining
            data[sensor_columns] = data[sensor_columns].fillna(method='bfill')
        elif self.missing_strategy == 'backward_fill':
            data[sensor_columns] = data[sensor_columns].fillna(method='bfill')
            # Forward fill remaining
            data[sensor_columns] = data[sensor_columns].fillna(method='ffill')
        elif self.missing_strategy == 'mean':
            data[sensor_columns] = data[sensor_columns].fillna(data[sensor_columns].mean())
        elif self.missing_strategy == 'median':
            data[sensor_columns] = data[sensor_columns].fillna(data[sensor_columns].median())
        elif self.missing_strategy == 'drop':
            data = data.dropna(subset=sensor_columns)
        
        return data
    
    def _fit_iqr(self, data: pd.DataFrame, sensor_columns: List[str]) -> Dict:
        """Fit IQR outlier detection parameters."""
        params = {}
        for col in sensor_columns:
            q25, q75 = data[col].quantile([0.25, 0.75])
            iqr = q75 - q25
            lower = q25 - 1.5 * iqr
            upper = q75 + 1.5 * iqr
            params[col] = {'lower': lower, 'upper': upper}
        return params
    
    def _fit_isolation_forest(self, data: pd.DataFrame, sensor_columns: List[str]) -> Dict:
        """Fit Isolation Forest outlier detection."""
        iso_forest = IsolationForest(
            contamination=0.01,  # Expect 1% outliers
            random_state=42,
            n_jobs=-1
        )
        iso_forest.fit(data[sensor_columns])
        return {'model': iso_forest}
    
    def _fit_zscore(self, data: pd.DataFrame, sensor_columns: List[str]) -> Dict:
        """Fit Z-score outlier detection parameters."""
        params = {}
        for col in sensor_columns:
            mean = data[col].mean()
            std = data[col].std()
            params[col] = {'mean': mean, 'std': std, 'threshold': 3.0}
        return params
    
    def _detect_outliers(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str]
    ) -> Tuple[pd.DataFrame, Dict]:
        """Detect outliers using fitted parameters."""
        outlier_mask = pd.DataFrame(False, index=data.index, columns=sensor_columns)
        outlier_counts = {}
        
        if self.outlier_method == 'iqr':
            for col in sensor_columns:
                params = self.outlier_params[col]
                mask = (data[col] < params['lower']) | (data[col] > params['upper'])
                outlier_mask[col] = mask
                outlier_counts[col] = mask.sum()
        
        elif self.outlier_method == 'isolation_forest':
            model = self.outlier_params['model']
            predictions = model.predict(data[sensor_columns])
            # -1 for outliers, 1 for inliers
            outlier_rows = predictions == -1
            outlier_mask[:] = outlier_rows[:, np.newaxis]
            outlier_counts['total_rows'] = outlier_rows.sum()
        
        elif self.outlier_method == 'zscore':
            for col in sensor_columns:
                params = self.outlier_params[col]
                z_scores = np.abs((data[col] - params['mean']) / params['std'])
                mask = z_scores > params['threshold']
                outlier_mask[col] = mask
                outlier_counts[col] = mask.sum()
        
        return outlier_mask, outlier_counts
    
    def _handle_outliers(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        outlier_mask: pd.DataFrame
    ) -> Tuple[pd.DataFrame, Dict]:
        """Handle detected outliers based on action."""
        handled_counts = {}
        
        if self.outlier_action == 'cap':
            # Cap outliers at threshold
            if self.outlier_method == 'iqr':
                for col in sensor_columns:
                    params = self.outlier_params[col]
                    data.loc[outlier_mask[col] & (data[col] < params['lower']), col] = params['lower']
                    data.loc[outlier_mask[col] & (data[col] > params['upper']), col] = params['upper']
                    handled_counts[col] = outlier_mask[col].sum()
        
        elif self.outlier_action == 'remove':
            # Remove rows with any outliers
            rows_to_remove = outlier_mask.any(axis=1)
            data = data[~rows_to_remove]
            handled_counts['rows_removed'] = rows_to_remove.sum()
        
        elif self.outlier_action == 'nan':
            # Replace outliers with NaN, then handle missing
            for col in sensor_columns:
                data.loc[outlier_mask[col], col] = np.nan
                handled_counts[col] = outlier_mask[col].sum()
            # Handle the new NaNs
            data = self._handle_missing(data, sensor_columns)
        
        return data, handled_counts
    
    def _apply_noise_filter(self, data: pd.DataFrame, sensor_columns: List[str]) -> pd.DataFrame:
        """Apply noise filtering to sensor data."""
        if self.noise_filter == 'moving_average':
            window = 5
            for col in sensor_columns:
                data[col] = data[col].rolling(window=window, center=True, min_periods=1).mean()
        
        elif self.noise_filter == 'savgol':
            window_length = 11
            polyorder = 3
            for col in sensor_columns:
                # Savitzky-Golay filter
                if len(data) >= window_length:
                    data[col] = signal.savgol_filter(
                        data[col], 
                        window_length, 
                        polyorder,
                        mode='nearest'
                    )
        
        return data


# Standalone utility functions

def detect_outliers_iqr(
    data: pd.DataFrame, 
    columns: List[str], 
    multiplier: float = 1.5
) -> pd.DataFrame:
    """
    Detect outliers using IQR method.
    
    Args:
        data: DataFrame with sensor data
        columns: Columns to check for outliers
        multiplier: IQR multiplier (1.5 = standard, 3.0 = extreme)
        
    Returns:
        Boolean DataFrame indicating outliers
    """
    outlier_mask = pd.DataFrame(False, index=data.index, columns=columns)
    
    for col in columns:
        q25, q75 = data[col].quantile([0.25, 0.75])
        iqr = q75 - q25
        lower = q25 - multiplier * iqr
        upper = q75 + multiplier * iqr
        outlier_mask[col] = (data[col] < lower) | (data[col] > upper)
    
    return outlier_mask


def detect_outliers_isolation_forest(
    data: pd.DataFrame, 
    columns: List[str], 
    contamination: float = 0.01
) -> np.ndarray:
    """
    Detect outliers using Isolation Forest.
    
    Args:
        data: DataFrame with sensor data
        columns: Columns to use for outlier detection
        contamination: Expected proportion of outliers
        
    Returns:
        Boolean array indicating outlier rows
    """
    iso_forest = IsolationForest(
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )
    predictions = iso_forest.fit_predict(data[columns])
    return predictions == -1  # -1 indicates outliers


def handle_missing_values(
    data: pd.DataFrame, 
    columns: List[str], 
    strategy: str = 'interpolate'
) -> pd.DataFrame:
    """
    Handle missing values in specified columns.
    
    Args:
        data: DataFrame with missing values
        columns: Columns to handle
        strategy: Strategy to use ('interpolate', 'forward_fill', 'mean', etc.)
        
    Returns:
        DataFrame with missing values handled
    """
    data_clean = data.copy()
    
    if strategy == 'interpolate':
        data_clean[columns] = data_clean[columns].interpolate(method='linear', limit_direction='both')
    elif strategy == 'forward_fill':
        data_clean[columns] = data_clean[columns].fillna(method='ffill').fillna(method='bfill')
    elif strategy == 'mean':
        data_clean[columns] = data_clean[columns].fillna(data_clean[columns].mean())
    elif strategy == 'median':
        data_clean[columns] = data_clean[columns].fillna(data_clean[columns].median())
    elif strategy == 'drop':
        data_clean = data_clean.dropna(subset=columns)
    
    return data_clean


def filter_noise_moving_average(
    data: pd.DataFrame, 
    columns: List[str], 
    window: int = 5
) -> pd.DataFrame:
    """
    Apply moving average noise filter.
    
    Args:
        data: DataFrame with noisy data
        columns: Columns to filter
        window: Window size for moving average
        
    Returns:
        DataFrame with filtered data
    """
    data_filtered = data.copy()
    for col in columns:
        data_filtered[col] = data[col].rolling(window=window, center=True, min_periods=1).mean()
    return data_filtered


def filter_noise_savitzky_golay(
    data: pd.DataFrame, 
    columns: List[str], 
    window_length: int = 11, 
    polyorder: int = 3
) -> pd.DataFrame:
    """
    Apply Savitzky-Golay noise filter.
    
    Args:
        data: DataFrame with noisy data
        columns: Columns to filter
        window_length: Length of filter window (must be odd)
        polyorder: Order of polynomial to fit
        
    Returns:
        DataFrame with filtered data
    """
    data_filtered = data.copy()
    for col in columns:
        if len(data) >= window_length:
            data_filtered[col] = signal.savgol_filter(
                data[col], 
                window_length, 
                polyorder,
                mode='nearest'
            )
    return data_filtered
