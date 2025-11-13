"""
Normalization Module - Phase 2.1.3

This module provides multiple normalization strategies:
1. StandardScaler - Z-score normalization (mean=0, std=1)
2. MinMaxScaler - Min-Max scaling (0-1 range)
3. RobustScaler - Median and IQR based (outlier-resistant)
4. PerMachineNormalizer - Normalize per machine baseline

Author: Phase 2.1.3 Data Preprocessing
Date: November 12, 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class MultiScaler:
    """
    Unified interface for multiple normalization strategies.
    
    Supports:
    - 'standard': Z-score normalization (mean=0, std=1)
    - 'minmax': Min-Max scaling (0-1)
    - 'robust': Robust scaling (median, IQR)
    - 'per_machine': Per-machine normalization
    """
    
    def __init__(self, method: str = 'standard', per_machine: bool = False):
        """
        Initialize multi-scaler.
        
        Args:
            method: Normalization method
                - 'standard': StandardScaler (Z-score)
                - 'minmax': MinMaxScaler (0-1)
                - 'robust': RobustScaler (median, IQR)
            per_machine: Whether to normalize per machine_id
        """
        self.method = method
        self.per_machine = per_machine
        self.scalers = {}
        self.is_fitted = False
        
    def fit(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        machine_id_column: Optional[str] = 'machine_id'
    ) -> 'MultiScaler':
        """
        Fit scaler on training data.
        
        Args:
            data: Training DataFrame
            sensor_columns: List of sensor column names
            machine_id_column: Machine ID column (for per-machine normalization)
            
        Returns:
            self
        """
        if self.per_machine and machine_id_column in data.columns:
            # Fit separate scaler for each machine
            for machine_id in data[machine_id_column].unique():
                machine_data = data[data[machine_id_column] == machine_id]
                scaler = self._create_scaler()
                scaler.fit(machine_data[sensor_columns])
                self.scalers[machine_id] = scaler
        else:
            # Fit single scaler for all data
            scaler = self._create_scaler()
            scaler.fit(data[sensor_columns])
            self.scalers['global'] = scaler
        
        self.is_fitted = True
        return self
    
    def transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        machine_id_column: Optional[str] = 'machine_id'
    ) -> pd.DataFrame:
        """
        Transform data using fitted scaler.
        
        Args:
            data: DataFrame to normalize
            sensor_columns: List of sensor column names
            machine_id_column: Machine ID column
            
        Returns:
            Normalized DataFrame
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        data_normalized = data.copy()
        
        if self.per_machine and machine_id_column in data.columns:
            # Transform each machine separately
            for machine_id in data[machine_id_column].unique():
                mask = data[machine_id_column] == machine_id
                scaler = self.scalers.get(machine_id, self.scalers.get('global'))
                data_normalized.loc[mask, sensor_columns] = scaler.transform(
                    data.loc[mask, sensor_columns]
                )
        else:
            # Transform all data with global scaler
            scaler = self.scalers['global']
            data_normalized[sensor_columns] = scaler.transform(data[sensor_columns])
        
        return data_normalized
    
    def fit_transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        machine_id_column: Optional[str] = 'machine_id'
    ) -> pd.DataFrame:
        """
        Fit and transform in one step.
        
        Args:
            data: DataFrame to normalize
            sensor_columns: List of sensor column names
            machine_id_column: Machine ID column
            
        Returns:
            Normalized DataFrame
        """
        self.fit(data, sensor_columns, machine_id_column)
        return self.transform(data, sensor_columns, machine_id_column)
    
    def inverse_transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        machine_id_column: Optional[str] = 'machine_id'
    ) -> pd.DataFrame:
        """
        Inverse transform normalized data back to original scale.
        
        Args:
            data: Normalized DataFrame
            sensor_columns: List of sensor column names
            machine_id_column: Machine ID column
            
        Returns:
            Original scale DataFrame
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")
        
        data_original = data.copy()
        
        if self.per_machine and machine_id_column in data.columns:
            for machine_id in data[machine_id_column].unique():
                mask = data[machine_id_column] == machine_id
                scaler = self.scalers.get(machine_id, self.scalers.get('global'))
                data_original.loc[mask, sensor_columns] = scaler.inverse_transform(
                    data.loc[mask, sensor_columns]
                )
        else:
            scaler = self.scalers['global']
            data_original[sensor_columns] = scaler.inverse_transform(data[sensor_columns])
        
        return data_original
    
    def save(self, path: str):
        """
        Save fitted scaler to disk.
        
        Args:
            path: File path to save scaler
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted scaler.")
        
        save_dict = {
            'method': self.method,
            'per_machine': self.per_machine,
            'scalers': self.scalers,
            'is_fitted': self.is_fitted
        }
        
        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)
    
    @classmethod
    def load(cls, path: str) -> 'MultiScaler':
        """
        Load fitted scaler from disk.
        
        Args:
            path: File path to load scaler from
            
        Returns:
            Fitted MultiScaler instance
        """
        with open(path, 'rb') as f:
            save_dict = pickle.load(f)
        
        scaler = cls(method=save_dict['method'], per_machine=save_dict['per_machine'])
        scaler.scalers = save_dict['scalers']
        scaler.is_fitted = save_dict['is_fitted']
        return scaler
    
    def _create_scaler(self):
        """Create appropriate scaler based on method."""
        if self.method == 'standard':
            return StandardScaler()
        elif self.method == 'minmax':
            return MinMaxScaler()
        elif self.method == 'robust':
            return RobustScaler()
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def get_params(self) -> Dict:
        """Get scaler parameters."""
        if not self.is_fitted:
            return {}
        
        params = {
            'method': self.method,
            'per_machine': self.per_machine,
            'n_scalers': len(self.scalers)
        }
        
        if len(self.scalers) == 1 and 'global' in self.scalers:
            scaler = self.scalers['global']
            if self.method == 'standard':
                params['mean'] = scaler.mean_.tolist()
                params['std'] = scaler.scale_.tolist()
            elif self.method == 'minmax':
                params['min'] = scaler.data_min_.tolist()
                params['max'] = scaler.data_max_.tolist()
            elif self.method == 'robust':
                params['median'] = scaler.center_.tolist()
                params['scale'] = scaler.scale_.tolist()
        
        return params


class StandardScalerWrapper:
    """
    Wrapper for StandardScaler with additional features.
    Z-score normalization: (X - mean) / std
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def fit(self, data: pd.DataFrame, sensor_columns: List[str]) -> 'StandardScalerWrapper':
        """Fit scaler on training data."""
        self.scaler.fit(data[sensor_columns])
        self.sensor_columns = sensor_columns
        self.is_fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted.")
        data_norm = data.copy()
        data_norm[self.sensor_columns] = self.scaler.transform(data[self.sensor_columns])
        return data_norm
    
    def fit_transform(self, data: pd.DataFrame, sensor_columns: List[str]) -> pd.DataFrame:
        """Fit and transform."""
        self.fit(data, sensor_columns)
        return self.transform(data)
    
    def inverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted.")
        data_orig = data.copy()
        data_orig[self.sensor_columns] = self.scaler.inverse_transform(data[self.sensor_columns])
        return data_orig


class MinMaxScalerWrapper:
    """
    Wrapper for MinMaxScaler with additional features.
    Min-Max normalization: (X - min) / (max - min)
    Scales data to [0, 1] range (good for neural networks).
    """
    
    def __init__(self, feature_range: Tuple[float, float] = (0, 1)):
        self.scaler = MinMaxScaler(feature_range=feature_range)
        self.is_fitted = False
    
    def fit(self, data: pd.DataFrame, sensor_columns: List[str]) -> 'MinMaxScalerWrapper':
        """Fit scaler on training data."""
        self.scaler.fit(data[sensor_columns])
        self.sensor_columns = sensor_columns
        self.is_fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted.")
        data_norm = data.copy()
        data_norm[self.sensor_columns] = self.scaler.transform(data[self.sensor_columns])
        return data_norm
    
    def fit_transform(self, data: pd.DataFrame, sensor_columns: List[str]) -> pd.DataFrame:
        """Fit and transform."""
        self.fit(data, sensor_columns)
        return self.transform(data)
    
    def inverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted.")
        data_orig = data.copy()
        data_orig[self.sensor_columns] = self.scaler.inverse_transform(data[self.sensor_columns])
        return data_orig


class RobustScalerWrapper:
    """
    Wrapper for RobustScaler with additional features.
    Robust normalization: (X - median) / IQR
    Resistant to outliers (uses median and IQR instead of mean and std).
    """
    
    def __init__(self):
        self.scaler = RobustScaler()
        self.is_fitted = False
    
    def fit(self, data: pd.DataFrame, sensor_columns: List[str]) -> 'RobustScalerWrapper':
        """Fit scaler on training data."""
        self.scaler.fit(data[sensor_columns])
        self.sensor_columns = sensor_columns
        self.is_fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform data."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted.")
        data_norm = data.copy()
        data_norm[self.sensor_columns] = self.scaler.transform(data[self.sensor_columns])
        return data_norm
    
    def fit_transform(self, data: pd.DataFrame, sensor_columns: List[str]) -> pd.DataFrame:
        """Fit and transform."""
        self.fit(data, sensor_columns)
        return self.transform(data)
    
    def inverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Inverse transform."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted.")
        data_orig = data.copy()
        data_orig[self.sensor_columns] = self.scaler.inverse_transform(data[self.sensor_columns])
        return data_orig


class PerMachineNormalizer:
    """
    Normalize each machine separately based on its baseline.
    
    Useful when:
    - Different machines have different operating ranges
    - Want to detect deviations from machine-specific baseline
    - Machines have different sensor characteristics
    """
    
    def __init__(self, method: str = 'standard'):
        """
        Initialize per-machine normalizer.
        
        Args:
            method: Normalization method ('standard', 'minmax', 'robust')
        """
        self.method = method
        self.scalers = {}
        self.is_fitted = False
    
    def fit(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        machine_id_column: str = 'machine_id'
    ) -> 'PerMachineNormalizer':
        """
        Fit separate scaler for each machine.
        
        Args:
            data: Training DataFrame
            sensor_columns: List of sensor column names
            machine_id_column: Column containing machine IDs
            
        Returns:
            self
        """
        self.sensor_columns = sensor_columns
        self.machine_id_column = machine_id_column
        
        # Fit scaler for each machine
        for machine_id in data[machine_id_column].unique():
            machine_data = data[data[machine_id_column] == machine_id]
            
            if self.method == 'standard':
                scaler = StandardScaler()
            elif self.method == 'minmax':
                scaler = MinMaxScaler()
            elif self.method == 'robust':
                scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown method: {self.method}")
            
            scaler.fit(machine_data[sensor_columns])
            self.scalers[machine_id] = scaler
        
        self.is_fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using per-machine scalers.
        
        Args:
            data: DataFrame to normalize
            
        Returns:
            Normalized DataFrame
        """
        if not self.is_fitted:
            raise RuntimeError("Normalizer not fitted.")
        
        data_normalized = data.copy()
        
        for machine_id in data[self.machine_id_column].unique():
            mask = data[self.machine_id_column] == machine_id
            
            # Use machine-specific scaler if available, otherwise skip
            if machine_id in self.scalers:
                scaler = self.scalers[machine_id]
                data_normalized.loc[mask, self.sensor_columns] = scaler.transform(
                    data.loc[mask, self.sensor_columns]
                )
            else:
                # New machine not seen during training - use first available scaler
                # or raise warning
                print(f"Warning: Machine {machine_id} not seen during training. Skipping normalization.")
        
        return data_normalized
    
    def fit_transform(
        self, 
        data: pd.DataFrame, 
        sensor_columns: List[str],
        machine_id_column: str = 'machine_id'
    ) -> pd.DataFrame:
        """Fit and transform."""
        self.fit(data, sensor_columns, machine_id_column)
        return self.transform(data)
    
    def get_machine_baselines(self) -> Dict:
        """
        Get baseline parameters for each machine.
        
        Returns:
            Dictionary of machine_id -> baseline parameters
        """
        if not self.is_fitted:
            return {}
        
        baselines = {}
        for machine_id, scaler in self.scalers.items():
            if self.method == 'standard':
                baselines[machine_id] = {
                    'mean': scaler.mean_.tolist(),
                    'std': scaler.scale_.tolist()
                }
            elif self.method == 'minmax':
                baselines[machine_id] = {
                    'min': scaler.data_min_.tolist(),
                    'max': scaler.data_max_.tolist()
                }
            elif self.method == 'robust':
                baselines[machine_id] = {
                    'median': scaler.center_.tolist(),
                    'iqr_scale': scaler.scale_.tolist()
                }
        
        return baselines
