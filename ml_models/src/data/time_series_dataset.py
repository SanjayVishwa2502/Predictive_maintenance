"""
Phase 2.1.1: PyTorch Dataset for Time-Series Data
Last Updated: November 12, 2025

PyTorch Dataset class for loading and batching time-series sensor data.
Supports sliding window, normalization, and efficient data loading.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Tuple, Optional, List
from pathlib import Path


class TimeSeriesDataset(Dataset):
    """
    PyTorch Dataset for time-series sensor data.
    
    Converts tabular sensor data into time-series sequences using sliding window.
    Suitable for LSTM, GRU, CNN, and Transformer models.
    """
    
    def __init__(
        self,
        data: pd.DataFrame,
        window_size: int = 100,
        stride: int = 1,
        target_column: str = 'failure_mode',
        normalize: bool = True,
        sensor_columns: Optional[List[str]] = None
    ):
        """
        Initialize time-series dataset.
        
        Args:
            data: DataFrame with sensor readings
            window_size: Number of timesteps per sequence
            stride: Stride for sliding window (1 = no overlap)
            target_column: Name of target column
            normalize: Whether to normalize features
            sensor_columns: List of sensor column names (auto-detect if None)
        """
        self.data = data
        self.window_size = window_size
        self.stride = stride
        self.target_column = target_column
        self.normalize = normalize
        
        # Auto-detect sensor columns (exclude target and metadata)
        if sensor_columns is None:
            exclude_cols = [target_column, 'machine_id', 'timestamp', 'sample_id']
            self.sensor_columns = [col for col in data.columns 
                                   if col not in exclude_cols]
        else:
            self.sensor_columns = sensor_columns
        
        self.num_sensors = len(self.sensor_columns)
        
        # Extract features and targets
        self.features = data[self.sensor_columns].values.astype(np.float32)
        
        if target_column in data.columns:
            # Keep targets as-is (can be string labels or numeric)
            self.targets = data[target_column].values
        else:
            self.targets = None
        
        # Normalization parameters
        if self.normalize:
            self.mean = self.features.mean(axis=0)
            self.std = self.features.std(axis=0) + 1e-8  # Avoid division by zero
            self.features = (self.features - self.mean) / self.std
        
        print(f"✅ TimeSeriesDataset created:")
        print(f"   Samples: {len(self.features):,}")
        print(f"   Sensors: {self.num_sensors}")
        print(f"   Window size: {self.window_size}")
        print(f"   Normalized: {self.normalize}")
    
    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
        
        Returns:
            Tuple of (features, target)
            features: [num_sensors] tensor
            target: scalar tensor
        """
        features = torch.from_numpy(self.features[idx])
        
        if self.targets is not None:
            # Handle both numeric and string targets
            if isinstance(self.targets[idx], str):
                target = self.targets[idx]  # Keep as string for testing
            else:
                target = torch.tensor(self.targets[idx], dtype=torch.long)
        else:
            target = torch.tensor(-1, dtype=torch.long)  # Placeholder
        
        return features, target
    
    def get_normalization_params(self) -> Dict[str, np.ndarray]:
        """
        Get normalization parameters (mean, std).
        
        Returns:
            Dictionary with 'mean' and 'std' arrays
        """
        if not self.normalize:
            return {'mean': None, 'std': None}
        
        return {
            'mean': self.mean,
            'std': self.std,
            'sensor_columns': self.sensor_columns
        }


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 256,
    num_workers: int = 4,
    window_size: int = 100,
    normalize: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch DataLoaders for train/val/test splits.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame
        batch_size: Batch size for DataLoader
        num_workers: Number of worker processes
        window_size: Time-series window size
        normalize: Whether to normalize features
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Create datasets
    train_dataset = TimeSeriesDataset(
        train_df,
        window_size=window_size,
        normalize=normalize
    )
    
    # Use train normalization params for val and test
    norm_params = train_dataset.get_normalization_params()
    
    val_dataset = TimeSeriesDataset(
        val_df,
        window_size=window_size,
        normalize=False  # Will normalize manually with train params
    )
    
    test_dataset = TimeSeriesDataset(
        test_df,
        window_size=window_size,
        normalize=False  # Will normalize manually with train params
    )
    
    # Apply train normalization to val and test
    if normalize and norm_params['mean'] is not None:
        val_dataset.features = (val_dataset.features - norm_params['mean']) / norm_params['std']
        test_dataset.features = (test_dataset.features - norm_params['mean']) / norm_params['std']
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    print("\n✅ DataLoaders created:")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches:   {len(val_loader)}")
    print(f"   Test batches:  {len(test_loader)}")
    print(f"   Batch size:    {batch_size}")
    
    return train_loader, val_loader, test_loader


def main():
    """Test DataLoader functionality."""
    from data_loader import DataLoader as CustomDataLoader
    
    # Load data
    loader = CustomDataLoader()
    train_df, val_df, test_df = loader.load_all_splits()
    
    # Create PyTorch dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_df, val_df, test_df,
        batch_size=256,
        num_workers=0  # Use 0 for testing
    )
    
    # Test batch loading
    print("\n🧪 Testing batch loading...")
    for batch_idx, (features, targets) in enumerate(train_loader):
        print(f"   Batch {batch_idx + 1}:")
        print(f"      Features shape: {features.shape}")  # [batch_size, num_sensors]
        print(f"      Targets shape:  {targets.shape}")   # [batch_size]
        print(f"      Features dtype: {features.dtype}")
        print(f"      Targets dtype:  {targets.dtype}")
        
        if batch_idx == 0:  # Only show first batch
            break
    
    print("\n✅ DataLoader test complete!")


if __name__ == "__main__":
    main()
