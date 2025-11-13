"""
Data Splitting Module - Phase 2.1.3

This module provides train/validation/test splitting strategies:
1. Stratified split (balanced classes)
2. Temporal split (no data leakage)
3. Per-machine split (test generalization)
4. Data leakage verification

Author: Phase 2.1.3 Data Preprocessing
Date: November 12, 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split, StratifiedKFold
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class DataSplitter:
    """
    Comprehensive data splitting with multiple strategies.
    
    Strategies:
    1. Stratified: Maintain class balance across splits
    2. Temporal: Split by time (for time-series data)
    3. Per-machine: Test on different machines
    4. Combined: Stratified + temporal
    """
    
    def __init__(
        self,
        strategy: str = 'stratified',
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42
    ):
        """
        Initialize data splitter.
        
        Args:
            strategy: Split strategy
                - 'stratified': Stratified by class
                - 'temporal': Split by timestamp
                - 'per_machine': Split by machine_id
                - 'stratified_temporal': Stratified + temporal
            train_size: Fraction for training (0.7 = 70%)
            val_size: Fraction for validation (0.15 = 15%)
            test_size: Fraction for test (0.15 = 15%)
            random_state: Random seed
        """
        self.strategy = strategy
        self.train_size = train_size
        self.val_size = val_size
        self.test_size = test_size
        self.random_state = random_state
        
        # Validate sizes
        total = train_size + val_size + test_size
        if not np.isclose(total, 1.0):
            raise ValueError(f"Split sizes must sum to 1.0, got {total}")
    
    def split(
        self,
        data: pd.DataFrame,
        target_column: str = 'failure_mode',
        time_column: Optional[str] = 'timestamp',
        machine_column: Optional[str] = 'machine_id'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            data: DataFrame to split
            target_column: Target column name (for stratified)
            time_column: Time column name (for temporal)
            machine_column: Machine ID column (for per-machine)
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        if self.strategy == 'stratified':
            return self._split_stratified(data, target_column)
        elif self.strategy == 'temporal':
            return self._split_temporal(data, time_column)
        elif self.strategy == 'per_machine':
            return self._split_per_machine(data, machine_column, target_column)
        elif self.strategy == 'stratified_temporal':
            return self._split_stratified_temporal(data, target_column, time_column)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def _split_stratified(
        self,
        data: pd.DataFrame,
        target_column: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Stratified split maintaining class balance.
        """
        # First split: train vs (val + test)
        train_data, temp_data = train_test_split(
            data,
            train_size=self.train_size,
            stratify=data[target_column],
            random_state=self.random_state
        )
        
        # Second split: val vs test
        val_ratio = self.val_size / (self.val_size + self.test_size)
        val_data, test_data = train_test_split(
            temp_data,
            train_size=val_ratio,
            stratify=temp_data[target_column],
            random_state=self.random_state
        )
        
        return train_data, val_data, test_data
    
    def _split_temporal(
        self,
        data: pd.DataFrame,
        time_column: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Temporal split (no data leakage).
        Older data = train, recent data = test.
        """
        # Sort by time
        data_sorted = data.sort_values(time_column).reset_index(drop=True)
        
        # Calculate split indices
        n_samples = len(data_sorted)
        train_end = int(n_samples * self.train_size)
        val_end = int(n_samples * (self.train_size + self.val_size))
        
        train_data = data_sorted.iloc[:train_end]
        val_data = data_sorted.iloc[train_end:val_end]
        test_data = data_sorted.iloc[val_end:]
        
        return train_data, val_data, test_data
    
    def _split_per_machine(
        self,
        data: pd.DataFrame,
        machine_column: str,
        target_column: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split by machine (test generalization to new machines).
        """
        machines = data[machine_column].unique()
        n_machines = len(machines)
        
        # Shuffle machines
        np.random.seed(self.random_state)
        machines_shuffled = np.random.permutation(machines)
        
        # Split machines
        train_end = int(n_machines * self.train_size)
        val_end = int(n_machines * (self.train_size + self.val_size))
        
        train_machines = machines_shuffled[:train_end]
        val_machines = machines_shuffled[train_end:val_end]
        test_machines = machines_shuffled[val_end:]
        
        # Split data
        train_data = data[data[machine_column].isin(train_machines)]
        val_data = data[data[machine_column].isin(val_machines)]
        test_data = data[data[machine_column].isin(test_machines)]
        
        return train_data, val_data, test_data
    
    def _split_stratified_temporal(
        self,
        data: pd.DataFrame,
        target_column: str,
        time_column: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Combined stratified + temporal split.
        Maintains class balance while respecting temporal order.
        """
        # Sort by time
        data_sorted = data.sort_values(time_column).reset_index(drop=True)
        
        # Split by class
        train_list = []
        val_list = []
        test_list = []
        
        for class_label in data_sorted[target_column].unique():
            class_data = data_sorted[data_sorted[target_column] == class_label]
            
            # Temporal split within class
            n_samples = len(class_data)
            train_end = int(n_samples * self.train_size)
            val_end = int(n_samples * (self.train_size + self.val_size))
            
            train_list.append(class_data.iloc[:train_end])
            val_list.append(class_data.iloc[train_end:val_end])
            test_list.append(class_data.iloc[val_end:])
        
        train_data = pd.concat(train_list, ignore_index=True)
        val_data = pd.concat(val_list, ignore_index=True)
        test_data = pd.concat(test_list, ignore_index=True)
        
        return train_data, val_data, test_data
    
    def get_split_report(
        self,
        train_data: pd.DataFrame,
        val_data: pd.DataFrame,
        test_data: pd.DataFrame,
        target_column: str = 'failure_mode'
    ) -> Dict:
        """
        Generate report on split statistics.
        
        Args:
            train_data: Training DataFrame
            val_data: Validation DataFrame
            test_data: Test DataFrame
            target_column: Target column name
            
        Returns:
            Dictionary with split statistics
        """
        report = {
            'strategy': self.strategy,
            'train_size': len(train_data),
            'val_size': len(val_data),
            'test_size': len(test_data),
            'total_size': len(train_data) + len(val_data) + len(test_data),
            'train_ratio': len(train_data) / (len(train_data) + len(val_data) + len(test_data)),
            'val_ratio': len(val_data) / (len(train_data) + len(val_data) + len(test_data)),
            'test_ratio': len(test_data) / (len(train_data) + len(val_data) + len(test_data)),
            'train_class_distribution': dict(Counter(train_data[target_column])),
            'val_class_distribution': dict(Counter(val_data[target_column])),
            'test_class_distribution': dict(Counter(test_data[target_column]))
        }
        return report


# Standalone utility functions

def stratified_split(
    data: pd.DataFrame,
    target_column: str,
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified split maintaining class balance.
    
    Args:
        data: DataFrame to split
        target_column: Target column name
        train_size: Training set fraction
        val_size: Validation set fraction
        test_size: Test set fraction
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    splitter = DataSplitter(
        strategy='stratified',
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state
    )
    return splitter.split(data, target_column=target_column)


def temporal_split(
    data: pd.DataFrame,
    time_column: str,
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Temporal split (no data leakage).
    
    Args:
        data: DataFrame to split
        time_column: Time column name
        train_size: Training set fraction
        val_size: Validation set fraction
        test_size: Test set fraction
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    splitter = DataSplitter(
        strategy='temporal',
        train_size=train_size,
        val_size=val_size,
        test_size=test_size
    )
    return splitter.split(data, time_column=time_column)


def per_machine_split(
    data: pd.DataFrame,
    machine_column: str,
    target_column: str,
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split by machine (test generalization).
    
    Args:
        data: DataFrame to split
        machine_column: Machine ID column
        target_column: Target column name
        train_size: Training set fraction
        val_size: Validation set fraction
        test_size: Test set fraction
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    splitter = DataSplitter(
        strategy='per_machine',
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state
    )
    return splitter.split(data, target_column=target_column, machine_column=machine_column)


def verify_no_data_leakage(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    identifier_columns: List[str] = ['machine_id', 'timestamp']
) -> Dict:
    """
    Verify no data leakage between splits.
    
    Args:
        train_data: Training DataFrame
        val_data: Validation DataFrame
        test_data: Test DataFrame
        identifier_columns: Columns to check for overlap
        
    Returns:
        Dictionary with leakage report
    """
    report = {
        'leakage_detected': False,
        'train_val_overlap': 0,
        'train_test_overlap': 0,
        'val_test_overlap': 0,
        'details': []
    }
    
    for col in identifier_columns:
        if col not in train_data.columns:
            continue
        
        train_ids = set(train_data[col].unique())
        val_ids = set(val_data[col].unique())
        test_ids = set(test_data[col].unique())
        
        # Check overlaps
        train_val_overlap = train_ids.intersection(val_ids)
        train_test_overlap = train_ids.intersection(test_ids)
        val_test_overlap = val_ids.intersection(test_ids)
        
        if train_val_overlap or train_test_overlap or val_test_overlap:
            report['leakage_detected'] = True
            report['train_val_overlap'] += len(train_val_overlap)
            report['train_test_overlap'] += len(train_test_overlap)
            report['val_test_overlap'] += len(val_test_overlap)
            
            report['details'].append({
                'column': col,
                'train_val_overlap': list(train_val_overlap)[:10],  # First 10
                'train_test_overlap': list(train_test_overlap)[:10],
                'val_test_overlap': list(val_test_overlap)[:10]
            })
    
    return report


def verify_class_balance(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    target_column: str,
    tolerance: float = 0.05
) -> Dict:
    """
    Verify class balance is maintained across splits.
    
    Args:
        train_data: Training DataFrame
        val_data: Validation DataFrame
        test_data: Test DataFrame
        target_column: Target column name
        tolerance: Acceptable deviation in class proportions (0.05 = 5%)
        
    Returns:
        Dictionary with balance report
    """
    # Compute class proportions
    train_props = train_data[target_column].value_counts(normalize=True).to_dict()
    val_props = val_data[target_column].value_counts(normalize=True).to_dict()
    test_props = test_data[target_column].value_counts(normalize=True).to_dict()
    
    # Check all classes
    all_classes = set(train_props.keys()).union(val_props.keys()).union(test_props.keys())
    
    report = {
        'balanced': True,
        'class_proportions': {
            'train': train_props,
            'val': val_props,
            'test': test_props
        },
        'imbalanced_classes': []
    }
    
    for cls in all_classes:
        train_prop = train_props.get(cls, 0)
        val_prop = val_props.get(cls, 0)
        test_prop = test_props.get(cls, 0)
        
        # Check if proportions are within tolerance
        max_deviation = max(
            abs(train_prop - val_prop),
            abs(train_prop - test_prop),
            abs(val_prop - test_prop)
        )
        
        if max_deviation > tolerance:
            report['balanced'] = False
            report['imbalanced_classes'].append({
                'class': cls,
                'train_prop': train_prop,
                'val_prop': val_prop,
                'test_prop': test_prop,
                'max_deviation': max_deviation
            })
    
    return report


def create_kfold_splits(
    data: pd.DataFrame,
    target_column: str,
    n_splits: int = 5,
    stratified: bool = True,
    random_state: int = 42
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Create K-fold cross-validation splits.
    
    Args:
        data: DataFrame to split
        target_column: Target column name
        n_splits: Number of folds
        stratified: Whether to use stratified split
        random_state: Random seed
        
    Returns:
        List of (train_df, val_df) tuples for each fold
    """
    if stratified:
        kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = kfold.split(data, data[target_column])
    else:
        from sklearn.model_selection import KFold
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = kfold.split(data)
    
    fold_data = []
    for train_idx, val_idx in splits:
        train_df = data.iloc[train_idx]
        val_df = data.iloc[val_idx]
        fold_data.append((train_df, val_df))
    
    return fold_data


def analyze_split_quality(
    train_data: pd.DataFrame,
    val_data: pd.DataFrame,
    test_data: pd.DataFrame,
    target_column: str,
    identifier_columns: List[str] = ['machine_id']
) -> Dict:
    """
    Comprehensive split quality analysis.
    
    Args:
        train_data: Training DataFrame
        val_data: Validation DataFrame
        test_data: Test DataFrame
        target_column: Target column name
        identifier_columns: Columns to check for leakage
        
    Returns:
        Dictionary with quality metrics
    """
    # Get split report
    splitter = DataSplitter()
    split_report = splitter.get_split_report(train_data, val_data, test_data, target_column)
    
    # Check data leakage
    leakage_report = verify_no_data_leakage(train_data, val_data, test_data, identifier_columns)
    
    # Check class balance
    balance_report = verify_class_balance(train_data, val_data, test_data, target_column)
    
    # Overall quality score
    quality_score = 100.0
    if leakage_report['leakage_detected']:
        quality_score -= 50.0
    if not balance_report['balanced']:
        quality_score -= 20.0
    
    return {
        'quality_score': quality_score,
        'split_report': split_report,
        'leakage_report': leakage_report,
        'balance_report': balance_report,
        'passed': quality_score >= 80.0
    }
