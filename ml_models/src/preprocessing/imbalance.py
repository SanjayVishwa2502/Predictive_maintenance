"""
Class Imbalance Handling Module - Phase 2.1.3

This module provides utilities for handling class imbalance:
1. SMOTE (Synthetic Minority Over-sampling Technique)
2. Class weights computation for loss functions
3. Focal loss weights for hard examples
4. Stratified sampling

Author: Phase 2.1.3 Data Preprocessing
Date: November 12, 2025
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from collections import Counter
from sklearn.utils import class_weight
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler, TomekLinks
from imblearn.combine import SMOTETomek, SMOTEENN
import warnings
warnings.filterwarnings('ignore')


class ClassImbalanceHandler:
    """
    Comprehensive class imbalance handling.
    
    Strategies:
    1. Oversampling (SMOTE, ADASYN)
    2. Undersampling (Random, Tomek Links)
    3. Combined (SMOTE + Tomek, SMOTE + ENN)
    4. Class weights for loss functions
    """
    
    def __init__(
        self,
        strategy: str = 'smote',
        sampling_ratio: Optional[float] = None,
        random_state: int = 42
    ):
        """
        Initialize imbalance handler.
        
        Args:
            strategy: Sampling strategy
                - 'smote': SMOTE oversampling
                - 'adasyn': Adaptive Synthetic sampling
                - 'borderline_smote': Borderline SMOTE
                - 'random_undersample': Random undersampling
                - 'tomek': Tomek Links undersampling
                - 'smote_tomek': Combined SMOTE + Tomek
                - 'smote_enn': Combined SMOTE + Edited Nearest Neighbors
                - 'class_weights': Compute class weights only
            sampling_ratio: Desired ratio of minority to majority class
                - None: Auto balance (50-50)
                - 0.5: Half the majority class size
                - 1.0: Equal to majority class
            random_state: Random seed for reproducibility
        """
        self.strategy = strategy
        self.sampling_ratio = sampling_ratio
        self.random_state = random_state
        self.sampler = None
        self.class_weights = None
        
    def fit_resample(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        sensor_columns: List[str]
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit and apply resampling.
        
        Args:
            X: Feature DataFrame
            y: Target Series (class labels)
            sensor_columns: List of sensor column names to resample
            
        Returns:
            Tuple of (resampled_X, resampled_y)
        """
        if self.strategy == 'class_weights':
            # Don't resample, just compute weights
            self.class_weights = self._compute_class_weights(y)
            return X, y
        
        # Separate sensor and metadata columns
        X_sensors = X[sensor_columns]
        X_metadata = X.drop(columns=sensor_columns)
        
        # Create sampler
        self.sampler = self._create_sampler()
        
        # Resample
        X_sensors_resampled, y_resampled = self.sampler.fit_resample(X_sensors, y)
        
        # Recreate metadata for resampled data
        # For oversampling: duplicate metadata
        # For undersampling: select metadata
        if len(y_resampled) > len(y):
            # Oversampling - duplicate metadata
            original_indices = np.arange(len(X))
            resampled_indices = []
            
            # Map resampled samples back to original indices
            for i in range(len(y_resampled)):
                # Find closest match in original data
                distances = np.sum((X_sensors.values - X_sensors_resampled.iloc[i].values) ** 2, axis=1)
                closest_idx = np.argmin(distances)
                resampled_indices.append(closest_idx)
            
            X_metadata_resampled = X_metadata.iloc[resampled_indices].reset_index(drop=True)
        else:
            # Undersampling - select metadata
            # Find which samples were kept
            kept_indices = []
            for i in range(len(y_resampled)):
                distances = np.sum((X_sensors.values - X_sensors_resampled.iloc[i].values) ** 2, axis=1)
                closest_idx = np.argmin(distances)
                kept_indices.append(closest_idx)
            
            X_metadata_resampled = X_metadata.iloc[kept_indices].reset_index(drop=True)
        
        # Combine sensors and metadata
        X_sensors_resampled = pd.DataFrame(X_sensors_resampled, columns=sensor_columns)
        X_resampled = pd.concat([X_metadata_resampled, X_sensors_resampled], axis=1)
        y_resampled = pd.Series(y_resampled, name=y.name)
        
        return X_resampled, y_resampled
    
    def _create_sampler(self):
        """Create appropriate sampler based on strategy."""
        sampling_strategy = self.sampling_ratio if self.sampling_ratio else 'auto'
        
        if self.strategy == 'smote':
            return SMOTE(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state,
                k_neighbors=5
            )
        elif self.strategy == 'adasyn':
            return ADASYN(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state,
                n_neighbors=5
            )
        elif self.strategy == 'borderline_smote':
            return BorderlineSMOTE(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state,
                k_neighbors=5
            )
        elif self.strategy == 'random_undersample':
            return RandomUnderSampler(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state
            )
        elif self.strategy == 'tomek':
            return TomekLinks(sampling_strategy='auto')
        elif self.strategy == 'smote_tomek':
            return SMOTETomek(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state
            )
        elif self.strategy == 'smote_enn':
            return SMOTEENN(
                sampling_strategy=sampling_strategy,
                random_state=self.random_state
            )
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def _compute_class_weights(self, y: pd.Series) -> Dict:
        """Compute class weights for imbalanced data."""
        classes = np.unique(y)
        weights = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y
        )
        return dict(zip(classes, weights))
    
    def get_class_weights(self, y: pd.Series) -> Dict:
        """
        Get class weights for loss function.
        
        Args:
            y: Target Series
            
        Returns:
            Dictionary of class -> weight
        """
        if self.class_weights is None:
            self.class_weights = self._compute_class_weights(y)
        return self.class_weights
    
    def get_sampling_report(self, y_before: pd.Series, y_after: pd.Series) -> Dict:
        """
        Generate report on sampling results.
        
        Args:
            y_before: Target before resampling
            y_after: Target after resampling
            
        Returns:
            Dictionary with sampling statistics
        """
        report = {
            'strategy': self.strategy,
            'samples_before': len(y_before),
            'samples_after': len(y_after),
            'class_distribution_before': dict(Counter(y_before)),
            'class_distribution_after': dict(Counter(y_after)),
            'imbalance_ratio_before': self._compute_imbalance_ratio(y_before),
            'imbalance_ratio_after': self._compute_imbalance_ratio(y_after)
        }
        return report
    
    def _compute_imbalance_ratio(self, y: pd.Series) -> float:
        """Compute imbalance ratio (majority/minority)."""
        counts = Counter(y)
        if len(counts) == 0:
            return 1.0
        max_count = max(counts.values())
        min_count = min(counts.values())
        return max_count / min_count if min_count > 0 else float('inf')


# Standalone utility functions

def apply_smote(
    X: pd.DataFrame,
    y: pd.Series,
    sensor_columns: List[str],
    sampling_strategy: str = 'auto',
    k_neighbors: int = 5,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE oversampling.
    
    Args:
        X: Feature DataFrame
        y: Target Series
        sensor_columns: Columns to use for SMOTE
        sampling_strategy: 'auto' or dict of class -> desired count
        k_neighbors: Number of nearest neighbors
        random_state: Random seed
        
    Returns:
        Tuple of (resampled_X, resampled_y)
    """
    handler = ClassImbalanceHandler(
        strategy='smote',
        random_state=random_state
    )
    return handler.fit_resample(X, y, sensor_columns)


def compute_class_weights(y: pd.Series, method: str = 'balanced') -> Dict:
    """
    Compute class weights for loss function.
    
    Args:
        y: Target Series
        method: 'balanced' or 'effective_samples'
            - 'balanced': n_samples / (n_classes * class_count)
            - 'effective_samples': (1 - beta) / (1 - beta^n)
        
    Returns:
        Dictionary of class -> weight
    """
    classes = np.unique(y)
    
    if method == 'balanced':
        weights = class_weight.compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y
        )
    elif method == 'effective_samples':
        # Effective number of samples (for extremely imbalanced data)
        beta = 0.9999
        class_counts = Counter(y)
        weights = []
        for cls in classes:
            n = class_counts[cls]
            effective_num = 1.0 - np.power(beta, n)
            weight = (1.0 - beta) / effective_num
            weights.append(weight)
        weights = np.array(weights)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return dict(zip(classes, weights))


def compute_focal_loss_weights(
    y: pd.Series,
    alpha: Optional[float] = None,
    gamma: float = 2.0
) -> Dict:
    """
    Compute weights for Focal Loss.
    
    Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        y: Target Series
        alpha: Weight for positive class (None = auto balance)
        gamma: Focusing parameter (higher = more focus on hard examples)
        
    Returns:
        Dictionary with focal loss parameters
    """
    class_counts = Counter(y)
    n_samples = len(y)
    
    if alpha is None:
        # Auto-compute alpha based on class distribution
        if len(class_counts) == 2:
            # Binary classification
            minority_class = min(class_counts, key=class_counts.get)
            alpha = 1 - (class_counts[minority_class] / n_samples)
        else:
            # Multi-class: use balanced weights
            alpha = [n_samples / (len(class_counts) * count) for count in class_counts.values()]
    
    return {
        'alpha': alpha,
        'gamma': gamma,
        'class_counts': class_counts
    }


def stratified_undersample(
    X: pd.DataFrame,
    y: pd.Series,
    target_count: Optional[int] = None,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Stratified random undersampling.
    
    Args:
        X: Feature DataFrame
        y: Target Series
        target_count: Target count for majority class (None = min class count)
        random_state: Random seed
        
    Returns:
        Tuple of (undersampled_X, undersampled_y)
    """
    class_counts = Counter(y)
    
    if target_count is None:
        # Use minority class count
        target_count = min(class_counts.values())
    
    # Undersample each class to target_count
    sampling_strategy = {cls: min(count, target_count) for cls, count in class_counts.items()}
    
    undersampler = RandomUnderSampler(
        sampling_strategy=sampling_strategy,
        random_state=random_state
    )
    
    X_resampled, y_resampled = undersampler.fit_resample(X, y)
    return pd.DataFrame(X_resampled, columns=X.columns), pd.Series(y_resampled, name=y.name)


def stratified_oversample(
    X: pd.DataFrame,
    y: pd.Series,
    sensor_columns: List[str],
    target_count: Optional[int] = None,
    method: str = 'smote',
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Stratified oversampling using SMOTE or duplicates.
    
    Args:
        X: Feature DataFrame
        y: Target Series
        sensor_columns: Columns to use for SMOTE
        target_count: Target count for minority classes (None = max class count)
        method: 'smote' or 'duplicate'
        random_state: Random seed
        
    Returns:
        Tuple of (oversampled_X, oversampled_y)
    """
    class_counts = Counter(y)
    
    if target_count is None:
        # Use majority class count
        target_count = max(class_counts.values())
    
    # Oversample each class to target_count
    sampling_strategy = {cls: target_count for cls in class_counts.keys()}
    
    if method == 'smote':
        handler = ClassImbalanceHandler(strategy='smote', random_state=random_state)
        handler.sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
        X_resampled, y_resampled = handler.fit_resample(X, y, sensor_columns)
    elif method == 'duplicate':
        # Simple duplication
        X_list = []
        y_list = []
        
        for cls in class_counts.keys():
            X_cls = X[y == cls]
            y_cls = y[y == cls]
            
            n_samples_needed = target_count
            n_samples_current = len(y_cls)
            
            # Duplicate samples
            n_duplicates = n_samples_needed // n_samples_current
            remainder = n_samples_needed % n_samples_current
            
            X_cls_dup = pd.concat([X_cls] * n_duplicates + [X_cls.iloc[:remainder]], ignore_index=True)
            y_cls_dup = pd.concat([y_cls] * n_duplicates + [y_cls.iloc[:remainder]], ignore_index=True)
            
            X_list.append(X_cls_dup)
            y_list.append(y_cls_dup)
        
        X_resampled = pd.concat(X_list, ignore_index=True)
        y_resampled = pd.concat(y_list, ignore_index=True)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return X_resampled, y_resampled


def analyze_class_distribution(y: pd.Series) -> Dict:
    """
    Analyze class distribution and imbalance.
    
    Args:
        y: Target Series
        
    Returns:
        Dictionary with distribution statistics
    """
    class_counts = Counter(y)
    n_samples = len(y)
    n_classes = len(class_counts)
    
    # Compute statistics
    counts = list(class_counts.values())
    max_count = max(counts)
    min_count = min(counts)
    mean_count = np.mean(counts)
    std_count = np.std(counts)
    
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    # Classify imbalance severity
    if imbalance_ratio < 1.5:
        severity = 'balanced'
    elif imbalance_ratio < 5:
        severity = 'mild'
    elif imbalance_ratio < 20:
        severity = 'moderate'
    else:
        severity = 'severe'
    
    return {
        'n_samples': n_samples,
        'n_classes': n_classes,
        'class_counts': dict(class_counts),
        'class_percentages': {cls: (count / n_samples) * 100 for cls, count in class_counts.items()},
        'max_count': max_count,
        'min_count': min_count,
        'mean_count': mean_count,
        'std_count': std_count,
        'imbalance_ratio': imbalance_ratio,
        'severity': severity,
        'recommended_strategy': _recommend_strategy(imbalance_ratio, n_classes)
    }


def _recommend_strategy(imbalance_ratio: float, n_classes: int) -> str:
    """Recommend imbalance handling strategy based on severity."""
    if imbalance_ratio < 1.5:
        return 'none (data is balanced)'
    elif imbalance_ratio < 5:
        return 'class_weights (mild imbalance)'
    elif imbalance_ratio < 20:
        return 'smote or class_weights (moderate imbalance)'
    else:
        return 'smote_tomek or focal_loss (severe imbalance)'
