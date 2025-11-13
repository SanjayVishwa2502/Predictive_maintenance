"""
Classical Machine Learning Models for Predictive Maintenance

This module contains implementations of classical ML models:
- Random Forest: Binary failure detection (normal vs fault)
- XGBoost: Multi-class failure type classification (15 classes)
- LightGBM: Remaining Useful Life (RUL) regression
- One-Class SVM: Anomaly detection (novelty detection)

Each model is designed for a specific task in the predictive maintenance pipeline.
"""

from .random_forest import RandomForestFailureDetector
from .xgboost_model import XGBoostFailureClassifier
from .lightgbm_model import LightGBMRULRegressor
from .svm_anomaly import OneClassSVMAnomalyDetector

__all__ = [
    'RandomForestFailureDetector',
    'XGBoostFailureClassifier',
    'LightGBMRULRegressor',
    'OneClassSVMAnomalyDetector'
]

__version__ = '1.0.0'
