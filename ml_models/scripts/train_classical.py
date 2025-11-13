"""
Unified Training Script for Classical ML Models

Train all 4 baseline models:
1. Random Forest (Binary Classification)
2. XGBoost (Multi-Class Classification)
3. LightGBM (RUL Regression)
4. One-Class SVM (Anomaly Detection)

Usage:
    python train_classical.py --model all --tune --cv 5
    python train_classical.py --model random_forest
    python train_classical.py --model xgboost --tune
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models.classical import (
    RandomForestFailureDetector,
    XGBoostFailureClassifier,
    LightGBMRULRegressor,
    OneClassSVMAnomalyDetector
)


def load_data(data_dir):
    """Load preprocessed training, validation, and test data."""
    print(f"\n{'='*80}")
    print(f"Loading Preprocessed Data")
    print(f"{'='*80}")
    
    data_dir = Path(data_dir)
    
    # Load datasets
    train_df = pd.read_parquet(data_dir / 'train_preprocessed.parquet')
    val_df = pd.read_parquet(data_dir / 'val_preprocessed.parquet')
    test_df = pd.read_parquet(data_dir / 'test_preprocessed.parquet')
    
    print(f"✅ Data loaded:")
    print(f"  Train: {len(train_df):,} samples")
    print(f"  Validation: {len(val_df):,} samples")
    print(f"  Test: {len(test_df):,} samples")
    
    return train_df, val_df, test_df


def prepare_features(train_df, val_df, test_df):
    """Extract features and labels."""
    # Feature columns (exclude metadata AND target leakage)
    # CRITICAL: Exclude any columns that directly reveal the target
    metadata_cols = [
        'machine_id', 'machine_type', 'timestamp',
        'failure_mode', 'failure_type', 'failure_label',
        'category', 'severity', 'is_failure',
        'class', 'class_binary', 'class_multiclass',
        'rul', 'rul_hours', 'maintenance_status',
        'load_condition', 'operating_hours'
    ]
    feature_cols = [col for col in train_df.columns if col not in metadata_cols]
    
    # Ensure only numeric features
    numeric_cols = train_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"\n📊 Feature extraction:")
    print(f"  Total columns: {len(train_df.columns)}")
    print(f"  Metadata columns: {len(metadata_cols)}")
    print(f"  Feature columns: {len(numeric_cols)}")
    
    # Extract features
    X_train = train_df[numeric_cols].values
    X_val = val_df[numeric_cols].values
    X_test = test_df[numeric_cols].values
    
    # Extract labels
    # Binary: 0=normal, 1=fault
    y_train_binary = (train_df['failure_mode'] != 'normal').astype(int).values
    y_val_binary = (val_df['failure_mode'] != 'normal').astype(int).values
    y_test_binary = (test_df['failure_mode'] != 'normal').astype(int).values
    
    # Multi-class: Convert failure_mode strings to numeric labels
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    y_train_multiclass = label_encoder.fit_transform(train_df['failure_mode'].values)
    y_val_multiclass = label_encoder.transform(val_df['failure_mode'].values)
    y_test_multiclass = label_encoder.transform(test_df['failure_mode'].values)
    
    # RUL: Use maintenance_hours as RUL target (hours until failure)
    y_train_rul = train_df['maintenance_hours'].values
    y_val_rul = val_df['maintenance_hours'].values
    y_test_rul = test_df['maintenance_hours'].values
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train_binary': y_train_binary,
        'y_val_binary': y_val_binary,
        'y_test_binary': y_test_binary,
        'y_train_multiclass': y_train_multiclass,
        'y_val_multiclass': y_val_multiclass,
        'y_test_multiclass': y_test_multiclass,
        'y_train_rul': y_train_rul,
        'y_val_rul': y_val_rul,
        'y_test_rul': y_test_rul,
        'feature_names': numeric_cols,
        'label_encoder': label_encoder
    }


def train_random_forest(data, save_dir, tune=False, cv=3):
    """Train Random Forest for binary failure detection (normal vs fault)."""
    print(f"\n{'='*80}")
    print(f"🚀 TRAINING RANDOM FOREST (Binary Classification)")
    print(f"{'='*80}")
    
    # Limit CPU usage to prevent overheating (use 4 cores max)
    model = RandomForestFailureDetector(
        n_estimators=200,
        max_depth=15,
        class_weight='balanced',
        n_jobs=4  # Limit to 4 cores to prevent CPU overheating
    )
    
    # Train
    model.fit(
        data['X_train'],
        data['y_train_binary'],
        feature_names=data['feature_names']
    )
    
    # Hyperparameter tuning
    if tune:
        print("\n🔧 Tuning hyperparameters...")
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 15, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        model.tune_hyperparameters(
            data['X_train'],
            data['y_train_binary'],
            param_grid=param_grid,
            cv=cv
        )
    
    # Cross-validation
    if cv > 1:
        model.cross_validate(data['X_train'], data['y_train_binary'], cv=cv)
    
    # Evaluate
    val_metrics = model.evaluate(data['X_val'], data['y_val_binary'], 'Validation')
    test_metrics = model.evaluate(data['X_test'], data['y_test_binary'], 'Test')
    
    # Save
    model_path = model.save(save_dir, 'random_forest_binary')
    
    # Save metrics
    metrics = {
        'validation': val_metrics,
        'test': test_metrics
    }
    
    metrics_path = Path(save_dir) / 'random_forest_binary_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ Random Forest training complete!")
    print(f"  Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    print(f"  Test F1 Score: {test_metrics['f1_score']*100:.2f}%")
    
    return model, metrics


def train_xgboost(data, save_dir, tune=False, cv=3):
    """Train XGBoost for multi-class failure type classification."""
    print(f"\n{'='*80}")
    print(f"🚀 TRAINING XGBOOST (Multi-Class Classification)")
    print(f"{'='*80}")
    
    # Train with GPU (RTX 4070 available)
    print("⚡ GPU Training enabled - using CUDA device")
    model = XGBoostFailureClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        use_gpu=True  # Enable GPU training
    )
    
    # Train with early stopping
    model.fit(
        data['X_train'],
        data['y_train_multiclass'],
        X_val=data['X_val'],
        y_val=data['y_val_multiclass'],
        feature_names=data['feature_names']
    )
    
    # Hyperparameter tuning
    if tune:
        print("\n🔧 Tuning hyperparameters...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1],
            'subsample': [0.8, 1.0]
        }
        model.tune_hyperparameters(
            data['X_train'],
            data['y_train_multiclass'],
            param_grid=param_grid,
            cv=cv
        )
    
    # Cross-validation
    if cv > 1:
        model.cross_validate(data['X_train'], data['y_train_multiclass'], cv=cv)
    
    # Evaluate
    val_metrics = model.evaluate(data['X_val'], data['y_val_multiclass'], 'Validation')
    test_metrics = model.evaluate(data['X_test'], data['y_test_multiclass'], 'Test')
    
    # Save
    model_path = model.save(save_dir, 'xgboost_multiclass')
    
    # Save metrics
    metrics = {
        'validation': val_metrics,
        'test': test_metrics
    }
    
    metrics_path = Path(save_dir) / 'xgboost_multiclass_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ XGBoost training complete!")
    print(f"  Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    print(f"  Test F1 (macro): {test_metrics['f1_macro']*100:.2f}%")
    
    return model, metrics


def train_lightgbm(data, save_dir, tune=False, cv=3):
    """Train LightGBM for RUL regression."""
    print(f"\n{'='*80}")
    print(f"⚡ TRAINING LIGHTGBM (RUL Regression)")
    print(f"{'='*80}")
    
    # Train with GPU (RTX 4070 available)
    print("⚡ GPU Training enabled - using CUDA device")
    model = LightGBMRULRegressor(
        n_estimators=200,
        max_depth=-1,
        learning_rate=0.05,
        num_leaves=31,
        use_gpu=True  # Enable GPU training
    )
    
    # Train with early stopping
    model.fit(
        data['X_train'],
        data['y_train_rul'],
        X_val=data['X_val'],
        y_val=data['y_val_rul'],
        feature_names=data['feature_names']
    )
    
    # Hyperparameter tuning
    if tune:
        print("\n🔧 Tuning hyperparameters...")
        param_grid = {
            'n_estimators': [100, 200],
            'num_leaves': [31, 50],
            'learning_rate': [0.05, 0.1],
            'max_depth': [-1, 20]
        }
        model.tune_hyperparameters(
            data['X_train'],
            data['y_train_rul'],
            param_grid=param_grid,
            cv=cv
        )
    
    # Cross-validation
    if cv > 1:
        model.cross_validate(data['X_train'], data['y_train_rul'], cv=cv)
    
    # Evaluate
    val_metrics = model.evaluate(data['X_val'], data['y_val_rul'], 'Validation')
    test_metrics = model.evaluate(data['X_test'], data['y_test_rul'], 'Test')
    
    # Save
    model_path = model.save(save_dir, 'lightgbm_rul')
    
    # Save metrics
    metrics = {
        'validation': val_metrics,
        'test': test_metrics
    }
    
    metrics_path = Path(save_dir) / 'lightgbm_rul_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ LightGBM training complete!")
    print(f"  Test MAE: {test_metrics['mae']:.2f} hours")
    print(f"  Test R² Score: {test_metrics['r2_score']:.4f}")
    
    return model, metrics


def train_svm_anomaly(data, save_dir, tune=False):
    """Train One-Class SVM for anomaly detection."""
    print(f"\n{'='*80}")
    print(f"🛡️ TRAINING ONE-CLASS SVM (Anomaly Detection)")
    print(f"{'='*80}")
    
    # Extract only NORMAL samples for training
    normal_mask = data['y_train_binary'] == 0
    X_train_normal = data['X_train'][normal_mask]
    
    print(f"Training on {len(X_train_normal):,} NORMAL samples only")
    
    model = OneClassSVMAnomalyDetector(
        kernel='rbf',
        nu=0.1,
        gamma='scale'
    )
    
    # Train
    model.fit(X_train_normal, feature_names=data['feature_names'])
    
    # Hyperparameter tuning
    if tune:
        print("\n🔧 Tuning hyperparameters...")
        param_grid = {
            'nu': [0.05, 0.1, 0.15],
            'gamma': ['scale', 'auto', 0.01, 0.1],
            'kernel': ['rbf']
        }
        model.tune_hyperparameters(X_train_normal, param_grid=param_grid)
    
    # Evaluate (binary labels: 0=normal, 1=anomaly)
    val_metrics = model.evaluate(data['X_val'], data['y_val_binary'], 'Validation')
    test_metrics = model.evaluate(data['X_test'], data['y_test_binary'], 'Test')
    
    # Save
    model_path = model.save(save_dir, 'svm_anomaly')
    
    # Save metrics (convert numpy types to Python types for JSON)
    def convert_to_python_types(obj):
        """Convert numpy types to Python types for JSON serialization."""
        import numpy as np
        if isinstance(obj, dict):
            return {k: convert_to_python_types(v) for k, v in obj.items()}
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    metrics = {
        'validation': convert_to_python_types(val_metrics),
        'test': convert_to_python_types(test_metrics)
    }
    
    metrics_path = Path(save_dir) / 'svm_anomaly_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ One-Class SVM training complete!")
    print(f"  Test F1 Score: {test_metrics['f1_score']*100:.2f}%")
    print(f"  Test FPR: {test_metrics['false_positive_rate']*100:.2f}%")
    
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description='Train Classical ML Models')
    parser.add_argument('--model', type=str, default='all',
                       choices=['all', 'random_forest', 'xgboost', 'lightgbm', 'svm'],
                       help='Which model to train')
    parser.add_argument('--data-dir', type=str, 
                        default='../data/processed/features',
                        help='Directory containing preprocessed data')
    parser.add_argument('--save-dir', type=str,
                       default='../models/classical',
                       help='Directory to save trained models')
    parser.add_argument('--tune', action='store_true',
                       help='Perform hyperparameter tuning')
    parser.add_argument('--cv', type=int, default=5,
                       help='Number of cross-validation folds')
    
    args = parser.parse_args()
    
    # Print configuration
    print(f"\n{'='*80}")
    print(f"CLASSICAL ML MODEL TRAINING")
    print(f"{'='*80}")
    print(f"Model(s): {args.model}")
    print(f"Data directory: {args.data_dir}")
    print(f"Save directory: {args.save_dir}")
    print(f"Hyperparameter tuning: {args.tune}")
    print(f"Cross-validation folds: {args.cv}")
    
    # Create save directory
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    
    # Load data
    train_df, val_df, test_df = load_data(args.data_dir)
    
    # Prepare features
    data = prepare_features(train_df, val_df, test_df)
    
    # Track training times
    start_time = time.time()
    results = {}
    
    # Train models
    if args.model == 'all' or args.model == 'random_forest':
        rf_model, rf_metrics = train_random_forest(data, args.save_dir, args.tune, args.cv)
        results['random_forest'] = rf_metrics
    
    if args.model == 'all' or args.model == 'xgboost':
        xgb_model, xgb_metrics = train_xgboost(data, args.save_dir, args.tune, args.cv)
        results['xgboost'] = xgb_metrics
    
    if args.model == 'all' or args.model == 'lightgbm':
        lgbm_model, lgbm_metrics = train_lightgbm(data, args.save_dir, args.tune, args.cv)
        results['lightgbm'] = lgbm_metrics
    
    if args.model == 'all' or args.model == 'svm':
        svm_model, svm_metrics = train_svm_anomaly(data, args.save_dir, args.tune)
        results['svm'] = svm_metrics
    
    total_time = time.time() - start_time
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"🎉 TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Total training time: {total_time/60:.2f} minutes")
    print(f"\n📊 Test Set Performance Summary:")
    
    if 'random_forest' in results:
        print(f"\n  Random Forest (Binary):")
        print(f"    Accuracy: {results['random_forest']['test']['accuracy']*100:.2f}%")
        print(f"    F1 Score: {results['random_forest']['test']['f1_score']*100:.2f}%")
        print(f"    Inference: {results['random_forest']['test']['inference_time_ms']:.2f} ms")
    
    if 'xgboost' in results:
        print(f"\n  XGBoost (Multi-Class):")
        print(f"    Accuracy: {results['xgboost']['test']['accuracy']*100:.2f}%")
        print(f"    F1 (macro): {results['xgboost']['test']['f1_macro']*100:.2f}%")
        print(f"    Inference: {results['xgboost']['test']['inference_time_ms']:.2f} ms")
    
    if 'lightgbm' in results:
        print(f"\n  LightGBM (RUL Regression):")
        print(f"    MAE: {results['lightgbm']['test']['mae']:.2f} hours")
        print(f"    R² Score: {results['lightgbm']['test']['r2_score']:.4f}")
        print(f"    Inference: {results['lightgbm']['test']['inference_time_ms']:.2f} ms")
    
    if 'svm' in results:
        print(f"\n  One-Class SVM (Anomaly):")
        print(f"    F1 Score: {results['svm']['test']['f1_score']*100:.2f}%")
        print(f"    FPR: {results['svm']['test']['false_positive_rate']*100:.2f}%")
        print(f"    Inference: {results['svm']['test']['inference_time_ms']:.2f} ms")
    
    print(f"\n✅ All models saved to: {args.save_dir}")


if __name__ == '__main__':
    main()
