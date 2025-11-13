"""
LightGBM Regressor for Remaining Useful Life (RUL) Prediction

Task: Predict hours until machine failure (continuous value)
Output: RUL in hours (regression, 0-500 hours typical range)
"""

import numpy as np
import pandas as pd
import pickle
import json
import time
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, 
    mean_absolute_percentage_error
)
import matplotlib.pyplot as plt
import seaborn as sns


class LightGBMRULRegressor:
    """
    LightGBM for Remaining Useful Life (RUL) regression.
    
    Features:
    - Fast histogram-based gradient boosting
    - Handles large datasets efficiently
    - Leaf-wise tree growth (deeper trees)
    - GPU acceleration support
    """
    
    def __init__(self, n_estimators=200, max_depth=-1, learning_rate=0.05,
                 num_leaves=31, random_state=42, use_gpu=False):
        """
        Initialize LightGBM regressor.
        
        Args:
            n_estimators (int): Number of boosting rounds
            max_depth (int): Maximum tree depth (-1 = no limit)
            learning_rate (float): Boosting learning rate
            num_leaves (int): Maximum leaves per tree
            random_state (int): Random seed
            use_gpu (bool): Use GPU acceleration
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.random_state = random_state
        self.use_gpu = use_gpu
        
        # LightGBM parameters
        params = {
            'objective': 'regression',
            'metric': 'mae',  # Mean Absolute Error
            'boosting_type': 'gbdt',
            'num_leaves': num_leaves,
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'n_estimators': n_estimators,
            'random_state': random_state,
            'n_jobs': -1,
            'verbose': 1
        }
        
        if use_gpu:
            params['device'] = 'gpu'
            params['gpu_platform_id'] = 0
            params['gpu_device_id'] = 0
        
        self.model = lgb.LGBMRegressor(**params)
        
        self.feature_names = None
        self.feature_importances_ = None
        self.train_time_ = None
        self.best_params_ = None
        
    def fit(self, X, y, X_val=None, y_val=None, feature_names=None):
        """
        Train the LightGBM regressor.
        
        Args:
            X (np.ndarray): Training features
            y (np.ndarray): Training RUL targets (hours)
            X_val (np.ndarray): Validation features (for early stopping)
            y_val (np.ndarray): Validation targets
            feature_names (list): Feature names
            
        Returns:
            self
        """
        print(f"\n{'='*80}")
        print(f"Training LightGBM RUL Regressor")
        print(f"{'='*80}")
        print(f"Training samples: {X.shape[0]:,}")
        print(f"Features: {X.shape[1]}")
        print(f"RUL range: [{y.min():.2f}, {y.max():.2f}] hours")
        print(f"RUL mean: {y.mean():.2f} hours")
        print(f"RUL std: {y.std():.2f} hours")
        
        self.feature_names = feature_names
        
        # Prepare evaluation set
        eval_set = []
        callbacks = []
        if X_val is not None and y_val is not None:
            eval_set = [(X, y), (X_val, y_val)]
            callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=True)]
            print(f"Validation samples: {X_val.shape[0]:,}")
            print(f"Early stopping: 20 rounds")
        
        # Train model
        start_time = time.time()
        self.model.fit(
            X, y,
            eval_set=eval_set if eval_set else None,
            callbacks=callbacks if callbacks else None
        )
        self.train_time_ = time.time() - start_time
        
        # Extract feature importances
        self.feature_importances_ = self.model.feature_importances_
        
        print(f"\n✅ Training complete in {self.train_time_:.2f} seconds")
        print(f"Boosting rounds: {self.model.n_estimators}")
        print(f"Num leaves: {self.num_leaves}")
        print(f"Learning rate: {self.learning_rate}")
        
        return self
    
    def predict(self, X):
        """Predict RUL in hours."""
        predictions = self.model.predict(X)
        # Clip negative predictions to 0 (can't have negative RUL)
        return np.maximum(predictions, 0)
    
    def evaluate(self, X, y, dataset_name='Test'):
        """
        Evaluate regression performance.
        
        Args:
            X (np.ndarray): Test features
            y (np.ndarray): True RUL values
            dataset_name (str): Dataset name
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"Evaluating LightGBM RUL Regressor on {dataset_name} Set")
        print(f"{'='*80}")
        
        # Predictions
        start_time = time.time()
        y_pred = self.predict(X)
        inference_time = (time.time() - start_time) / len(X) * 1000  # ms per sample
        
        # Regression metrics
        mae = mean_absolute_error(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        # Avoid division by zero
        mask = y != 0
        if mask.sum() > 0:
            mape = mean_absolute_percentage_error(y[mask], y_pred[mask]) * 100
        else:
            mape = None
        
        # Residual analysis
        residuals = y - y_pred
        residual_mean = residuals.mean()
        residual_std = residuals.std()
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2_score': r2,
            'mape': mape,
            'residual_mean': residual_mean,
            'residual_std': residual_std,
            'inference_time_ms': inference_time,
            'n_samples': len(y),
            'dataset': dataset_name,
            'rul_range_actual': [float(y.min()), float(y.max())],
            'rul_range_predicted': [float(y_pred.min()), float(y_pred.max())]
        }
        
        # Print results
        print(f"\n📊 Performance Metrics:")
        print(f"  MAE (Mean Absolute Error): {mae:.2f} hours")
        print(f"  RMSE (Root Mean Squared Error): {rmse:.2f} hours")
        print(f"  R² Score: {r2:.4f}")
        if mape is not None:
            print(f"  MAPE (Mean Absolute % Error): {mape:.2f}%")
        print(f"  Inference: {inference_time:.2f} ms/sample")
        
        print(f"\n📊 Residual Analysis:")
        print(f"  Mean residual: {residual_mean:.2f} hours")
        print(f"  Std residual: {residual_std:.2f} hours")
        
        print(f"\n📊 RUL Range:")
        print(f"  Actual: [{y.min():.2f}, {y.max():.2f}] hours")
        print(f"  Predicted: [{y_pred.min():.2f}, {y_pred.max():.2f}] hours")
        
        return metrics
    
    def cross_validate(self, X, y, cv=5, scoring='neg_mean_absolute_error'):
        """
        Perform cross-validation.
        
        Args:
            X: Training features
            y: Training RUL targets
            cv (int): Number of folds
            scoring (str): Scoring metric
            
        Returns:
            dict: Cross-validation scores
        """
        print(f"\n{'='*80}")
        print(f"Cross-Validation ({cv}-fold)")
        print(f"{'='*80}")
        
        scores = cross_val_score(self.model, X, y, cv=cv, scoring=scoring, 
                                n_jobs=-1, verbose=1)
        
        # Convert negative MAE to positive
        if scoring == 'neg_mean_absolute_error':
            scores = -scores
            metric_name = 'MAE'
        elif scoring == 'r2':
            metric_name = 'R²'
        else:
            metric_name = scoring
        
        cv_results = {
            'scores': scores.tolist(),
            'mean': scores.mean(),
            'std': scores.std(),
            'cv_folds': cv,
            'scoring': scoring
        }
        
        print(f"\n📊 Cross-Validation Results:")
        print(f"  Mean {metric_name}: {scores.mean():.2f} (+/- {scores.std():.2f})")
        print(f"  Fold scores: {[f'{s:.2f}' for s in scores]}")
        
        return cv_results
    
    def tune_hyperparameters(self, X, y, param_grid=None, cv=3):
        """
        Tune hyperparameters using GridSearchCV.
        
        Args:
            X: Training features
            y: Training targets
            param_grid (dict): Hyperparameter grid
            cv (int): Number of CV folds
            
        Returns:
            dict: Best parameters and scores
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [100, 200, 300],
                'num_leaves': [31, 50, 70],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [-1, 10, 20],
                'min_child_samples': [20, 50, 100]
            }
        
        print(f"\n{'='*80}")
        print(f"Hyperparameter Tuning (GridSearchCV)")
        print(f"{'='*80}")
        print(f"Parameter grid: {param_grid}")
        print(f"CV folds: {cv}")
        
        grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=param_grid,
            cv=cv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            verbose=2
        )
        
        grid_search.fit(X, y)
        
        self.best_params_ = grid_search.best_params_
        self.model = grid_search.best_estimator_
        
        print(f"\n✅ Best parameters found:")
        for param, value in self.best_params_.items():
            print(f"  {param}: {value}")
        print(f"  Best CV MAE: {-grid_search.best_score_:.2f} hours")
        
        return {
            'best_params': self.best_params_,
            'best_score': -grid_search.best_score_,  # Convert back to positive MAE
            'cv_results': grid_search.cv_results_
        }
    
    def get_feature_importance(self, importance_type='gain', top_n=20):
        """
        Get feature importance rankings.
        
        Args:
            importance_type (str): 'gain' or 'split'
            top_n (int): Number of top features
            
        Returns:
            pd.DataFrame: Feature importance rankings
        """
        if self.feature_importances_ is None:
            raise ValueError("Model must be trained first")
        
        if self.feature_names is None:
            feature_names = [f'feature_{i}' for i in range(len(self.feature_importances_))]
        else:
            feature_names = self.feature_names
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def plot_feature_importance(self, importance_type='gain', top_n=20, save_path=None):
        """Plot feature importance."""
        importance_df = self.get_feature_importance(importance_type, top_n)
        
        plt.figure(figsize=(12, 8))
        colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(importance_df)))
        plt.barh(range(len(importance_df)), importance_df['importance'], 
                color=colors, edgecolor='black')
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel(f'Importance ({importance_type})', fontweight='bold', fontsize=12)
        plt.title(f'LightGBM Feature Importance for RUL (Top {top_n})', 
                 fontweight='bold', fontsize=14)
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Feature importance plot saved to: {save_path}")
        
        plt.show()
    
    def plot_predictions(self, y_true, y_pred, save_path=None):
        """Plot predicted vs actual RUL."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot: Predicted vs Actual
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20, edgecolors='k', linewidths=0.5)
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 
                    'r--', lw=2, label='Perfect prediction')
        axes[0].set_xlabel('Actual RUL (hours)', fontweight='bold')
        axes[0].set_ylabel('Predicted RUL (hours)', fontweight='bold')
        axes[0].set_title('Predicted vs Actual RUL', fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Residual plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5, s=20, edgecolors='k', linewidths=0.5)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted RUL (hours)', fontweight='bold')
        axes[1].set_ylabel('Residuals (hours)', fontweight='bold')
        axes[1].set_title('Residual Plot', fontweight='bold')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Prediction plot saved to: {save_path}")
        
        plt.show()
    
    def save(self, save_dir, model_name='lightgbm_rul'):
        """Save model and metadata."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = save_dir / f'{model_name}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Save feature importance
        if self.feature_importances_ is not None:
            importance_df = self.get_feature_importance(top_n=len(self.feature_importances_))
            importance_path = save_dir / f'{model_name}_feature_importance.csv'
            importance_df.to_csv(importance_path, index=False)
        
        # Save metadata
        metadata = {
            'model_type': 'LightGBM',
            'task': 'RUL Regression (Remaining Useful Life)',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'num_leaves': self.num_leaves,
            'learning_rate': self.learning_rate,
            'use_gpu': self.use_gpu,
            'train_time_seconds': self.train_time_,
            'n_features': len(self.feature_importances_) if self.feature_importances_ is not None else None,
            'best_params': self.best_params_
        }
        
        metadata_path = save_dir / f'{model_name}_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✅ Model saved:")
        print(f"  Model: {model_path}")
        print(f"  Feature importance: {importance_path if self.feature_importances_ is not None else 'N/A'}")
        print(f"  Metadata: {metadata_path}")
        
        return str(model_path)
    
    @classmethod
    def load(cls, model_path):
        """Load saved model."""
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        instance = cls()
        instance.model = model
        instance.feature_importances_ = model.feature_importances_
        
        print(f"✅ Model loaded from: {model_path}")
        return instance


if __name__ == '__main__':
    print("LightGBM RUL Regressor - Remaining Useful Life Prediction")
    print("Task: Predict hours until machine failure (regression)")
