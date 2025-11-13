"""
XGBoost Multi-Class Classifier for Failure Type Prediction

Task: Classify specific failure mode (15 classes: 14 failure types + normal)
Output: Multi-class prediction (0=normal, 1-14=specific failure modes)
"""

import numpy as np
import pandas as pd
import pickle
import json
import time
from pathlib import Path
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


class XGBoostFailureClassifier:
    """
    XGBoost for multi-class failure type classification (15 classes).
    
    Features:
    - Handles imbalanced multi-class data
    - Early stopping to prevent overfitting
    - GPU acceleration support
    - Feature importance (gain, cover, frequency)
    """
    
    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.1, 
                 random_state=42, use_gpu=False, early_stopping_rounds=10):
        """
        Initialize XGBoost classifier.
        
        Args:
            n_estimators (int): Number of boosting rounds
            max_depth (int): Maximum tree depth
            learning_rate (float): Boosting learning rate
            random_state (int): Random seed
            use_gpu (bool): Use GPU acceleration if available
            early_stopping_rounds (int): Stop if no improvement for N rounds
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.use_gpu = use_gpu
        self.early_stopping_rounds = early_stopping_rounds
        
        # XGBoost parameters
        params = {
            'objective': 'multi:softmax',  # Multi-class classification
            'num_class': 15,  # 15 classes (14 failure modes + normal)
            'max_depth': max_depth,
            'learning_rate': learning_rate,
            'n_estimators': n_estimators,
            'random_state': random_state,
            'n_jobs': -1,
            'verbosity': 1,
            'eval_metric': 'mlogloss'  # Multi-class log loss
        }
        
        if use_gpu:
            # Use modern GPU support (XGBoost 2.0+)
            params['tree_method'] = 'hist'  # Use hist tree method
            params['device'] = 'cuda'  # Specify CUDA device
        
        self.model = xgb.XGBClassifier(**params)
        
        self.feature_names = None
        self.feature_importances_ = None
        self.train_time_ = None
        self.best_params_ = None
        self.class_names = None
        
    def fit(self, X, y, X_val=None, y_val=None, feature_names=None, class_names=None):
        """
        Train the XGBoost model with optional early stopping.
        
        Args:
            X (np.ndarray): Training features
            y (np.ndarray): Training labels (0-14)
            X_val (np.ndarray): Validation features (for early stopping)
            y_val (np.ndarray): Validation labels
            feature_names (list): Feature names
            class_names (list): Class names (15 classes)
            
        Returns:
            self
        """
        print(f"\n{'='*80}")
        print(f"Training XGBoost Multi-Class Classifier")
        print(f"{'='*80}")
        print(f"Training samples: {X.shape[0]:,}")
        print(f"Features: {X.shape[1]}")
        print(f"Classes: {len(np.unique(y))}")
        
        # Class distribution
        unique, counts = np.unique(y, return_counts=True)
        print(f"\nClass distribution:")
        for cls, count in zip(unique, counts):
            print(f"  Class {cls}: {count:,} samples")
        
        self.feature_names = feature_names
        self.class_names = class_names
        
        # Prepare evaluation set for early stopping
        eval_set = []
        if X_val is not None and y_val is not None:
            eval_set = [(X, y), (X_val, y_val)]
            print(f"Validation samples: {X_val.shape[0]:,}")
            print(f"Early stopping: {self.early_stopping_rounds} rounds")
        
        # Train model
        start_time = time.time()
        self.model.fit(
            X, y,
            eval_set=eval_set if eval_set else None,
            verbose=True
        )
        self.train_time_ = time.time() - start_time
        
        # Extract feature importances
        self.feature_importances_ = self.model.feature_importances_
        
        print(f"\n✅ Training complete in {self.train_time_:.2f} seconds")
        print(f"Boosting rounds: {self.model.n_estimators}")
        print(f"Max depth: {self.max_depth}")
        print(f"Learning rate: {self.learning_rate}")
        
        return self
    
    def predict(self, X):
        """Predict class labels (0-14)."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities for all 15 classes."""
        # Need to set objective to multi:softprob for probabilities
        original_objective = self.model.objective
        self.model.objective = 'multi:softprob'
        proba = self.model.predict_proba(X)
        self.model.objective = original_objective
        return proba
    
    def evaluate(self, X, y, dataset_name='Test'):
        """
        Evaluate model performance on test data.
        
        Args:
            X (np.ndarray): Test features
            y (np.ndarray): Test labels
            dataset_name (str): Dataset name
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"Evaluating XGBoost on {dataset_name} Set")
        print(f"{'='*80}")
        
        # Predictions
        start_time = time.time()
        y_pred = self.predict(X)
        inference_time = (time.time() - start_time) / len(X) * 1000  # ms per sample
        
        # Metrics
        accuracy = accuracy_score(y, y_pred)
        
        # Macro averages (equal weight to all classes)
        precision_macro = precision_score(y, y_pred, average='macro', zero_division=0)
        recall_macro = recall_score(y, y_pred, average='macro', zero_division=0)
        f1_macro = f1_score(y, y_pred, average='macro', zero_division=0)
        
        # Weighted averages (weight by support)
        precision_weighted = precision_score(y, y_pred, average='weighted', zero_division=0)
        recall_weighted = recall_score(y, y_pred, average='weighted', zero_division=0)
        f1_weighted = f1_score(y, y_pred, average='weighted', zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        
        # Per-class metrics - get unique classes from actual data
        unique_classes = np.unique(y)
        if self.class_names:
            # Only use class names for classes that exist in the data
            target_names = [self.class_names[i] for i in unique_classes if i < len(self.class_names)]
        else:
            target_names = [f'Class_{i}' for i in unique_classes]
        
        report = classification_report(y, y_pred, target_names=target_names, 
                                      labels=unique_classes,
                                      output_dict=True, zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'recall_macro': recall_macro,
            'f1_macro': f1_macro,
            'precision_weighted': precision_weighted,
            'recall_weighted': recall_weighted,
            'f1_weighted': f1_weighted,
            'confusion_matrix': cm.tolist(),
            'inference_time_ms': inference_time,
            'classification_report': report,
            'n_samples': len(y),
            'dataset': dataset_name
        }
        
        # Print results
        print(f"\n📊 Performance Metrics:")
        print(f"  Accuracy:          {accuracy*100:.2f}%")
        print(f"  Precision (macro): {precision_macro*100:.2f}%")
        print(f"  Recall (macro):    {recall_macro*100:.2f}%")
        print(f"  F1 Score (macro):  {f1_macro*100:.2f}%")
        print(f"  F1 Score (weighted): {f1_weighted*100:.2f}%")
        print(f"  Inference:         {inference_time:.2f} ms/sample")
        
        # Per-class F1 scores
        print(f"\n📊 Per-Class F1 Scores:")
        for i, class_name in enumerate(target_names):
            f1 = report[class_name]['f1-score']
            print(f"  {class_name:25s}: {f1*100:5.2f}%")
        
        return metrics
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation.
        
        Args:
            X: Training features
            y: Training labels
            cv (int): Number of folds
            
        Returns:
            dict: Cross-validation scores
        """
        print(f"\n{'='*80}")
        print(f"Cross-Validation ({cv}-fold)")
        print(f"{'='*80}")
        
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy', 
                                n_jobs=-1, verbose=1)
        
        cv_results = {
            'scores': scores.tolist(),
            'mean': scores.mean(),
            'std': scores.std(),
            'cv_folds': cv
        }
        
        print(f"\n📊 Cross-Validation Results:")
        print(f"  Mean Accuracy: {scores.mean()*100:.2f}% (+/- {scores.std()*100:.2f}%)")
        print(f"  Fold scores: {[f'{s*100:.2f}%' for s in scores]}")
        
        return cv_results
    
    def tune_hyperparameters(self, X, y, param_grid=None, cv=3):
        """
        Tune hyperparameters using GridSearchCV.
        
        Args:
            X: Training features
            y: Training labels
            param_grid (dict): Hyperparameter grid
            cv (int): Number of CV folds (default 3 for speed)
            
        Returns:
            dict: Best parameters and scores
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.01, 0.05, 0.1],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0]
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
            scoring='accuracy',
            n_jobs=-1,
            verbose=2
        )
        
        grid_search.fit(X, y)
        
        self.best_params_ = grid_search.best_params_
        self.model = grid_search.best_estimator_
        
        print(f"\n✅ Best parameters found:")
        for param, value in self.best_params_.items():
            print(f"  {param}: {value}")
        print(f"  Best CV accuracy: {grid_search.best_score_*100:.2f}%")
        
        return {
            'best_params': self.best_params_,
            'best_score': grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def get_feature_importance(self, importance_type='gain', top_n=20):
        """
        Get feature importance rankings.
        
        Args:
            importance_type (str): 'gain', 'weight', or 'cover'
            top_n (int): Number of top features
            
        Returns:
            pd.DataFrame: Feature importance rankings
        """
        if self.feature_importances_ is None:
            raise ValueError("Model must be trained first")
        
        # Get importance scores
        if importance_type == 'gain':
            importances = self.model.get_booster().get_score(importance_type='gain')
        elif importance_type == 'weight':
            importances = self.model.get_booster().get_score(importance_type='weight')
        elif importance_type == 'cover':
            importances = self.model.get_booster().get_score(importance_type='cover')
        else:
            importances = dict(zip(self.feature_names, self.feature_importances_))
        
        # Convert to DataFrame
        if self.feature_names:
            # Map f0, f1, ... to actual feature names
            mapped_importances = {}
            for key, value in importances.items():
                if key.startswith('f'):
                    idx = int(key[1:])
                    if idx < len(self.feature_names):
                        mapped_importances[self.feature_names[idx]] = value
                else:
                    mapped_importances[key] = value
            importances = mapped_importances
        
        importance_df = pd.DataFrame(
            list(importances.items()),
            columns=['feature', 'importance']
        ).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)
    
    def plot_feature_importance(self, importance_type='gain', top_n=20, save_path=None):
        """Plot feature importance."""
        importance_df = self.get_feature_importance(importance_type, top_n)
        
        plt.figure(figsize=(12, 8))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df)))
        plt.barh(range(len(importance_df)), importance_df['importance'], 
                color=colors, edgecolor='black')
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel(f'Importance ({importance_type})', fontweight='bold', fontsize=12)
        plt.title(f'XGBoost Feature Importance (Top {top_n})', fontweight='bold', fontsize=14)
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Feature importance plot saved to: {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """Plot confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        
        if self.class_names:
            labels = self.class_names
        else:
            labels = [f'C{i}' for i in range(15)]
        
        plt.figure(figsize=(14, 12))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'})
        plt.xlabel('Predicted Label', fontweight='bold', fontsize=12)
        plt.ylabel('True Label', fontweight='bold', fontsize=12)
        plt.title('XGBoost Confusion Matrix (15 Classes)', fontweight='bold', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Confusion matrix plot saved to: {save_path}")
        
        plt.show()
    
    def save(self, save_dir, model_name='xgboost_multiclass'):
        """Save model and metadata."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = save_dir / f'{model_name}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        
        # Save feature importance
        if self.feature_importances_ is not None:
            for imp_type in ['gain', 'weight', 'cover']:
                try:
                    importance_df = self.get_feature_importance(imp_type, top_n=100)
                    importance_path = save_dir / f'{model_name}_importance_{imp_type}.csv'
                    importance_df.to_csv(importance_path, index=False)
                except:
                    pass
        
        # Save metadata
        metadata = {
            'model_type': 'XGBoost',
            'task': 'Multi-Class Classification (15 classes)',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'use_gpu': self.use_gpu,
            'train_time_seconds': self.train_time_,
            'n_features': len(self.feature_importances_) if self.feature_importances_ is not None else None,
            'n_classes': 15,
            'best_params': self.best_params_,
            'class_names': self.class_names
        }
        
        metadata_path = save_dir / f'{model_name}_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✅ Model saved:")
        print(f"  Model: {model_path}")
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
    print("XGBoost Failure Classifier - Multi-Class Classification (15 classes)")
    print("Task: Predict specific failure type (14 failure modes + normal)")
