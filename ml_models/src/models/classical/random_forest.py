"""
Random Forest Classifier for Binary Failure Detection

Task: Predict whether a machine will fail (fault) or not (normal)
Output: Binary classification (0=normal, 1=fault)
"""

import numpy as np
import pandas as pd
import pickle
import json
import time
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns


class RandomForestFailureDetector:
    """
    Random Forest for binary failure detection (normal vs fault).
    
    Features:
    - Handles class imbalance with class weights
    - Feature importance extraction
    - Hyperparameter tuning with GridSearchCV
    - Cross-validation
    - Model persistence
    """
    
    def __init__(self, n_estimators=100, max_depth=15, random_state=42, class_weight='balanced', n_jobs=-1):
        """
        Initialize Random Forest classifier.
        
        Args:
            n_estimators (int): Number of trees
            max_depth (int): Maximum tree depth
            random_state (int): Random seed for reproducibility
            class_weight (str/dict): Class weight strategy ('balanced' or dict)
            n_jobs (int): Number of CPU cores to use (-1 for all cores)
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=n_jobs,  # Use specified number of CPU cores
            verbose=1
        )
        
        self.feature_names = None
        self.feature_importances_ = None
        self.train_time_ = None
        self.best_params_ = None
        
    def fit(self, X, y, feature_names=None):
        """
        Train the Random Forest model.
        
        Args:
            X (np.ndarray): Training features (n_samples, n_features)
            y (np.ndarray): Training labels (n_samples,)
            feature_names (list): Feature names for importance tracking
            
        Returns:
            self
        """
        print(f"\n{'='*80}")
        print(f"Training Random Forest Classifier")
        print(f"{'='*80}")
        print(f"Training samples: {X.shape[0]:,}")
        print(f"Features: {X.shape[1]}")
        print(f"Classes: {len(np.unique(y))}")
        print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
        
        self.feature_names = feature_names
        
        # Train model
        start_time = time.time()
        self.model.fit(X, y)
        self.train_time_ = time.time() - start_time
        
        # Extract feature importances
        self.feature_importances_ = self.model.feature_importances_
        
        print(f"\n✅ Training complete in {self.train_time_:.2f} seconds")
        print(f"Number of trees: {self.n_estimators}")
        print(f"Max depth: {self.max_depth}")
        
        return self
    
    def predict(self, X):
        """Predict binary labels (0=normal, 1=fault)."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict class probabilities."""
        return self.model.predict_proba(X)
    
    def evaluate(self, X, y, dataset_name='Test'):
        """
        Evaluate model performance on test data.
        
        Args:
            X (np.ndarray): Test features
            y (np.ndarray): Test labels
            dataset_name (str): Name of dataset (e.g., 'Test', 'Validation')
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"Evaluating Random Forest on {dataset_name} Set")
        print(f"{'='*80}")
        
        # Predictions
        start_time = time.time()
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)[:, 1]  # Probability of fault
        inference_time = (time.time() - start_time) / len(X) * 1000  # ms per sample
        
        # Metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, average='binary')
        recall = recall_score(y, y_pred, average='binary')
        f1 = f1_score(y, y_pred, average='binary')
        
        # ROC-AUC
        try:
            roc_auc = roc_auc_score(y, y_pred_proba)
        except:
            roc_auc = None
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        
        # Classification report
        report = classification_report(y, y_pred, target_names=['Normal', 'Fault'], output_dict=True)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm.tolist(),
            'inference_time_ms': inference_time,
            'classification_report': report,
            'n_samples': len(y),
            'dataset': dataset_name
        }
        
        # Print results
        print(f"\n📊 Performance Metrics:")
        print(f"  Accuracy:  {accuracy*100:.2f}%")
        print(f"  Precision: {precision*100:.2f}%")
        print(f"  Recall:    {recall*100:.2f}%")
        print(f"  F1 Score:  {f1*100:.2f}%")
        if roc_auc:
            print(f"  ROC-AUC:   {roc_auc:.4f}")
        print(f"  Inference: {inference_time:.2f} ms/sample")
        
        print(f"\n📊 Confusion Matrix:")
        print(f"              Predicted")
        print(f"              Normal  Fault")
        print(f"  Actual Normal  {cm[0,0]:6}  {cm[0,1]:6}")
        print(f"         Fault   {cm[1,0]:6}  {cm[1,1]:6}")
        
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
        
        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy', n_jobs=-1, verbose=1)
        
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
    
    def tune_hyperparameters(self, X, y, param_grid=None, cv=5):
        """
        Tune hyperparameters using GridSearchCV.
        
        Args:
            X: Training features
            y: Training labels
            param_grid (dict): Hyperparameter grid
            cv (int): Number of CV folds
            
        Returns:
            dict: Best parameters and scores
        """
        if param_grid is None:
            param_grid = {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 15, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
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
    
    def get_feature_importance(self, top_n=20):
        """
        Get feature importance rankings.
        
        Args:
            top_n (int): Number of top features to return
            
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
    
    def plot_feature_importance(self, top_n=20, save_path=None):
        """Plot feature importance."""
        importance_df = self.get_feature_importance(top_n)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(importance_df)), importance_df['importance'], color='forestgreen', edgecolor='black')
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Importance', fontweight='bold', fontsize=12)
        plt.title(f'Random Forest Feature Importance (Top {top_n})', fontweight='bold', fontsize=14)
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Feature importance plot saved to: {save_path}")
        
        plt.show()
    
    def save(self, save_dir, model_name='random_forest_binary'):
        """
        Save model and metadata.
        
        Args:
            save_dir (str/Path): Directory to save model
            model_name (str): Model filename prefix
        """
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
            'model_type': 'RandomForest',
            'task': 'Binary Classification (Failure Detection)',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'class_weight': str(self.class_weight),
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
    # Example usage
    print("Random Forest Failure Detector - Binary Classification")
    print("Task: Predict normal vs fault")
