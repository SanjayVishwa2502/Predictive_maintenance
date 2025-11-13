"""
One-Class SVM for Anomaly Detection

Task: Detect novel/unknown failure patterns not seen during training
Output: Binary (1=normal, -1=anomaly)
Training: Only on normal operation data
"""

import numpy as np
import pandas as pd
import pickle
import json
import time
from pathlib import Path
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


class OneClassSVMAnomalyDetector:
    """
    One-Class SVM for novelty/anomaly detection.
    
    Features:
    - Trained only on normal operation data
    - Detects deviations from normal behavior
    - RBF kernel for non-linear decision boundaries
    - Effective for high-dimensional data
    
    Note: One-Class SVM predicts +1 for inliers (normal) and -1 for outliers (anomaly)
    """
    
    def __init__(self, kernel='rbf', nu=0.1, gamma='scale', random_state=42):
        """
        Initialize One-Class SVM.
        
        Args:
            kernel (str): Kernel type ('rbf', 'linear', 'poly', 'sigmoid')
            nu (float): Upper bound on fraction of outliers (0.05-0.5)
            gamma (str/float): Kernel coefficient ('scale', 'auto', or float)
            random_state (int): Random seed
        """
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma
        self.random_state = random_state
        
        self.model = OneClassSVM(
            kernel=kernel,
            nu=nu,
            gamma=gamma,
            verbose=True
        )
        
        self.scaler = StandardScaler()  # SVM requires standardized features
        self.feature_names = None
        self.train_time_ = None
        self.best_params_ = None
        self.is_fitted_ = False
        
    def fit(self, X, feature_names=None):
        """
        Train One-Class SVM on NORMAL data only.
        
        Args:
            X (np.ndarray): Training features (ONLY normal operation samples)
            feature_names (list): Feature names
            
        Returns:
            self
        """
        print(f"\n{'='*80}")
        print(f"Training One-Class SVM Anomaly Detector")
        print(f"{'='*80}")
        print(f"Training samples (normal): {X.shape[0]:,}")
        print(f"Features: {X.shape[1]}")
        print(f"Kernel: {self.kernel}")
        print(f"Nu (outlier fraction): {self.nu}")
        
        self.feature_names = feature_names
        
        # Standardize features
        print("\n🔄 Standardizing features...")
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        start_time = time.time()
        self.model.fit(X_scaled)
        self.train_time_ = time.time() - start_time
        self.is_fitted_ = True
        
        # Check how many training samples are classified as outliers
        train_pred = self.model.predict(X_scaled)
        n_outliers_train = (train_pred == -1).sum()
        outlier_rate = n_outliers_train / len(X) * 100
        
        print(f"\n✅ Training complete in {self.train_time_:.2f} seconds")
        print(f"Training outliers detected: {n_outliers_train} ({outlier_rate:.2f}%)")
        print(f"  (Expected ~{self.nu*100:.1f}% based on nu parameter)")
        
        return self
    
    def predict(self, X):
        """
        Predict anomalies.
        
        Returns:
            np.ndarray: +1 for normal (inlier), -1 for anomaly (outlier)
        """
        if not self.is_fitted_:
            raise ValueError("Model must be trained first")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def decision_function(self, X):
        """
        Compute anomaly scores (signed distance to separating hyperplane).
        
        Returns:
            np.ndarray: Negative scores = anomalies, positive = normal
        """
        if not self.is_fitted_:
            raise ValueError("Model must be trained first")
        
        X_scaled = self.scaler.transform(X)
        return self.model.decision_function(X_scaled)
    
    def evaluate(self, X, y, dataset_name='Test'):
        """
        Evaluate anomaly detection performance.
        
        Args:
            X (np.ndarray): Test features
            y (np.ndarray): True labels (0=normal, 1=anomaly)
            dataset_name (str): Dataset name
            
        Returns:
            dict: Evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"Evaluating One-Class SVM on {dataset_name} Set")
        print(f"{'='*80}")
        
        # Predictions
        start_time = time.time()
        y_pred_svm = self.predict(X)  # +1 or -1
        inference_time = (time.time() - start_time) / len(X) * 1000  # ms
        
        # Convert SVM predictions to binary: +1 (normal) -> 0, -1 (anomaly) -> 1
        y_pred = np.where(y_pred_svm == 1, 0, 1)
        
        # Anomaly scores
        anomaly_scores = self.decision_function(X)
        
        # Metrics
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        
        # False Positive Rate (FPR)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # Classification report
        report = classification_report(y, y_pred, target_names=['Normal', 'Anomaly'], 
                                      output_dict=True, zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'false_positive_rate': fpr,
            'confusion_matrix': cm.tolist(),
            'inference_time_ms': inference_time,
            'classification_report': report,
            'n_samples': len(y),
            'n_anomalies_detected': (y_pred == 1).sum(),
            'n_anomalies_actual': (y == 1).sum(),
            'anomaly_score_range': [float(anomaly_scores.min()), float(anomaly_scores.max())],
            'dataset': dataset_name
        }
        
        # Print results
        print(f"\n📊 Performance Metrics:")
        print(f"  Accuracy:  {accuracy*100:.2f}%")
        print(f"  Precision: {precision*100:.2f}%")
        print(f"  Recall:    {recall*100:.2f}%")
        print(f"  F1 Score:  {f1*100:.2f}%")
        print(f"  False Positive Rate: {fpr*100:.2f}%")
        print(f"  Inference: {inference_time:.2f} ms/sample")
        
        print(f"\n📊 Confusion Matrix:")
        print(f"              Predicted")
        print(f"              Normal  Anomaly")
        print(f"  Actual Normal  {cm[0,0]:6}  {cm[0,1]:6}")
        print(f"         Anomaly {cm[1,0]:6}  {cm[1,1]:6}")
        
        print(f"\n📊 Detection Summary:")
        print(f"  Actual anomalies: {(y == 1).sum():,}")
        print(f"  Detected anomalies: {(y_pred == 1).sum():,}")
        print(f"  True Positives (correctly detected): {tp:,}")
        print(f"  False Positives (false alarms): {fp:,}")
        print(f"  False Negatives (missed anomalies): {fn:,}")
        
        return metrics
    
    def tune_hyperparameters(self, X, param_grid=None, contamination=0.1):
        """
        Tune hyperparameters using GridSearchCV.
        
        Note: For One-Class SVM, we use a pseudo-cross-validation approach
        by testing different nu values and evaluating on the training set itself.
        
        Args:
            X: Training features (normal data)
            param_grid (dict): Hyperparameter grid
            contamination (float): Expected proportion of outliers in training data
            
        Returns:
            dict: Best parameters
        """
        if param_grid is None:
            param_grid = {
                'nu': [0.05, 0.1, 0.15, 0.2],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
                'kernel': ['rbf']
            }
        
        print(f"\n{'='*80}")
        print(f"Hyperparameter Tuning")
        print(f"{'='*80}")
        print(f"Parameter grid: {param_grid}")
        
        X_scaled = self.scaler.fit_transform(X)
        
        best_score = -np.inf
        best_params = None
        best_model = None
        
        # Manual grid search (GridSearchCV doesn't work well with One-Class SVM)
        for nu in param_grid['nu']:
            for gamma in param_grid['gamma']:
                for kernel in param_grid['kernel']:
                    print(f"\nTrying: nu={nu}, gamma={gamma}, kernel={kernel}")
                    
                    model = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
                    model.fit(X_scaled)
                    
                    # Score based on decision function (higher is better for inliers)
                    scores = model.decision_function(X_scaled)
                    avg_score = scores.mean()
                    
                    print(f"  Average decision score: {avg_score:.4f}")
                    
                    if avg_score > best_score:
                        best_score = avg_score
                        best_params = {'nu': nu, 'gamma': gamma, 'kernel': kernel}
                        best_model = model
        
        self.best_params_ = best_params
        self.model = best_model
        
        print(f"\n✅ Best parameters found:")
        for param, value in self.best_params_.items():
            print(f"  {param}: {value}")
        print(f"  Best average score: {best_score:.4f}")
        
        return {
            'best_params': self.best_params_,
            'best_score': best_score
        }
    
    def plot_anomaly_scores(self, X, y, save_path=None):
        """
        Plot distribution of anomaly scores for normal vs anomaly samples.
        
        Args:
            X: Features
            y: True labels (0=normal, 1=anomaly)
            save_path: Path to save plot
        """
        anomaly_scores = self.decision_function(X)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(anomaly_scores[y == 0], bins=50, alpha=0.7, label='Normal', 
                    color='green', edgecolor='black')
        axes[0].hist(anomaly_scores[y == 1], bins=50, alpha=0.7, label='Anomaly', 
                    color='red', edgecolor='black')
        axes[0].axvline(0, color='black', linestyle='--', lw=2, label='Decision boundary')
        axes[0].set_xlabel('Anomaly Score', fontweight='bold')
        axes[0].set_ylabel('Frequency', fontweight='bold')
        axes[0].set_title('Anomaly Score Distribution', fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Box plot
        data_to_plot = [anomaly_scores[y == 0], anomaly_scores[y == 1]]
        axes[1].boxplot(data_to_plot, labels=['Normal', 'Anomaly'], 
                       patch_artist=True,
                       boxprops=dict(facecolor='lightblue', edgecolor='black'),
                       medianprops=dict(color='red', linewidth=2))
        axes[1].axhline(0, color='black', linestyle='--', lw=2, label='Decision boundary')
        axes[1].set_ylabel('Anomaly Score', fontweight='bold')
        axes[1].set_title('Anomaly Score by Class', fontweight='bold')
        axes[1].grid(alpha=0.3, axis='y')
        axes[1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Anomaly score plot saved to: {save_path}")
        
        plt.show()
    
    def save(self, save_dir, model_name='svm_anomaly'):
        """Save model and metadata."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = save_dir / f'{model_name}.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler}, f)
        
        # Save metadata
        metadata = {
            'model_type': 'One-Class SVM',
            'task': 'Anomaly Detection (Novelty Detection)',
            'kernel': self.kernel,
            'nu': self.nu,
            'gamma': str(self.gamma),
            'train_time_seconds': self.train_time_,
            'n_features': len(self.feature_names) if self.feature_names else None,
            'best_params': self.best_params_,
            'training_note': 'Trained only on normal operation data'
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
            saved_data = pickle.load(f)
        
        instance = cls()
        instance.model = saved_data['model']
        instance.scaler = saved_data['scaler']
        instance.is_fitted_ = True
        
        print(f"✅ Model loaded from: {model_path}")
        return instance


if __name__ == '__main__':
    print("One-Class SVM Anomaly Detector - Novelty Detection")
    print("Task: Detect unknown failure patterns not seen during training")
    print("Training: Only on normal operation data")
