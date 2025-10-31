"""
Downstream Validation for HC-GAN
Phase 3.6 - Validation & Testing

Validates synthetic data through downstream ML tasks:
- Train classifier on synthetic data, test on real data
- Measure accuracy drop (synthetic→real vs real→real)
- Confusion matrix analysis
- Feature importance consistency
- Cross-domain generalization
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns


class DownstreamValidator:
    """
    Validates synthetic data quality through downstream ML tasks.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.validation_results = {}
    
    def train_test_classifier(
        self,
        synthetic_train_X: np.ndarray,
        synthetic_train_y: np.ndarray,
        real_test_X: np.ndarray,
        real_test_y: np.ndarray,
        classifier_type: str = 'random_forest'
    ) -> Dict:
        """
        Train classifier on synthetic, test on real data.
        
        Args:
            synthetic_train_X: Synthetic training features
            synthetic_train_y: Synthetic training labels
            real_test_X: Real test features
            real_test_y: Real test labels
            classifier_type: Type of classifier ('random_forest', 'gradient_boosting', 'logistic')
            
        Returns:
            Performance metrics dictionary
        """
        # Create classifier
        if classifier_type == 'random_forest':
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1
            )
        elif classifier_type == 'gradient_boosting':
            clf = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=self.random_state
            )
        elif classifier_type == 'logistic':
            clf = LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")
        
        # Train on synthetic
        clf.fit(synthetic_train_X, synthetic_train_y)
        
        # Test on real
        real_pred = clf.predict(real_test_X)
        
        # Compute metrics
        accuracy = accuracy_score(real_test_y, real_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            real_test_y, real_pred, average='weighted', zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(real_test_y, real_pred)
        
        results = {
            'classifier_type': classifier_type,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'n_train_samples': len(synthetic_train_X),
            'n_test_samples': len(real_test_X),
            'n_classes': len(np.unique(real_test_y))
        }
        
        return results
    
    def compute_baseline_performance(
        self,
        real_train_X: np.ndarray,
        real_train_y: np.ndarray,
        real_test_X: np.ndarray,
        real_test_y: np.ndarray,
        classifier_type: str = 'random_forest'
    ) -> Dict:
        """
        Train and test on real data (baseline).
        
        Args:
            real_train_X: Real training features
            real_train_y: Real training labels
            real_test_X: Real test features
            real_test_y: Real test labels
            classifier_type: Type of classifier
            
        Returns:
            Baseline performance metrics
        """
        # Create classifier
        if classifier_type == 'random_forest':
            clf = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1
            )
        elif classifier_type == 'gradient_boosting':
            clf = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                random_state=self.random_state
            )
        elif classifier_type == 'logistic':
            clf = LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")
        
        # Train on real
        clf.fit(real_train_X, real_train_y)
        
        # Test on real
        real_pred = clf.predict(real_test_X)
        
        # Compute metrics
        accuracy = accuracy_score(real_test_y, real_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            real_test_y, real_pred, average='weighted', zero_division=0
        )
        
        results = {
            'classifier_type': classifier_type,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'n_train_samples': len(real_train_X),
            'n_test_samples': len(real_test_X)
        }
        
        return results
    
    def compare_synthetic_vs_baseline(
        self,
        synthetic_train_X: np.ndarray,
        synthetic_train_y: np.ndarray,
        real_train_X: np.ndarray,
        real_train_y: np.ndarray,
        real_test_X: np.ndarray,
        real_test_y: np.ndarray,
        classifier_types: List[str] = ['random_forest', 'gradient_boosting', 'logistic']
    ) -> Dict:
        """
        Compare performance: synthetic→real vs real→real.
        
        Args:
            synthetic_train_X: Synthetic training features
            synthetic_train_y: Synthetic training labels
            real_train_X: Real training features
            real_train_y: Real training labels
            real_test_X: Real test features
            real_test_y: Real test labels
            classifier_types: List of classifier types to test
            
        Returns:
            Comparison results
        """
        results = {
            'classifier_comparisons': [],
            'mean_accuracy_drop': 0,
            'mean_f1_drop': 0
        }
        
        accuracy_drops = []
        f1_drops = []
        
        for clf_type in classifier_types:
            # Synthetic→Real
            synthetic_results = self.train_test_classifier(
                synthetic_train_X, synthetic_train_y,
                real_test_X, real_test_y,
                classifier_type=clf_type
            )
            
            # Real→Real (baseline)
            baseline_results = self.compute_baseline_performance(
                real_train_X, real_train_y,
                real_test_X, real_test_y,
                classifier_type=clf_type
            )
            
            # Compute drops
            accuracy_drop = baseline_results['accuracy'] - synthetic_results['accuracy']
            f1_drop = baseline_results['f1_score'] - synthetic_results['f1_score']
            
            accuracy_drops.append(accuracy_drop)
            f1_drops.append(f1_drop)
            
            comparison = {
                'classifier_type': clf_type,
                'synthetic_accuracy': synthetic_results['accuracy'],
                'baseline_accuracy': baseline_results['accuracy'],
                'accuracy_drop': accuracy_drop,
                'synthetic_f1': synthetic_results['f1_score'],
                'baseline_f1': baseline_results['f1_score'],
                'f1_drop': f1_drop,
                'confusion_matrix': synthetic_results['confusion_matrix'],
                'acceptable': accuracy_drop < 0.10  # <10% accuracy drop
            }
            
            results['classifier_comparisons'].append(comparison)
        
        results['mean_accuracy_drop'] = np.mean(accuracy_drops)
        results['mean_f1_drop'] = np.mean(f1_drops)
        results['meets_threshold'] = results['mean_accuracy_drop'] < 0.10  # 10% threshold
        
        self.validation_results['synthetic_vs_baseline'] = results
        
        return results
    
    def validate_class_balance(
        self,
        synthetic_train_X: np.ndarray,
        synthetic_train_y: np.ndarray,
        real_test_X: np.ndarray,
        real_test_y: np.ndarray
    ) -> Dict:
        """
        Validate per-class performance.
        
        Args:
            synthetic_train_X: Synthetic training features
            synthetic_train_y: Synthetic training labels
            real_test_X: Real test features
            real_test_y: Real test labels
            
        Returns:
            Per-class validation results
        """
        clf = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        clf.fit(synthetic_train_X, synthetic_train_y)
        real_pred = clf.predict(real_test_X)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            real_test_y, real_pred, average=None, zero_division=0
        )
        
        classes = np.unique(real_test_y)
        
        results = {
            'per_class_performance': [],
            'worst_class': None,
            'worst_f1': 1.0
        }
        
        for i, cls in enumerate(classes):
            class_result = {
                'class': int(cls),
                'precision': precision[i],
                'recall': recall[i],
                'f1_score': f1[i],
                'support': int(support[i])
            }
            
            results['per_class_performance'].append(class_result)
            
            if f1[i] < results['worst_f1']:
                results['worst_f1'] = f1[i]
                results['worst_class'] = int(cls)
        
        results['all_classes_acceptable'] = results['worst_f1'] > 0.70  # 70% F1 threshold
        
        self.validation_results['class_balance'] = results
        
        return results
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = 'Confusion Matrix',
        save_path: Optional[str] = None
    ):
        """
        Plot confusion matrix.
        
        Args:
            cm: Confusion matrix
            class_names: Class names
            title: Plot title
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 8))
        
        # Normalize
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=class_names if class_names else range(len(cm)),
            yticklabels=class_names if class_names else range(len(cm))
        )
        
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Confusion matrix saved to: {save_path}")
        
        plt.close()
    
    def plot_performance_comparison(
        self,
        comparisons: List[Dict],
        save_path: Optional[str] = None
    ):
        """
        Plot performance comparison across classifiers.
        
        Args:
            comparisons: List of comparison dictionaries
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        classifier_names = [c['classifier_type'] for c in comparisons]
        synthetic_acc = [c['synthetic_accuracy'] for c in comparisons]
        baseline_acc = [c['baseline_accuracy'] for c in comparisons]
        
        # Accuracy comparison
        x = np.arange(len(classifier_names))
        width = 0.35
        
        axes[0].bar(x - width/2, synthetic_acc, width, label='Synthetic→Real', alpha=0.8)
        axes[0].bar(x + width/2, baseline_acc, width, label='Real→Real (Baseline)', alpha=0.8)
        axes[0].set_xlabel('Classifier')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Accuracy Comparison')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(classifier_names, rotation=45, ha='right')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy drop
        accuracy_drops = [c['accuracy_drop'] for c in comparisons]
        
        axes[1].bar(classifier_names, accuracy_drops, alpha=0.8, color='coral')
        axes[1].axhline(y=0.10, color='r', linestyle='--', label='10% Threshold')
        axes[1].set_xlabel('Classifier')
        axes[1].set_ylabel('Accuracy Drop')
        axes[1].set_title('Accuracy Drop (Baseline - Synthetic)')
        axes[1].set_xticklabels(classifier_names, rotation=45, ha='right')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Performance comparison saved to: {save_path}")
        
        plt.close()
    
    def generate_summary(self) -> Dict:
        """Generate summary of downstream validation."""
        summary = {
            'validations_run': len(self.validation_results),
            'overall_status': 'UNKNOWN'
        }
        
        if 'synthetic_vs_baseline' in self.validation_results:
            svb = self.validation_results['synthetic_vs_baseline']
            summary['mean_accuracy_drop'] = svb['mean_accuracy_drop']
            summary['mean_f1_drop'] = svb['mean_f1_drop']
            summary['meets_threshold'] = svb['meets_threshold']
        
        if 'class_balance' in self.validation_results:
            cb = self.validation_results['class_balance']
            summary['worst_class_f1'] = cb['worst_f1']
            summary['all_classes_acceptable'] = cb['all_classes_acceptable']
        
        # Overall status
        passes = []
        if 'meets_threshold' in summary:
            passes.append(summary['meets_threshold'])
        if 'all_classes_acceptable' in summary:
            passes.append(summary['all_classes_acceptable'])
        
        if passes:
            summary['overall_status'] = 'PASS' if all(passes) else 'FAIL'
        
        return summary
    
    def print_summary(self):
        """Print summary of downstream validation."""
        summary = self.generate_summary()
        
        print("\n" + "="*70)
        print("🎯 DOWNSTREAM VALIDATION SUMMARY")
        print("="*70)
        
        print(f"\nOverall Status: {summary['overall_status']}")
        
        if 'mean_accuracy_drop' in summary:
            print(f"\n✓ Synthetic→Real Performance:")
            print(f"  Mean Accuracy Drop: {summary['mean_accuracy_drop']:.1%}")
            print(f"  Mean F1 Drop: {summary['mean_f1_drop']:.1%}")
            print(f"  Meets Threshold (<10%): {'✅ YES' if summary['meets_threshold'] else '❌ NO'}")
        
        if 'worst_class_f1' in summary:
            print(f"\n✓ Class Balance:")
            print(f"  Worst Class F1: {summary['worst_class_f1']:.3f}")
            print(f"  All Classes Acceptable (>70%): {'✅ YES' if summary['all_classes_acceptable'] else '❌ NO'}")
        
        print("\n" + "="*70 + "\n")


def test_downstream_validation():
    """Test downstream validation with dummy data."""
    print("Testing Downstream Validation...\n")
    
    # Create dummy data
    np.random.seed(42)
    n_samples = 1000
    n_features = 57
    n_classes = 5
    
    # Real data
    real_X = np.random.randn(n_samples, n_features)
    real_y = np.random.randint(0, n_classes, n_samples)
    
    # Synthetic data (slightly different distribution)
    synthetic_X = real_X + np.random.randn(n_samples, n_features) * 0.3
    synthetic_y = real_y.copy()
    
    # Split real data
    real_train_X, real_test_X, real_train_y, real_test_y = train_test_split(
        real_X, real_y, test_size=0.3, random_state=42
    )
    
    # Create validator
    validator = DownstreamValidator(random_state=42)
    
    print("1. Training on Synthetic, Testing on Real...")
    synthetic_results = validator.train_test_classifier(
        synthetic_X, synthetic_y,
        real_test_X, real_test_y,
        classifier_type='random_forest'
    )
    print(f"  ✓ Accuracy: {synthetic_results['accuracy']:.3f}")
    print(f"  ✓ F1 Score: {synthetic_results['f1_score']:.3f}")
    
    print("\n2. Computing Baseline (Real→Real)...")
    baseline_results = validator.compute_baseline_performance(
        real_train_X, real_train_y,
        real_test_X, real_test_y,
        classifier_type='random_forest'
    )
    print(f"  ✓ Accuracy: {baseline_results['accuracy']:.3f}")
    print(f"  ✓ F1 Score: {baseline_results['f1_score']:.3f}")
    
    print("\n3. Comparing Synthetic vs Baseline...")
    comparison = validator.compare_synthetic_vs_baseline(
        synthetic_X, synthetic_y,
        real_train_X, real_train_y,
        real_test_X, real_test_y,
        classifier_types=['random_forest', 'logistic']
    )
    print(f"  ✓ Mean Accuracy Drop: {comparison['mean_accuracy_drop']:.1%}")
    print(f"  ✓ Meets Threshold: {comparison['meets_threshold']}")
    
    print("\n4. Validating Class Balance...")
    class_balance = validator.validate_class_balance(
        synthetic_X, synthetic_y,
        real_test_X, real_test_y
    )
    print(f"  ✓ Worst Class F1: {class_balance['worst_f1']:.3f}")
    print(f"  ✓ All Classes Acceptable: {class_balance['all_classes_acceptable']}")
    
    print("\n5. Generating Plots...")
    validator.plot_confusion_matrix(
        synthetic_results['confusion_matrix'],
        title='Synthetic→Real Confusion Matrix',
        save_path='test_confusion_matrix.png'
    )
    
    validator.plot_performance_comparison(
        comparison['classifier_comparisons'],
        save_path='test_performance_comparison.png'
    )
    
    print("\n6. Generating Summary...")
    validator.print_summary()
    
    print("✅ Downstream validation test complete!")


if __name__ == '__main__':
    test_downstream_validation()
