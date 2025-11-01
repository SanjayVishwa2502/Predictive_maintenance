"""
Statistical Validation for HC-GAN
Phase 3.6 - Validation & Testing

Validates synthetic data against statistical distributions:
- KS-test (Kolmogorov-Smirnov) for distribution matching
- Correlation matrix comparison
- Statistical moments (mean, std, skewness, kurtosis)
- Feature distributions
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class StatisticalValidator:
    """
    Validates synthetic data using statistical tests.
    """
    
    def __init__(self, alpha: float = 0.05):
        """
        Args:
            alpha: Significance level for statistical tests (default: 0.05)
        """
        self.alpha = alpha
        self.results = {}
    
    def kolmogorov_smirnov_test(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Dict]:
        """
        Perform KS-test for each feature.
        
        Args:
            real_data: Real samples [n_samples, n_features]
            synthetic_data: Synthetic samples [n_samples, n_features]
            feature_names: Names of features
            
        Returns:
            Dictionary with KS statistics and p-values per feature
        """
        n_features = real_data.shape[1]
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        
        ks_results = {}
        
        for i, name in enumerate(feature_names):
            real_feature = real_data[:, i]
            synth_feature = synthetic_data[:, i]
            
            # Perform KS test
            statistic, pvalue = stats.ks_2samp(real_feature, synth_feature)
            
            ks_results[name] = {
                'statistic': statistic,
                'pvalue': pvalue,
                'passed': pvalue > self.alpha,
                'alpha': self.alpha
            }
        
        # Compute pass rate
        passed = sum(1 for r in ks_results.values() if r['passed'])
        pass_rate = passed / n_features
        
        self.results['ks_test'] = {
            'individual_features': ks_results,
            'pass_rate': pass_rate,
            'passed_features': passed,
            'total_features': n_features,
            'threshold': 0.80  # 80% pass rate target
        }
        
        return ks_results
    
    def compare_correlation_matrices(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Compare correlation matrices between real and synthetic data.
        
        Args:
            real_data: Real samples [n_samples, n_features]
            synthetic_data: Synthetic samples [n_samples, n_features]
            feature_names: Names of features
            
        Returns:
            Dictionary with correlation metrics
        """
        # Compute correlation matrices
        real_corr = np.corrcoef(real_data.T)
        synth_corr = np.corrcoef(synthetic_data.T)
        
        # Frobenius norm of difference
        corr_diff = np.linalg.norm(real_corr - synth_corr, 'fro')
        
        # Mean absolute error
        mae = np.mean(np.abs(real_corr - synth_corr))
        
        # Correlation of correlation matrices
        # Flatten and compute correlation
        real_flat = real_corr[np.triu_indices_from(real_corr, k=1)]
        synth_flat = synth_corr[np.triu_indices_from(synth_corr, k=1)]
        corr_of_corr = np.corrcoef(real_flat, synth_flat)[0, 1]
        
        result = {
            'frobenius_norm_diff': corr_diff,
            'mean_absolute_error': mae,
            'correlation_of_correlations': corr_of_corr,
            'real_correlation_matrix': real_corr,
            'synthetic_correlation_matrix': synth_corr
        }
        
        self.results['correlation_comparison'] = result
        
        return result
    
    def compare_statistical_moments(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Dict]:
        """
        Compare statistical moments (mean, std, skew, kurtosis).
        
        Args:
            real_data: Real samples [n_samples, n_features]
            synthetic_data: Synthetic samples [n_samples, n_features]
            feature_names: Names of features
            
        Returns:
            Dictionary with moment comparisons
        """
        n_features = real_data.shape[1]
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        
        moments_results = {}
        
        for i, name in enumerate(feature_names):
            real_feature = real_data[:, i]
            synth_feature = synthetic_data[:, i]
            
            moments_results[name] = {
                'mean': {
                    'real': np.mean(real_feature),
                    'synthetic': np.mean(synth_feature),
                    'diff': np.abs(np.mean(real_feature) - np.mean(synth_feature))
                },
                'std': {
                    'real': np.std(real_feature),
                    'synthetic': np.std(synth_feature),
                    'diff': np.abs(np.std(real_feature) - np.std(synth_feature))
                },
                'skewness': {
                    'real': stats.skew(real_feature),
                    'synthetic': stats.skew(synth_feature),
                    'diff': np.abs(stats.skew(real_feature) - stats.skew(synth_feature))
                },
                'kurtosis': {
                    'real': stats.kurtosis(real_feature),
                    'synthetic': stats.kurtosis(synth_feature),
                    'diff': np.abs(stats.kurtosis(real_feature) - stats.kurtosis(synth_feature))
                }
            }
        
        self.results['statistical_moments'] = moments_results
        
        return moments_results
    
    def plot_distributions(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
        n_features_to_plot: int = 10,
        save_path: Optional[str] = None
    ):
        """
        Plot distribution comparisons for selected features.
        
        Args:
            real_data: Real samples
            synthetic_data: Synthetic samples
            feature_names: Feature names
            n_features_to_plot: Number of features to plot
            save_path: Path to save plot
        """
        n_features = min(n_features_to_plot, real_data.shape[1])
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(real_data.shape[1])]
        
        # Create subplots
        fig, axes = plt.subplots(
            (n_features + 1) // 2, 2,
            figsize=(15, 4 * ((n_features + 1) // 2))
        )
        axes = axes.flatten()
        
        for i in range(n_features):
            ax = axes[i]
            
            # Plot histograms
            ax.hist(real_data[:, i], bins=50, alpha=0.5, label='Real', density=True)
            ax.hist(synthetic_data[:, i], bins=50, alpha=0.5, label='Synthetic', density=True)
            
            ax.set_xlabel('Value')
            ax.set_ylabel('Density')
            ax.set_title(f'{feature_names[i]}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(n_features, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Distribution plots saved to: {save_path}")
        
        plt.close()
    
    def plot_correlation_heatmaps(
        self,
        real_data: np.ndarray,
        synthetic_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot correlation matrix heatmaps.
        
        Args:
            real_data: Real samples
            synthetic_data: Synthetic samples
            feature_names: Feature names
            save_path: Path to save plot
        """
        real_corr = np.corrcoef(real_data.T)
        synth_corr = np.corrcoef(synthetic_data.T)
        
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # Real correlation
        sns.heatmap(real_corr, ax=axes[0], cmap='coolwarm', center=0,
                   vmin=-1, vmax=1, square=True)
        axes[0].set_title('Real Data Correlation')
        
        # Synthetic correlation
        sns.heatmap(synth_corr, ax=axes[1], cmap='coolwarm', center=0,
                   vmin=-1, vmax=1, square=True)
        axes[1].set_title('Synthetic Data Correlation')
        
        # Difference
        diff = real_corr - synth_corr
        sns.heatmap(diff, ax=axes[2], cmap='RdBu_r', center=0,
                   vmin=-0.5, vmax=0.5, square=True)
        axes[2].set_title('Difference (Real - Synthetic)')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Correlation heatmaps saved to: {save_path}")
        
        plt.close()
    
    def generate_summary_report(self) -> Dict:
        """
        Generate summary of all validation results.
        
        Returns:
            Summary dictionary
        """
        summary = {
            'overall_status': 'UNKNOWN',
            'ks_test': {},
            'correlation': {},
            'moments': {}
        }
        
        # KS test summary
        if 'ks_test' in self.results:
            ks = self.results['ks_test']
            summary['ks_test'] = {
                'pass_rate': ks['pass_rate'],
                'passed_features': ks['passed_features'],
                'total_features': ks['total_features'],
                'meets_threshold': ks['pass_rate'] >= ks['threshold'],
                'threshold': ks['threshold']
            }
        
        # Correlation summary
        if 'correlation_comparison' in self.results:
            corr = self.results['correlation_comparison']
            summary['correlation'] = {
                'frobenius_norm': corr['frobenius_norm_diff'],
                'mae': corr['mean_absolute_error'],
                'correlation_of_correlations': corr['correlation_of_correlations']
            }
        
        # Determine overall status
        ks_pass = summary['ks_test'].get('meets_threshold', False) if 'ks_test' in summary else False
        corr_good = summary['correlation'].get('correlation_of_correlations', 0) > 0.9 if 'correlation' in summary else False
        
        if ks_pass and corr_good:
            summary['overall_status'] = 'PASS'
        elif ks_pass or corr_good:
            summary['overall_status'] = 'PARTIAL_PASS'
        else:
            summary['overall_status'] = 'FAIL'
        
        return summary
    
    def print_summary(self):
        """Print summary of validation results."""
        summary = self.generate_summary_report()
        
        print("\n" + "="*70)
        print("📊 STATISTICAL VALIDATION SUMMARY")
        print("="*70)
        
        print(f"\nOverall Status: {summary['overall_status']}")
        
        if 'ks_test' in summary:
            ks = summary['ks_test']
            print(f"\n✓ KS-Test:")
            print(f"  Pass Rate: {ks['pass_rate']:.1%} ({ks['passed_features']}/{ks['total_features']} features)")
            print(f"  Threshold: {ks['threshold']:.1%}")
            print(f"  Status: {'✅ PASS' if ks['meets_threshold'] else '❌ FAIL'}")
        
        if 'correlation' in summary:
            corr = summary['correlation']
            print(f"\n✓ Correlation Comparison:")
            print(f"  Frobenius Norm: {corr['frobenius_norm']:.4f}")
            print(f"  MAE: {corr['mae']:.4f}")
            print(f"  Correlation of Correlations: {corr['correlation_of_correlations']:.4f}")
            print(f"  Status: {'✅ PASS' if corr['correlation_of_correlations'] > 0.9 else '❌ FAIL'}")
        
        print("\n" + "="*70 + "\n")


def test_statistical_validation():
    """Test statistical validation with dummy data."""
    print("Testing Statistical Validation...\n")
    
    # Create dummy data
    np.random.seed(42)
    n_samples_real = 1000
    n_samples_synth = 1000
    n_features = 57
    
    # Real data (multivariate normal)
    mean_real = np.random.randn(n_features) * 10
    cov_real = np.random.randn(n_features, n_features)
    cov_real = cov_real @ cov_real.T  # Make positive semidefinite
    real_data = np.random.multivariate_normal(mean_real, cov_real, n_samples_real)
    
    # Synthetic data (slightly different distribution)
    mean_synth = mean_real + np.random.randn(n_features) * 0.5  # Small shift
    cov_synth = cov_real + np.random.randn(n_features, n_features) * 0.1
    cov_synth = (cov_synth + cov_synth.T) / 2  # Symmetrize
    synthetic_data = np.random.multivariate_normal(mean_synth, cov_synth, n_samples_synth)
    
    # Create validator
    validator = StatisticalValidator(alpha=0.05)
    
    print("1. Running KS-Test...")
    ks_results = validator.kolmogorov_smirnov_test(
        real_data, synthetic_data,
        feature_names=[f"sensor_{i}" for i in range(n_features)]
    )
    print(f"  ✓ Completed for {len(ks_results)} features")
    
    print("\n2. Comparing Correlation Matrices...")
    corr_results = validator.compare_correlation_matrices(real_data, synthetic_data)
    print(f"  ✓ Frobenius Norm Diff: {corr_results['frobenius_norm_diff']:.4f}")
    print(f"  ✓ Correlation of Correlations: {corr_results['correlation_of_correlations']:.4f}")
    
    print("\n3. Comparing Statistical Moments...")
    moments = validator.compare_statistical_moments(real_data, synthetic_data)
    print(f"  ✓ Completed for {len(moments)} features")
    
    print("\n4. Generating Plots...")
    validator.plot_distributions(
        real_data, synthetic_data,
        n_features_to_plot=6,
        save_path='test_distributions.png'
    )
    
    validator.plot_correlation_heatmaps(
        real_data, synthetic_data,
        save_path='test_correlations.png'
    )
    
    print("\n5. Generating Summary...")
    validator.print_summary()
    
    print("✅ Statistical validation test complete!")


if __name__ == '__main__':
    test_statistical_validation()
