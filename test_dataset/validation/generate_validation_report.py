"""
Validation Report Generator for HC-GAN
Phase 3.6 - Validation & Testing

Aggregates all validation results into comprehensive report:
- Statistical validation results
- Profile validation results
- Conditioning test results
- Physics validation results
- Downstream validation results
- Phase 3 success criteria evaluation
- HTML/JSON report generation
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import matplotlib.pyplot as plt

# Import all validators
from .statistical_validation import StatisticalValidator
from .profile_validation import ProfileValidator
from .conditioning_tests import ConditioningTester
from .physics_validation import PhysicsValidator
from .downstream_validation import DownstreamValidator


class ValidationReportGenerator:
    """
    Generates comprehensive validation report for HC-GAN.
    """
    
    def __init__(self, output_dir: str = "./validation_reports"):
        """
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.report_data = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'phase': 'Phase 3.6 - Validation & Testing'
            },
            'statistical_validation': {},
            'profile_validation': {},
            'conditioning_tests': {},
            'physics_validation': {},
            'downstream_validation': {},
            'success_criteria': {},
            'overall_assessment': {}
        }
    
    def add_statistical_validation(self, validator: StatisticalValidator):
        """Add statistical validation results."""
        summary = validator.generate_summary_report()
        
        self.report_data['statistical_validation'] = {
            'overall_status': summary['overall_status'],
            'ks_test': summary.get('ks_test', {}),
            'correlation': summary.get('correlation', {}),
            'moments': summary.get('moments', {})
        }
    
    def add_profile_validation(self, validator: ProfileValidator):
        """Add profile validation results."""
        summary = validator.generate_summary()
        
        self.report_data['profile_validation'] = {
            'overall_status': summary['overall_status'],
            'overall_pass_rate': summary['overall_pass_rate'],
            'baseline_validations': len(summary['baseline_validations']),
            'fault_validations': len(summary['fault_validations']),
            'load_validations': len(summary['load_validations']),
            'characteristic_validations': len(summary['characteristic_validations'])
        }
    
    def add_conditioning_tests(self, tester: ConditioningTester):
        """Add conditioning test results."""
        summary = tester.generate_summary()
        
        self.report_data['conditioning_tests'] = {
            'overall_status': summary['overall_status'],
            'effectiveness_rate': summary['effectiveness_rate'],
            'tests_run': summary['tests_run']
        }
    
    def add_physics_validation(self, validator: PhysicsValidator):
        """Add physics validation results."""
        summary = validator.generate_summary()
        
        self.report_data['physics_validation'] = {
            'overall_status': summary['overall_status'],
            'validity_rate': summary['validity_rate'],
            'validations_run': summary['validations_run']
        }
    
    def add_downstream_validation(self, validator: DownstreamValidator):
        """Add downstream validation results."""
        summary = validator.generate_summary()
        
        self.report_data['downstream_validation'] = {
            'overall_status': summary.get('overall_status', 'UNKNOWN'),
            'mean_accuracy_drop': summary.get('mean_accuracy_drop', 0),
            'mean_f1_drop': summary.get('mean_f1_drop', 0),
            'meets_threshold': summary.get('meets_threshold', False)
        }
    
    def evaluate_success_criteria(self):
        """
        Evaluate Phase 3 success criteria.
        
        Phase 3 Success Criteria:
        1. Statistical Validation: KS-test p>0.05 for 80%+ sensors
        2. Profile Consistency: 90%+ normal samples within baselines
        3. Physical Constraints: 95%+ samples satisfy physics
        4. Conditioning Effectiveness: Clear separation between conditions
        5. Downstream Performance: <10% accuracy drop on real data
        """
        criteria = {}
        
        # Criterion 1: Statistical Validation
        stat_val = self.report_data['statistical_validation']
        ks_pass_rate = stat_val.get('ks_test', {}).get('pass_rate', 0)
        criteria['statistical_validation'] = {
            'criterion': 'KS-test p>0.05 for 80%+ sensors',
            'actual': f"{ks_pass_rate:.1%}",
            'threshold': '80%',
            'passed': ks_pass_rate >= 0.80,
            'status': stat_val.get('overall_status', 'UNKNOWN')
        }
        
        # Criterion 2: Profile Consistency
        prof_val = self.report_data['profile_validation']
        profile_pass_rate = prof_val.get('overall_pass_rate', 0)
        criteria['profile_consistency'] = {
            'criterion': '90%+ samples within baselines',
            'actual': f"{profile_pass_rate:.1%}",
            'threshold': '90%',
            'passed': profile_pass_rate >= 0.90,
            'status': prof_val.get('overall_status', 'UNKNOWN')
        }
        
        # Criterion 3: Physical Constraints
        phys_val = self.report_data['physics_validation']
        physics_validity = phys_val.get('validity_rate', 0)
        criteria['physical_constraints'] = {
            'criterion': '95%+ samples satisfy physics',
            'actual': f"{physics_validity:.1%}",
            'threshold': '95%',
            'passed': physics_validity >= 0.95,
            'status': phys_val.get('overall_status', 'UNKNOWN')
        }
        
        # Criterion 4: Conditioning Effectiveness
        cond_test = self.report_data['conditioning_tests']
        cond_effectiveness = cond_test.get('effectiveness_rate', 0)
        criteria['conditioning_effectiveness'] = {
            'criterion': 'Clear separation between conditions',
            'actual': f"{cond_effectiveness:.1%}",
            'threshold': '75%',
            'passed': cond_effectiveness >= 0.75,
            'status': cond_test.get('overall_status', 'UNKNOWN')
        }
        
        # Criterion 5: Downstream Performance
        down_val = self.report_data['downstream_validation']
        accuracy_drop = down_val.get('mean_accuracy_drop', 1.0)
        criteria['downstream_performance'] = {
            'criterion': '<10% accuracy drop on real data',
            'actual': f"{accuracy_drop:.1%}",
            'threshold': '<10%',
            'passed': accuracy_drop < 0.10,
            'status': 'PASS' if accuracy_drop < 0.10 else 'FAIL'
        }
        
        self.report_data['success_criteria'] = criteria
        
        # Overall assessment
        all_passed = all(c['passed'] for c in criteria.values())
        pass_count = sum(1 for c in criteria.values() if c['passed'])
        
        self.report_data['overall_assessment'] = {
            'status': 'PASS' if all_passed else 'PARTIAL_PASS' if pass_count >= 4 else 'FAIL',
            'criteria_passed': pass_count,
            'criteria_total': len(criteria),
            'pass_rate': pass_count / len(criteria),
            'ready_for_phase_4': all_passed
        }
    
    def generate_summary_plot(self, save_path: Optional[str] = None):
        """Generate summary visualization."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('HC-GAN Validation Summary', fontsize=16, fontweight='bold')
        
        # 1. Success Criteria
        ax = axes[0, 0]
        criteria = self.report_data['success_criteria']
        criteria_names = list(criteria.keys())
        criteria_passed = [1 if criteria[c]['passed'] else 0 for c in criteria_names]
        
        colors = ['green' if p else 'red' for p in criteria_passed]
        ax.barh(range(len(criteria_names)), criteria_passed, color=colors, alpha=0.7)
        ax.set_yticks(range(len(criteria_names)))
        ax.set_yticklabels([c.replace('_', ' ').title() for c in criteria_names], fontsize=8)
        ax.set_xlabel('Pass (1) / Fail (0)')
        ax.set_title('Success Criteria')
        ax.set_xlim([0, 1.2])
        ax.grid(True, alpha=0.3)
        
        # 2. Statistical Validation
        ax = axes[0, 1]
        stat_val = self.report_data['statistical_validation']
        ks_pass_rate = stat_val.get('ks_test', {}).get('pass_rate', 0)
        corr_score = stat_val.get('correlation', {}).get('correlation_of_correlations', 0)
        
        metrics = ['KS-Test\nPass Rate', 'Correlation\nScore']
        values = [ks_pass_rate, corr_score]
        
        ax.bar(metrics, values, color=['skyblue', 'lightcoral'], alpha=0.7)
        ax.axhline(y=0.80, color='g', linestyle='--', label='Threshold')
        ax.set_ylabel('Score')
        ax.set_title('Statistical Validation')
        ax.set_ylim([0, 1.1])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 3. Profile Validation
        ax = axes[0, 2]
        prof_val = self.report_data['profile_validation']
        pass_rate = prof_val.get('overall_pass_rate', 0)
        
        ax.bar(['Profile\nPass Rate'], [pass_rate], color='lightgreen', alpha=0.7)
        ax.axhline(y=0.90, color='g', linestyle='--', label='Threshold')
        ax.set_ylabel('Score')
        ax.set_title('Profile Validation')
        ax.set_ylim([0, 1.1])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 4. Physics Validation
        ax = axes[1, 0]
        phys_val = self.report_data['physics_validation']
        validity_rate = phys_val.get('validity_rate', 0)
        
        ax.bar(['Physics\nValidity Rate'], [validity_rate], color='lightyellow', alpha=0.7)
        ax.axhline(y=0.95, color='g', linestyle='--', label='Threshold')
        ax.set_ylabel('Score')
        ax.set_title('Physics Validation')
        ax.set_ylim([0, 1.1])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 5. Conditioning Tests
        ax = axes[1, 1]
        cond_test = self.report_data['conditioning_tests']
        effectiveness = cond_test.get('effectiveness_rate', 0)
        
        ax.bar(['Conditioning\nEffectiveness'], [effectiveness], color='plum', alpha=0.7)
        ax.axhline(y=0.75, color='g', linestyle='--', label='Threshold')
        ax.set_ylabel('Score')
        ax.set_title('Conditioning Tests')
        ax.set_ylim([0, 1.1])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 6. Downstream Performance
        ax = axes[1, 2]
        down_val = self.report_data['downstream_validation']
        accuracy_drop = down_val.get('mean_accuracy_drop', 0)
        
        ax.bar(['Accuracy\nDrop'], [accuracy_drop], color='salmon', alpha=0.7)
        ax.axhline(y=0.10, color='r', linestyle='--', label='Max Threshold')
        ax.set_ylabel('Drop')
        ax.set_title('Downstream Validation')
        ax.set_ylim([0, max(0.20, accuracy_drop * 1.2)])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.output_dir / 'validation_summary.png'
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Summary plot saved to: {save_path}")
        plt.close()
    
    def save_json_report(self, filename: Optional[str] = None):
        """Save report as JSON."""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"validation_report_{timestamp}.json"
        
        filepath = self.output_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(self.report_data, f, indent=2)
        
        print(f"💾 JSON report saved to: {filepath}")
    
    def generate_html_report(self, filename: Optional[str] = None):
        """Generate HTML report."""
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"validation_report_{timestamp}.html"
        
        filepath = self.output_dir / filename
        
        html_content = self._build_html_report()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"📄 HTML report saved to: {filepath}")
    
    def _build_html_report(self) -> str:
        """Build HTML report content."""
        overall = self.report_data['overall_assessment']
        
        status_color = {
            'PASS': 'green',
            'PARTIAL_PASS': 'orange',
            'FAIL': 'red',
            'UNKNOWN': 'gray'
        }
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>HC-GAN Validation Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
        }}
        .header {{
            background-color: #2c3e50;
            color: white;
            padding: 20px;
            border-radius: 5px;
        }}
        .section {{
            background-color: white;
            margin: 20px 0;
            padding: 20px;
            border-radius: 5px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .status {{
            font-size: 24px;
            font-weight: bold;
            color: {status_color.get(overall['status'], 'gray')};
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 10px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #3498db;
            color: white;
        }}
        .pass {{
            background-color: #d4edda;
            color: #155724;
            font-weight: bold;
        }}
        .fail {{
            background-color: #f8d7da;
            color: #721c24;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🚀 HC-GAN Validation Report</h1>
        <p>Phase 3.6 - Validation & Testing</p>
        <p>Generated: {self.report_data['metadata']['generated_at']}</p>
    </div>
    
    <div class="section">
        <h2>Overall Assessment</h2>
        <p class="status">Status: {overall['status']}</p>
        <p><strong>Criteria Passed:</strong> {overall['criteria_passed']}/{overall['criteria_total']} ({overall['pass_rate']:.1%})</p>
        <p><strong>Ready for Phase 4.1 Training:</strong> {'✅ YES' if overall['ready_for_phase_4'] else '❌ NO'}</p>
    </div>
    
    <div class="section">
        <h2>Success Criteria</h2>
        <table>
            <tr>
                <th>Criterion</th>
                <th>Threshold</th>
                <th>Actual</th>
                <th>Status</th>
            </tr>
"""
        
        for name, criterion in self.report_data['success_criteria'].items():
            status_class = 'pass' if criterion['passed'] else 'fail'
            html += f"""
            <tr>
                <td>{criterion['criterion']}</td>
                <td>{criterion['threshold']}</td>
                <td>{criterion['actual']}</td>
                <td class="{status_class}">{criterion['status']}</td>
            </tr>
"""
        
        html += """
        </table>
    </div>
    
    <div class="section">
        <h2>Validation Details</h2>
        
        <h3>📊 Statistical Validation</h3>
"""
        
        stat_val = self.report_data['statistical_validation']
        html += f"""
        <p><strong>Overall Status:</strong> {stat_val.get('overall_status', 'N/A')}</p>
        <p><strong>KS-Test Pass Rate:</strong> {stat_val.get('ks_test', {}).get('pass_rate', 0):.1%}</p>
        <p><strong>Correlation Score:</strong> {stat_val.get('correlation', {}).get('correlation_of_correlations', 0):.3f}</p>
        
        <h3>🔍 Profile Validation</h3>
"""
        
        prof_val = self.report_data['profile_validation']
        html += f"""
        <p><strong>Overall Status:</strong> {prof_val.get('overall_status', 'N/A')}</p>
        <p><strong>Pass Rate:</strong> {prof_val.get('overall_pass_rate', 0):.1%}</p>
        
        <h3>⚙️  Physics Validation</h3>
"""
        
        phys_val = self.report_data['physics_validation']
        html += f"""
        <p><strong>Overall Status:</strong> {phys_val.get('overall_status', 'N/A')}</p>
        <p><strong>Validity Rate:</strong> {phys_val.get('validity_rate', 0):.1%}</p>
        
        <h3>🎯 Conditioning Tests</h3>
"""
        
        cond_test = self.report_data['conditioning_tests']
        html += f"""
        <p><strong>Overall Status:</strong> {cond_test.get('overall_status', 'N/A')}</p>
        <p><strong>Effectiveness Rate:</strong> {cond_test.get('effectiveness_rate', 0):.1%}</p>
        
        <h3>🎯 Downstream Validation</h3>
"""
        
        down_val = self.report_data['downstream_validation']
        html += f"""
        <p><strong>Overall Status:</strong> {down_val.get('overall_status', 'N/A')}</p>
        <p><strong>Mean Accuracy Drop:</strong> {down_val.get('mean_accuracy_drop', 0):.1%}</p>
        <p><strong>Meets Threshold:</strong> {'✅ YES' if down_val.get('meets_threshold', False) else '❌ NO'}</p>
    </div>
    
    <div class="section">
        <h2>Recommendations</h2>
"""
        
        if overall['ready_for_phase_4']:
            html += """
        <p>✅ All validation criteria passed. Proceed to Phase 4.1 (Full Training).</p>
"""
        else:
            html += f"""
        <p>⚠️  {5 - overall['criteria_passed']} validation criteria failed. Review and address issues before Phase 4.1.</p>
        <ul>
"""
            for name, criterion in self.report_data['success_criteria'].items():
                if not criterion['passed']:
                    html += f"<li>Fix: {criterion['criterion']} (Currently: {criterion['actual']}, Target: {criterion['threshold']})</li>\n"
            
            html += """
        </ul>
"""
        
        html += """
    </div>
</body>
</html>
"""
        
        return html
    
    def print_summary(self):
        """Print validation summary to console."""
        overall = self.report_data['overall_assessment']
        
        print("\n" + "="*70)
        print("🚀 HC-GAN VALIDATION REPORT SUMMARY")
        print("="*70)
        
        print(f"\nOverall Status: {overall['status']}")
        print(f"Criteria Passed: {overall['criteria_passed']}/{overall['criteria_total']} ({overall['pass_rate']:.1%})")
        print(f"Ready for Phase 4.1: {'✅ YES' if overall['ready_for_phase_4'] else '❌ NO'}")
        
        print("\n" + "-"*70)
        print("SUCCESS CRITERIA")
        print("-"*70)
        
        for name, criterion in self.report_data['success_criteria'].items():
            status_icon = '✅' if criterion['passed'] else '❌'
            print(f"{status_icon} {criterion['criterion']}")
            print(f"   Actual: {criterion['actual']} | Threshold: {criterion['threshold']}")
        
        print("\n" + "="*70 + "\n")


def test_report_generation():
    """Test report generation with dummy data."""
    print("Testing Validation Report Generation...\n")
    
    # Create report generator
    generator = ValidationReportGenerator(output_dir="./test_validation_reports")
    
    # Add dummy validation results
    generator.report_data['statistical_validation'] = {
        'overall_status': 'PASS',
        'ks_test': {'pass_rate': 0.85},
        'correlation': {'correlation_of_correlations': 0.92}
    }
    
    generator.report_data['profile_validation'] = {
        'overall_status': 'PASS',
        'overall_pass_rate': 0.91
    }
    
    generator.report_data['physics_validation'] = {
        'overall_status': 'PASS',
        'validity_rate': 0.96
    }
    
    generator.report_data['conditioning_tests'] = {
        'overall_status': 'PASS',
        'effectiveness_rate': 0.80
    }
    
    generator.report_data['downstream_validation'] = {
        'overall_status': 'PASS',
        'mean_accuracy_drop': 0.08,
        'meets_threshold': True
    }
    
    print("1. Evaluating Success Criteria...")
    generator.evaluate_success_criteria()
    
    print("\n2. Generating Summary Plot...")
    generator.generate_summary_plot()
    
    print("\n3. Saving JSON Report...")
    generator.save_json_report()
    
    print("\n4. Generating HTML Report...")
    generator.generate_html_report()
    
    print("\n5. Printing Summary...")
    generator.print_summary()
    
    print("✅ Report generation test complete!")


if __name__ == '__main__':
    test_report_generation()
