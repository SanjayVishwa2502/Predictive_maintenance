"""
Validation Package for HC-GAN
Phase 3.6 - Validation & Testing

Provides comprehensive validation suite:
- Statistical validation (KS-test, correlation, moments)
- Profile validation (baseline consistency, fault signatures)
- Conditioning tests (category, machine, fault, context)
- Physics validation (temperature, vibration, power, thermodynamics)
- Downstream validation (classifier performance on real data)
- Report generation (JSON, HTML, visualizations)
"""

from .statistical_validation import StatisticalValidator
from .profile_validation import ProfileValidator
from .conditioning_tests import ConditioningTester
from .physics_validation import PhysicsValidator
from .downstream_validation import DownstreamValidator
from .generate_validation_report import ValidationReportGenerator

__all__ = [
    'StatisticalValidator',
    'ProfileValidator',
    'ConditioningTester',
    'PhysicsValidator',
    'DownstreamValidator',
    'ValidationReportGenerator'
]

__version__ = '1.0.0'
