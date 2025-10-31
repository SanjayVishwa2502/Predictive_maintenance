"""
Conditioning Tests for HC-GAN
Phase 3.6 - Validation & Testing

Tests conditioning effectiveness:
- Category conditioning (11 categories)
- Machine conditioning (21 machines)
- Failure mode conditioning (14 modes)
- Context conditioning (load%, ambient conditions)
- Interpolation smoothness
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

# Import models
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from models.generator import HCGANGenerator
from config.machine_registry import MachineRegistry


class ConditioningTester:
    """
    Tests effectiveness of hierarchical conditioning.
    """
    
    def __init__(
        self,
        generator: HCGANGenerator,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Args:
            generator: Trained HC-GAN generator
            device: Device to run tests on
        """
        self.generator = generator.to(device)
        self.generator.eval()
        self.device = device
        self.machine_registry = MachineRegistry.MACHINES
        self.test_results = {}
    
    def test_category_conditioning(
        self,
        n_samples_per_category: int = 100,
        feature_indices: Optional[List[int]] = None
    ) -> Dict:
        """
        Test category conditioning by generating samples for each category.
        
        Args:
            n_samples_per_category: Number of samples per category
            feature_indices: Indices of features to analyze
            
        Returns:
            Test results dictionary
        """
        print("Testing Category Conditioning...")
        
        categories = list(set(m['category_id'] for m in self.machine_registry.values()))
        
        results = {
            'categories_tested': len(categories),
            'samples_per_category': n_samples_per_category,
            'category_separation': {},
            'within_category_consistency': {}
        }
        
        category_samples = {}
        
        with torch.no_grad():
            for category_id in categories:
                # Find a machine in this category
                machine_id = next(
                    mid for mid, m in self.machine_registry.items()
                    if m['category_id'] == category_id
                )
                
                # Generate samples
                z = torch.randn(n_samples_per_category, 128).to(self.device)
                
                # Create conditioning
                category_ids = torch.tensor([category_id] * n_samples_per_category).to(self.device)
                machine_ids = torch.tensor([machine_id] * n_samples_per_category).to(self.device)
                fault_ids = torch.zeros(n_samples_per_category, dtype=torch.long).to(self.device)
                load_pct = torch.full((n_samples_per_category,), 0.5).to(self.device)
                ambient_temp = torch.full((n_samples_per_category,), 25.0).to(self.device)
                ambient_humidity = torch.full((n_samples_per_category,), 50.0).to(self.device)
                operating_hours = torch.full((n_samples_per_category,), 1000.0).to(self.device)
                
                samples = self.generator(
                    z, category_ids, machine_ids, fault_ids,
                    load_pct, ambient_temp, ambient_humidity, operating_hours
                )
                
                category_samples[category_id] = samples.cpu().numpy()
                
                # Within-category consistency (std of means across samples)
                consistency = np.std(np.mean(samples.cpu().numpy(), axis=1))
                results['within_category_consistency'][category_id] = consistency
        
        # Between-category separation (mean distance)
        separations = []
        category_list = list(category_samples.keys())
        
        for i, cat1 in enumerate(category_list):
            for cat2 in category_list[i+1:]:
                mean1 = np.mean(category_samples[cat1], axis=0)
                mean2 = np.mean(category_samples[cat2], axis=0)
                distance = np.linalg.norm(mean1 - mean2)
                separations.append(distance)
                results['category_separation'][f'{cat1}_vs_{cat2}'] = distance
        
        results['mean_separation'] = np.mean(separations) if separations else 0
        results['separation_std'] = np.std(separations) if separations else 0
        results['conditioning_effective'] = results['mean_separation'] > 1.0  # Threshold
        
        self.test_results['category_conditioning'] = results
        
        print(f"  ✓ Tested {len(categories)} categories")
        print(f"  ✓ Mean separation: {results['mean_separation']:.4f}")
        print(f"  ✓ Effective: {results['conditioning_effective']}")
        
        return results
    
    def test_machine_conditioning(
        self,
        category_id: int,
        n_samples_per_machine: int = 100
    ) -> Dict:
        """
        Test machine conditioning within a category.
        
        Args:
            category_id: Category to test
            n_samples_per_machine: Samples per machine
            
        Returns:
            Test results dictionary
        """
        print(f"Testing Machine Conditioning (Category {category_id})...")
        
        # Get machines in this category
        machines = [
            mid for mid, m in self.machine_registry.items()
            if m['category_id'] == category_id
        ]
        
        results = {
            'category_id': category_id,
            'machines_tested': len(machines),
            'samples_per_machine': n_samples_per_machine,
            'machine_separation': {},
            'within_machine_consistency': {}
        }
        
        machine_samples = {}
        
        with torch.no_grad():
            for machine_id in machines:
                # Generate samples
                z = torch.randn(n_samples_per_machine, 128).to(self.device)
                
                category_ids = torch.tensor([category_id] * n_samples_per_machine).to(self.device)
                machine_ids = torch.tensor([machine_id] * n_samples_per_machine).to(self.device)
                fault_ids = torch.zeros(n_samples_per_machine, dtype=torch.long).to(self.device)
                load_pct = torch.full((n_samples_per_machine,), 0.5).to(self.device)
                ambient_temp = torch.full((n_samples_per_machine,), 25.0).to(self.device)
                ambient_humidity = torch.full((n_samples_per_machine,), 50.0).to(self.device)
                operating_hours = torch.full((n_samples_per_machine,), 1000.0).to(self.device)
                
                samples = self.generator(
                    z, category_ids, machine_ids, fault_ids,
                    load_pct, ambient_temp, ambient_humidity, operating_hours
                )
                
                machine_samples[machine_id] = samples.cpu().numpy()
                
                # Within-machine consistency
                consistency = np.std(np.mean(samples.cpu().numpy(), axis=1))
                results['within_machine_consistency'][machine_id] = consistency
        
        # Between-machine separation
        separations = []
        machine_list = list(machine_samples.keys())
        
        for i, m1 in enumerate(machine_list):
            for m2 in machine_list[i+1:]:
                mean1 = np.mean(machine_samples[m1], axis=0)
                mean2 = np.mean(machine_samples[m2], axis=0)
                distance = np.linalg.norm(mean1 - mean2)
                separations.append(distance)
                results['machine_separation'][f'{m1}_vs_{m2}'] = distance
        
        results['mean_separation'] = np.mean(separations) if separations else 0
        results['conditioning_effective'] = results['mean_separation'] > 0.5
        
        self.test_results['machine_conditioning'] = results
        
        print(f"  ✓ Tested {len(machines)} machines")
        print(f"  ✓ Mean separation: {results['mean_separation']:.4f}")
        print(f"  ✓ Effective: {results['conditioning_effective']}")
        
        return results
    
    def test_failure_mode_conditioning(
        self,
        machine_id: int,
        failure_modes: List[int],
        n_samples_per_mode: int = 100
    ) -> Dict:
        """
        Test failure mode conditioning.
        
        Args:
            machine_id: Machine to test
            failure_modes: List of failure mode IDs
            n_samples_per_mode: Samples per mode
            
        Returns:
            Test results dictionary
        """
        print(f"Testing Failure Mode Conditioning (Machine {machine_id})...")
        
        machine = self.machine_registry[machine_id]
        category_id = machine['category_id']
        
        results = {
            'machine_id': machine_id,
            'failure_modes_tested': len(failure_modes),
            'samples_per_mode': n_samples_per_mode,
            'mode_separation': {},
            'normal_vs_fault_separation': {}
        }
        
        mode_samples = {}
        
        with torch.no_grad():
            for fault_id in failure_modes:
                z = torch.randn(n_samples_per_mode, 128).to(self.device)
                
                category_ids = torch.tensor([category_id] * n_samples_per_mode).to(self.device)
                machine_ids = torch.tensor([machine_id] * n_samples_per_mode).to(self.device)
                fault_ids = torch.tensor([fault_id] * n_samples_per_mode).to(self.device)
                load_pct = torch.full((n_samples_per_mode,), 0.5).to(self.device)
                ambient_temp = torch.full((n_samples_per_mode,), 25.0).to(self.device)
                ambient_humidity = torch.full((n_samples_per_mode,), 50.0).to(self.device)
                operating_hours = torch.full((n_samples_per_mode,), 1000.0).to(self.device)
                
                samples = self.generator(
                    z, category_ids, machine_ids, fault_ids,
                    load_pct, ambient_temp, ambient_humidity, operating_hours
                )
                
                mode_samples[fault_id] = samples.cpu().numpy()
        
        # Separation between failure modes
        separations = []
        mode_list = list(mode_samples.keys())
        
        for i, m1 in enumerate(mode_list):
            for m2 in mode_list[i+1:]:
                mean1 = np.mean(mode_samples[m1], axis=0)
                mean2 = np.mean(mode_samples[m2], axis=0)
                distance = np.linalg.norm(mean1 - mean2)
                separations.append(distance)
                results['mode_separation'][f'{m1}_vs_{m2}'] = distance
        
        # Normal vs fault separation
        if 0 in mode_samples:  # 0 = normal
            normal_mean = np.mean(mode_samples[0], axis=0)
            for fault_id in failure_modes:
                if fault_id != 0:
                    fault_mean = np.mean(mode_samples[fault_id], axis=0)
                    distance = np.linalg.norm(normal_mean - fault_mean)
                    results['normal_vs_fault_separation'][fault_id] = distance
        
        results['mean_separation'] = np.mean(separations) if separations else 0
        results['conditioning_effective'] = results['mean_separation'] > 0.3
        
        self.test_results['failure_mode_conditioning'] = results
        
        print(f"  ✓ Tested {len(failure_modes)} failure modes")
        print(f"  ✓ Mean separation: {results['mean_separation']:.4f}")
        print(f"  ✓ Effective: {results['conditioning_effective']}")
        
        return results
    
    def test_context_conditioning(
        self,
        machine_id: int,
        load_range: Tuple[float, float] = (0.2, 0.9),
        n_load_steps: int = 5,
        n_samples_per_step: int = 50
    ) -> Dict:
        """
        Test context conditioning (load percentage effect).
        
        Args:
            machine_id: Machine to test
            load_range: (min_load, max_load) range
            n_load_steps: Number of load levels to test
            n_samples_per_step: Samples per load level
            
        Returns:
            Test results dictionary
        """
        print(f"Testing Context Conditioning (Machine {machine_id})...")
        
        machine = self.machine_registry[machine_id]
        category_id = machine['category_id']
        
        load_levels = np.linspace(load_range[0], load_range[1], n_load_steps)
        
        results = {
            'machine_id': machine_id,
            'load_levels_tested': n_load_steps,
            'samples_per_level': n_samples_per_step,
            'load_effects': {},
            'monotonic_features': []
        }
        
        load_samples = {}
        
        with torch.no_grad():
            for load_pct in load_levels:
                z = torch.randn(n_samples_per_step, 128).to(self.device)
                
                category_ids = torch.tensor([category_id] * n_samples_per_step).to(self.device)
                machine_ids = torch.tensor([machine_id] * n_samples_per_step).to(self.device)
                fault_ids = torch.zeros(n_samples_per_step, dtype=torch.long).to(self.device)
                load_pct_tensor = torch.full((n_samples_per_step,), load_pct).to(self.device)
                ambient_temp = torch.full((n_samples_per_step,), 25.0).to(self.device)
                ambient_humidity = torch.full((n_samples_per_step,), 50.0).to(self.device)
                operating_hours = torch.full((n_samples_per_step,), 1000.0).to(self.device)
                
                samples = self.generator(
                    z, category_ids, machine_ids, fault_ids,
                    load_pct_tensor, ambient_temp, ambient_humidity, operating_hours
                )
                
                load_samples[load_pct] = samples.cpu().numpy()
        
        # Check for monotonic relationship (e.g., higher load → higher values)
        n_features = list(load_samples.values())[0].shape[1]
        
        for feature_idx in range(n_features):
            feature_means = [np.mean(load_samples[load][:, feature_idx]) for load in load_levels]
            
            # Check if monotonic increasing or decreasing
            diffs = np.diff(feature_means)
            is_monotonic_inc = np.all(diffs >= 0)
            is_monotonic_dec = np.all(diffs <= 0)
            
            if is_monotonic_inc or is_monotonic_dec:
                results['monotonic_features'].append({
                    'feature_idx': feature_idx,
                    'direction': 'increasing' if is_monotonic_inc else 'decreasing',
                    'values': feature_means
                })
        
        results['monotonic_feature_count'] = len(results['monotonic_features'])
        results['monotonic_rate'] = len(results['monotonic_features']) / n_features
        results['conditioning_effective'] = results['monotonic_rate'] > 0.20  # 20% features show load effect
        
        self.test_results['context_conditioning'] = results
        
        print(f"  ✓ Tested {n_load_steps} load levels")
        print(f"  ✓ Monotonic features: {results['monotonic_feature_count']}/{n_features}")
        print(f"  ✓ Effective: {results['conditioning_effective']}")
        
        return results
    
    def test_interpolation_smoothness(
        self,
        machine_id: int,
        fault_id_start: int,
        fault_id_end: int,
        n_interpolation_steps: int = 10,
        n_samples: int = 50
    ) -> Dict:
        """
        Test smoothness of interpolation between conditions.
        
        Args:
            machine_id: Machine to test
            fault_id_start: Starting failure mode
            fault_id_end: Ending failure mode
            n_interpolation_steps: Number of interpolation steps
            n_samples: Samples per step
            
        Returns:
            Test results dictionary
        """
        print(f"Testing Interpolation Smoothness (Machine {machine_id})...")
        
        machine = self.machine_registry[machine_id]
        category_id = machine['category_id']
        
        results = {
            'machine_id': machine_id,
            'interpolation_steps': n_interpolation_steps,
            'smoothness_scores': []
        }
        
        interpolation_samples = []
        
        # Fixed random seed for consistent interpolation
        torch.manual_seed(42)
        z = torch.randn(n_samples, 128).to(self.device)
        
        with torch.no_grad():
            for alpha in np.linspace(0, 1, n_interpolation_steps):
                # Interpolate between fault IDs (approximate)
                fault_id = int(fault_id_start * (1 - alpha) + fault_id_end * alpha)
                
                category_ids = torch.tensor([category_id] * n_samples).to(self.device)
                machine_ids = torch.tensor([machine_id] * n_samples).to(self.device)
                fault_ids = torch.tensor([fault_id] * n_samples).to(self.device)
                load_pct = torch.full((n_samples,), 0.5).to(self.device)
                ambient_temp = torch.full((n_samples,), 25.0).to(self.device)
                ambient_humidity = torch.full((n_samples,), 50.0).to(self.device)
                operating_hours = torch.full((n_samples,), 1000.0).to(self.device)
                
                samples = self.generator(
                    z, category_ids, machine_ids, fault_ids,
                    load_pct, ambient_temp, ambient_humidity, operating_hours
                )
                
                interpolation_samples.append(samples.cpu().numpy())
        
        # Compute smoothness (consecutive differences)
        for i in range(len(interpolation_samples) - 1):
            diff = np.linalg.norm(
                np.mean(interpolation_samples[i+1], axis=0) - 
                np.mean(interpolation_samples[i], axis=0)
            )
            results['smoothness_scores'].append(diff)
        
        results['mean_smoothness'] = np.mean(results['smoothness_scores'])
        results['smoothness_std'] = np.std(results['smoothness_scores'])
        results['is_smooth'] = results['smoothness_std'] < results['mean_smoothness'] * 0.5  # Low variance
        
        self.test_results['interpolation_smoothness'] = results
        
        print(f"  ✓ Mean smoothness: {results['mean_smoothness']:.4f}")
        print(f"  ✓ Std: {results['smoothness_std']:.4f}")
        print(f"  ✓ Smooth: {results['is_smooth']}")
        
        return results
    
    def generate_summary(self) -> Dict:
        """Generate summary of all conditioning tests."""
        summary = {
            'tests_run': len(self.test_results),
            'overall_status': 'UNKNOWN'
        }
        
        effective_count = 0
        total_count = 0
        
        for test_name, test_result in self.test_results.items():
            if 'conditioning_effective' in test_result:
                total_count += 1
                if test_result['conditioning_effective']:
                    effective_count += 1
                summary[test_name] = {
                    'effective': test_result['conditioning_effective']
                }
            elif 'is_smooth' in test_result:
                total_count += 1
                if test_result['is_smooth']:
                    effective_count += 1
                summary[test_name] = {
                    'smooth': test_result['is_smooth']
                }
        
        summary['effectiveness_rate'] = effective_count / total_count if total_count > 0 else 0
        summary['overall_status'] = 'PASS' if summary['effectiveness_rate'] >= 0.75 else 'FAIL'
        
        return summary
    
    def print_summary(self):
        """Print summary of conditioning tests."""
        summary = self.generate_summary()
        
        print("\n" + "="*70)
        print("🎯 CONDITIONING TESTS SUMMARY")
        print("="*70)
        
        print(f"\nOverall Status: {summary['overall_status']}")
        print(f"Effectiveness Rate: {summary['effectiveness_rate']:.1%}")
        print(f"Tests Run: {summary['tests_run']}")
        
        print("\n" + "="*70 + "\n")


def test_conditioning():
    """Test conditioning validation (requires trained generator)."""
    print("Testing Conditioning Validation...\n")
    print("Note: This requires a trained generator model.")
    print("Skipping actual tests (model not available in test environment).")
    print("\n✅ Conditioning tests module created successfully!")


if __name__ == '__main__':
    test_conditioning()
