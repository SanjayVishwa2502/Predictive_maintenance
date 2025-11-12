"""
Phase 2.1.1: Unit Tests for Data Pipeline
Last Updated: November 12, 2025

Tests for:
- DataLoader
- TimeSeriesDataset
- Sequence Creator
- Data Augmentation
- MQTT/Kafka connectors (mocked)
"""

import unittest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import tempfile
import shutil

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.data_loader import DataLoader
from data.time_series_dataset import TimeSeriesDataset, create_dataloaders
from data.sequence_creator import TimeSeriesSequencer, create_all_sequences
from data.augmentation import TimeSeriesAugmenter


class TestDataLoader(unittest.TestCase):
    """Test DataLoader functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.loader = DataLoader()
    
    def test_initialization(self):
        """Test DataLoader initialization."""
        self.assertIsNotNone(self.loader)
        self.assertIsNotNone(self.loader.config)
    
    def test_load_metadata(self):
        """Test metadata loading."""
        metadata = self.loader.load_metadata()
        self.assertIsInstance(metadata, dict)
    
    def test_load_splits(self):
        """Test loading all data splits."""
        train_df, val_df, test_df = self.loader.load_all_splits()
        
        # Check types
        self.assertIsInstance(train_df, pd.DataFrame)
        self.assertIsInstance(val_df, pd.DataFrame)
        self.assertIsInstance(test_df, pd.DataFrame)
        
        # Check sizes
        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(val_df), 0)
        self.assertGreater(len(test_df), 0)
        
        # Check split ratios (approximately 70/15/15)
        total = len(train_df) + len(val_df) + len(test_df)
        train_ratio = len(train_df) / total
        self.assertAlmostEqual(train_ratio, 0.70, delta=0.05)
    
    def test_data_quality_validation(self):
        """Test data quality checks."""
        self.loader.load_all_splits()
        results = self.loader.validate_data_quality()
        
        # All checks should pass
        self.assertTrue(results['no_nulls'])
        self.assertTrue(results['no_infinities'])
        self.assertTrue(results['no_duplicates'])
        self.assertTrue(results['all_checks_passed'])
    
    def test_sensor_columns(self):
        """Test sensor column extraction."""
        sensors = self.loader.get_sensor_columns()
        self.assertIsInstance(sensors, list)
        self.assertGreater(len(sensors), 0)
        
        # Test specific groups
        vibration_sensors = self.loader.get_sensor_columns('vibration')
        self.assertGreater(len(vibration_sensors), 0)


class TestTimeSeriesDataset(unittest.TestCase):
    """Test PyTorch Dataset functionality."""
    
    def setUp(self):
        """Create synthetic data for testing."""
        self.n_samples = 1000
        self.n_features = 47
        
        # Create fake data
        self.df = pd.DataFrame({
            'failure_mode': np.random.choice(['normal', 'fault_A', 'fault_B'], self.n_samples),
            **{f'sensor_{i}': np.random.randn(self.n_samples) for i in range(self.n_features)}
        })
    
    def test_dataset_creation(self):
        """Test Dataset initialization."""
        dataset = TimeSeriesDataset(self.df, window_size=10, normalize=True)
        
        self.assertEqual(len(dataset), self.n_samples)
        self.assertEqual(dataset.num_sensors, self.n_features)
    
    def test_getitem(self):
        """Test getting individual samples."""
        dataset = TimeSeriesDataset(self.df, window_size=10)
        
        features, target = dataset[0]
        
        self.assertEqual(features.shape[0], self.n_features)
        self.assertIsNotNone(target)
    
    def test_normalization(self):
        """Test data normalization."""
        dataset = TimeSeriesDataset(self.df, window_size=10, normalize=True)
        
        norm_params = dataset.get_normalization_params()
        self.assertIsNotNone(norm_params['mean'])
        self.assertIsNotNone(norm_params['std'])
        
        # Check normalization (mean ≈ 0, std ≈ 1)
        features = dataset.features
        self.assertAlmostEqual(features.mean(), 0.0, delta=0.1)
        self.assertAlmostEqual(features.std(), 1.0, delta=0.1)


class TestSequenceCreator(unittest.TestCase):
    """Test time-series sequence creation."""
    
    def setUp(self):
        """Create synthetic data for testing."""
        self.n_samples = 1000
        self.n_features = 47
        
        self.df = pd.DataFrame({
            'machine_id': np.repeat(['machine_1', 'machine_2'], self.n_samples // 2),
            'failure_mode': np.random.choice(['normal', 'fault'], self.n_samples),
            **{f'sensor_{i}': np.random.randn(self.n_samples) for i in range(self.n_features)}
        })
    
    def test_sequencer_initialization(self):
        """Test Sequencer initialization."""
        sequencer = TimeSeriesSequencer(window_size=100, stride=50)
        
        self.assertEqual(sequencer.window_size, 100)
        self.assertEqual(sequencer.stride, 50)
    
    def test_sequence_creation(self):
        """Test creating sequences."""
        sequencer = TimeSeriesSequencer(window_size=10, stride=5)
        
        sequences, targets, metadata = sequencer.create_sequences(self.df)
        
        # Check shapes
        self.assertEqual(sequences.shape[1], 10)  # window_size
        self.assertEqual(sequences.shape[2], self.n_features)
        self.assertEqual(len(targets), len(sequences))
        self.assertEqual(len(metadata), len(sequences))
    
    def test_sliding_window(self):
        """Test sliding window correctness."""
        # Create simple sequence: [0, 1, 2, ..., 9]
        simple_df = pd.DataFrame({
            'machine_id': ['m1'] * 20,
            'failure_mode': ['normal'] * 20,
            'sensor_0': list(range(20))
        })
        
        sequencer = TimeSeriesSequencer(window_size=5, stride=2)
        sequences, _, _ = sequencer.create_sequences(simple_df)
        
        # First sequence should be [0,1,2,3,4]
        np.testing.assert_array_equal(sequences[0, :, 0], [0, 1, 2, 3, 4])
        
        # Second sequence (stride=2) should be [2,3,4,5,6]
        np.testing.assert_array_equal(sequences[1, :, 0], [2, 3, 4, 5, 6])


class TestDataAugmentation(unittest.TestCase):
    """Test data augmentation techniques."""
    
    def setUp(self):
        """Create synthetic signals for testing."""
        self.augmenter = TimeSeriesAugmenter(seed=42)
        
        # Create simple sine wave
        t = np.linspace(0, 1, 100)
        self.signal = np.sin(2 * np.pi * 5 * t)[:, np.newaxis]
    
    def test_jitter(self):
        """Test jittering augmentation."""
        augmented = self.augmenter.jitter(self.signal, sigma=0.1)
        
        # Shape should be preserved
        self.assertEqual(augmented.shape, self.signal.shape)
        
        # Signal should be different but similar
        self.assertFalse(np.array_equal(augmented, self.signal))
        correlation = np.corrcoef(augmented.flatten(), self.signal.flatten())[0, 1]
        self.assertGreater(correlation, 0.9)  # High correlation
    
    def test_scaling(self):
        """Test scaling augmentation."""
        augmented = self.augmenter.scaling(self.signal, sigma=0.2)
        
        # Shape preserved
        self.assertEqual(augmented.shape, self.signal.shape)
        
        # Scaling should change magnitude
        self.assertNotAlmostEqual(
            np.abs(augmented).mean(),
            np.abs(self.signal).mean(),
            delta=0.01
        )
    
    def test_permutation(self):
        """Test permutation augmentation."""
        augmented = self.augmenter.permutation(self.signal, n_segments=5)
        
        # Shape preserved
        self.assertEqual(augmented.shape, self.signal.shape)
        
        # Values should be rearranged
        self.assertFalse(np.array_equal(augmented, self.signal))
    
    def test_augment_batch(self):
        """Test batch augmentation."""
        batch = np.random.randn(10, 100, 3)
        augmented, indices = self.augmenter.augment_batch(
            batch,
            augmentation_factor=2,
            methods=['jitter']
        )
        
        # Batch size should double
        self.assertEqual(augmented.shape[0], batch.shape[0] * 2)
        
        # Original batch should be included
        self.assertEqual(len(np.unique(indices)), batch.shape[0])


class TestMQTTConnector(unittest.TestCase):
    """Test MQTT connector (mocked)."""
    
    def test_initialization(self):
        """Test MQTT connector initialization."""
        try:
            from data.mqtt_connector import MQTTConnector, MQTT_AVAILABLE
            
            if MQTT_AVAILABLE:
                connector = MQTTConnector(broker_host="localhost")
                self.assertIsNotNone(connector)
                self.assertEqual(connector.broker_host, "localhost")
                self.assertFalse(connector.stats['connected'])
        except ImportError:
            self.skipTest("paho-mqtt not installed")


class TestKafkaConnector(unittest.TestCase):
    """Test Kafka connector (mocked)."""
    
    def test_initialization(self):
        """Test Kafka connector initialization."""
        try:
            from data.kafka_connector import KafkaConnector, KAFKA_AVAILABLE
            
            if KAFKA_AVAILABLE:
                connector = KafkaConnector(bootstrap_servers=['localhost:9092'])
                self.assertIsNotNone(connector)
                self.assertEqual(connector.group_id, "predictive_maintenance")
        except ImportError:
            self.skipTest("kafka-python not installed")


def run_tests():
    """Run all tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDataLoader))
    suite.addTests(loader.loadTestsFromTestCase(TestTimeSeriesDataset))
    suite.addTests(loader.loadTestsFromTestCase(TestSequenceCreator))
    suite.addTests(loader.loadTestsFromTestCase(TestDataAugmentation))
    suite.addTests(loader.loadTestsFromTestCase(TestMQTTConnector))
    suite.addTests(loader.loadTestsFromTestCase(TestKafkaConnector))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"TEST SUMMARY")
    print(f"{'='*80}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    print(f"{'='*80}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
