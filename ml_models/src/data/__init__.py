"""
Phase 2.1.1: Data Package Initialization
Complete data pipeline with streaming, augmentation, and sequences.
"""

from .data_loader import DataLoader
from .time_series_dataset import TimeSeriesDataset, create_dataloaders
from .sequence_creator import TimeSeriesSequencer, create_all_sequences
from .augmentation import TimeSeriesAugmenter

# Streaming (optional - may not be installed)
try:
    from .mqtt_connector import MQTTConnector
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False

try:
    from .kafka_connector import KafkaConnector
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False

__all__ = [
    'DataLoader',
    'TimeSeriesDataset',
    'create_dataloaders',
    'TimeSeriesSequencer',
    'create_all_sequences',
    'TimeSeriesAugmenter',
]

if MQTT_AVAILABLE:
    __all__.append('MQTTConnector')

if KAFKA_AVAILABLE:
    __all__.append('KafkaConnector')
