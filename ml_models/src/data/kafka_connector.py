"""
Phase 2.1.1: Kafka Streaming Integration
Last Updated: November 12, 2025

High-throughput streaming data ingestion via Kafka.
Handles batching, buffering, and parallel processing.
"""

import json
import time
from typing import Callable, Optional, Dict, Any, List
from datetime import datetime
import threading
import queue

try:
    from kafka import KafkaConsumer, KafkaProducer
    from kafka.errors import KafkaError
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    print("WARNING: kafka-python not installed. Run: pip install kafka-python")


class KafkaConnector:
    """
    Kafka consumer for high-throughput sensor data streaming.
    
    Supports batch processing and parallel consumption.
    """
    
    def __init__(
        self,
        bootstrap_servers: List[str] = ['localhost:9092'],
        group_id: str = "predictive_maintenance",
        auto_offset_reset: str = "latest",
        enable_auto_commit: bool = True
    ):
        """
        Initialize Kafka connector.
        
        Args:
            bootstrap_servers: List of Kafka broker addresses
            group_id: Consumer group ID
            auto_offset_reset: Where to start reading ('earliest' or 'latest')
            enable_auto_commit: Whether to auto-commit offsets
        """
        if not KAFKA_AVAILABLE:
            raise ImportError("kafka-python required. Install: pip install kafka-python")
        
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        
        # Consumer configuration
        self.consumer_config = {
            'bootstrap_servers': bootstrap_servers,
            'group_id': group_id,
            'auto_offset_reset': auto_offset_reset,
            'enable_auto_commit': enable_auto_commit,
            'value_deserializer': lambda m: json.loads(m.decode('utf-8'))
        }
        
        # Producer configuration
        self.producer_config = {
            'bootstrap_servers': bootstrap_servers,
            'value_serializer': lambda m: json.dumps(m).encode('utf-8')
        }
        
        self.consumer: Optional[KafkaConsumer] = None
        self.producer: Optional[KafkaProducer] = None
        
        # Message buffer
        self.message_buffer = queue.Queue(maxsize=100000)
        
        # Statistics
        self.stats = {
            'messages_consumed': 0,
            'messages_produced': 0,
            'bytes_consumed': 0,
            'bytes_produced': 0,
            'errors': 0,
            'started_at': None
        }
        
        # Custom handler
        self.message_handler: Optional[Callable] = None
        
        print(f"✅ KafkaConnector initialized:")
        print(f"   Brokers: {', '.join(bootstrap_servers)}")
        print(f"   Group ID: {group_id}")
    
    def create_consumer(self, topics: List[str]):
        """
        Create Kafka consumer and subscribe to topics.
        
        Args:
            topics: List of topics to subscribe to
        """
        try:
            self.consumer = KafkaConsumer(**self.consumer_config)
            self.consumer.subscribe(topics)
            self.stats['started_at'] = datetime.now().isoformat()
            
            print(f"✅ Kafka consumer created")
            print(f"   Subscribed to: {', '.join(topics)}")
            
        except KafkaError as e:
            print(f"❌ Kafka consumer creation failed: {e}")
            raise
    
    def create_producer(self):
        """Create Kafka producer."""
        try:
            self.producer = KafkaProducer(**self.producer_config)
            print(f"✅ Kafka producer created")
            
        except KafkaError as e:
            print(f"❌ Kafka producer creation failed: {e}")
            raise
    
    def consume_messages(
        self,
        batch_size: int = 100,
        timeout_ms: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Consume batch of messages.
        
        Args:
            batch_size: Number of messages to consume
            timeout_ms: Timeout in milliseconds
        
        Returns:
            List of messages
        """
        if not self.consumer:
            raise RuntimeError("Consumer not created. Call create_consumer() first")
        
        messages = []
        
        try:
            # Poll for messages
            message_batch = self.consumer.poll(
                timeout_ms=timeout_ms,
                max_records=batch_size
            )
            
            for topic_partition, records in message_batch.items():
                for record in records:
                    message_data = {
                        'topic': record.topic,
                        'partition': record.partition,
                        'offset': record.offset,
                        'timestamp': datetime.fromtimestamp(record.timestamp / 1000).isoformat(),
                        'key': record.key.decode('utf-8') if record.key else None,
                        'value': record.value
                    }
                    
                    messages.append(message_data)
                    
                    # Update statistics
                    self.stats['messages_consumed'] += 1
                    self.stats['bytes_consumed'] += len(str(record.value))
                    
                    # Call custom handler if provided
                    if self.message_handler:
                        self.message_handler(message_data)
            
        except Exception as e:
            print(f"❌ Error consuming messages: {e}")
            self.stats['errors'] += 1
        
        return messages
    
    def produce_message(
        self,
        topic: str,
        value: Dict[str, Any],
        key: Optional[str] = None
    ):
        """
        Produce single message.
        
        Args:
            topic: Topic to publish to
            value: Message value (dict)
            key: Optional message key
        """
        if not self.producer:
            raise RuntimeError("Producer not created. Call create_producer() first")
        
        try:
            # Send message
            future = self.producer.send(
                topic,
                value=value,
                key=key.encode('utf-8') if key else None
            )
            
            # Wait for confirmation (synchronous)
            record_metadata = future.get(timeout=10)
            
            # Update statistics
            self.stats['messages_produced'] += 1
            self.stats['bytes_produced'] += len(str(value))
            
            print(f"✅ Produced to {record_metadata.topic} "
                  f"[{record_metadata.partition}:{record_metadata.offset}]")
            
        except KafkaError as e:
            print(f"❌ Failed to produce message: {e}")
            self.stats['errors'] += 1
    
    def produce_batch(
        self,
        topic: str,
        messages: List[Dict[str, Any]]
    ):
        """
        Produce batch of messages (asynchronous).
        
        Args:
            topic: Topic to publish to
            messages: List of message values
        """
        if not self.producer:
            raise RuntimeError("Producer not created. Call create_producer() first")
        
        try:
            for msg in messages:
                self.producer.send(topic, value=msg)
            
            # Flush to ensure all messages sent
            self.producer.flush()
            
            self.stats['messages_produced'] += len(messages)
            print(f"✅ Produced batch of {len(messages)} messages to {topic}")
            
        except KafkaError as e:
            print(f"❌ Batch production failed: {e}")
            self.stats['errors'] += 1
    
    def set_message_handler(self, handler: Callable):
        """
        Set custom message handler.
        
        Args:
            handler: Function to call for each message
                     Signature: handler(message_data: dict)
        """
        self.message_handler = handler
        print(f"✅ Custom message handler set")
    
    def start_continuous_consumption(
        self,
        batch_size: int = 100,
        interval: float = 1.0
    ):
        """
        Start continuous message consumption in background thread.
        
        Args:
            batch_size: Messages per batch
            interval: Seconds between batches
        """
        def consume_loop():
            print(f"🔄 Starting continuous consumption...")
            while True:
                messages = self.consume_messages(batch_size=batch_size)
                if messages:
                    print(f"📨 Consumed {len(messages)} messages")
                time.sleep(interval)
        
        thread = threading.Thread(target=consume_loop, daemon=True)
        thread.start()
        print(f"✅ Continuous consumption started")
    
    def close(self):
        """Close consumer and producer."""
        if self.consumer:
            self.consumer.close()
            print(f"👋 Kafka consumer closed")
        
        if self.producer:
            self.producer.close()
            print(f"👋 Kafka producer closed")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get connector statistics."""
        if self.stats['started_at']:
            elapsed = (datetime.now() - datetime.fromisoformat(self.stats['started_at'])).total_seconds()
            self.stats['elapsed_seconds'] = elapsed
            
            if elapsed > 0:
                self.stats['messages_per_second'] = self.stats['messages_consumed'] / elapsed
                self.stats['bytes_per_second'] = self.stats['bytes_consumed'] / elapsed
        
        return self.stats.copy()
    
    def print_stats(self):
        """Print statistics."""
        stats = self.get_stats()
        print(f"\n📊 Kafka Connector Statistics:")
        print(f"   Messages consumed: {stats['messages_consumed']:,}")
        print(f"   Messages produced: {stats['messages_produced']:,}")
        print(f"   Bytes consumed: {stats['bytes_consumed']:,}")
        print(f"   Bytes produced: {stats['bytes_produced']:,}")
        print(f"   Errors: {stats['errors']}")
        
        if 'messages_per_second' in stats:
            print(f"   Throughput: {stats['messages_per_second']:.2f} msg/sec")
            print(f"   Bandwidth: {stats['bytes_per_second']/1024:.2f} KB/sec")


def demo_kafka():
    """Demonstrate Kafka connectivity (requires Kafka running)."""
    
    def message_handler(message):
        """Custom handler to print messages."""
        print(f"📨 Received: {message['topic']} - {message['value']}")
    
    # Create connector
    connector = KafkaConnector(
        bootstrap_servers=['localhost:9092'],
        group_id="demo_group"
    )
    
    # Set handler
    connector.set_message_handler(message_handler)
    
    # Create consumer and producer
    try:
        connector.create_consumer(['sensors'])
        connector.create_producer()
        
        # Produce test messages
        for i in range(5):
            connector.produce_message(
                topic='sensors',
                value={
                    'machine_id': f'MOTOR_{i:03d}',
                    'vibration': 1.5 + i * 0.1,
                    'temperature': 55.0 + i,
                    'timestamp': datetime.now().isoformat()
                },
                key=f'machine_{i}'
            )
        
        # Consume messages
        print("\n🔄 Consuming messages...")
        for _ in range(3):
            messages = connector.consume_messages(batch_size=10)
            print(f"Consumed {len(messages)} messages")
            time.sleep(1)
        
        # Print statistics
        connector.print_stats()
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("Make sure Kafka is running on localhost:9092")
    
    finally:
        connector.close()


if __name__ == "__main__":
    if KAFKA_AVAILABLE:
        demo_kafka()
    else:
        print("Install kafka-python to run demo: pip install kafka-python")
