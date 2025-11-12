"""
Phase 2.1.1: MQTT Streaming Integration
Last Updated: November 12, 2025

Real-time sensor data ingestion via MQTT.
Supports both single messages and batch processing.
"""

import json
import time
from typing import Callable, Optional, Dict, Any
from datetime import datetime
import threading
import queue

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    print("WARNING: paho-mqtt not installed. Run: pip install paho-mqtt")


class MQTTConnector:
    """
    MQTT client for real-time sensor data streaming.
    
    Subscribes to sensor topics and processes incoming data.
    """
    
    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        client_id: str = "predictive_maintenance",
        username: Optional[str] = None,
        password: Optional[str] = None
    ):
        """
        Initialize MQTT connector.
        
        Args:
            broker_host: MQTT broker hostname
            broker_port: MQTT broker port
            client_id: Client identifier
            username: Optional username
            password: Optional password
        """
        if not MQTT_AVAILABLE:
            raise ImportError("paho-mqtt required. Install: pip install paho-mqtt")
        
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.client_id = client_id
        
        # Create MQTT client
        self.client = mqtt.Client(client_id=client_id)
        
        # Set authentication if provided
        if username and password:
            self.client.username_pw_set(username, password)
        
        # Setup callbacks
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect
        
        # Message queue for buffering
        self.message_queue = queue.Queue(maxsize=10000)
        
        # Statistics
        self.stats = {
            'messages_received': 0,
            'messages_processed': 0,
            'errors': 0,
            'connected': False
        }
        
        # Custom message handler
        self.message_handler: Optional[Callable] = None
        
        print(f"✅ MQTTConnector initialized:")
        print(f"   Broker: {broker_host}:{broker_port}")
        print(f"   Client ID: {client_id}")
    
    def _on_connect(self, client, userdata, flags, rc):
        """Callback when connected to broker."""
        if rc == 0:
            self.stats['connected'] = True
            print(f"✅ Connected to MQTT broker: {self.broker_host}:{self.broker_port}")
        else:
            print(f"❌ Connection failed with code: {rc}")
            self.stats['connected'] = False
    
    def _on_message(self, client, userdata, msg):
        """Callback when message received."""
        try:
            # Parse message
            payload = json.loads(msg.payload.decode())
            
            # Add metadata
            message_data = {
                'topic': msg.topic,
                'timestamp': datetime.now().isoformat(),
                'qos': msg.qos,
                'payload': payload
            }
            
            # Add to queue
            self.message_queue.put(message_data)
            self.stats['messages_received'] += 1
            
            # Call custom handler if provided
            if self.message_handler:
                self.message_handler(message_data)
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON decode error: {e}")
            self.stats['errors'] += 1
        except Exception as e:
            print(f"❌ Error processing message: {e}")
            self.stats['errors'] += 1
    
    def _on_disconnect(self, client, userdata, rc):
        """Callback when disconnected from broker."""
        self.stats['connected'] = False
        if rc != 0:
            print(f"⚠️  Unexpected disconnection. Code: {rc}")
    
    def connect(self):
        """Connect to MQTT broker."""
        try:
            self.client.connect(self.broker_host, self.broker_port, keepalive=60)
            self.client.loop_start()
            print(f"🔄 Connecting to MQTT broker...")
            time.sleep(1)  # Wait for connection
        except Exception as e:
            print(f"❌ Connection error: {e}")
            raise
    
    def disconnect(self):
        """Disconnect from MQTT broker."""
        self.client.loop_stop()
        self.client.disconnect()
        print(f"👋 Disconnected from MQTT broker")
    
    def subscribe(self, topic: str, qos: int = 0):
        """
        Subscribe to topic.
        
        Args:
            topic: MQTT topic (supports wildcards: #, +)
            qos: Quality of Service (0, 1, or 2)
        """
        self.client.subscribe(topic, qos=qos)
        print(f"📡 Subscribed to: {topic} (QoS {qos})")
    
    def publish(self, topic: str, payload: Dict[str, Any], qos: int = 0):
        """
        Publish message to topic.
        
        Args:
            topic: MQTT topic
            payload: Message payload (dict)
            qos: Quality of Service
        """
        message = json.dumps(payload)
        result = self.client.publish(topic, message, qos=qos)
        
        if result.rc == mqtt.MQTT_ERR_SUCCESS:
            print(f"✅ Published to {topic}")
        else:
            print(f"❌ Publish failed with code: {result.rc}")
    
    def set_message_handler(self, handler: Callable):
        """
        Set custom message handler.
        
        Args:
            handler: Function to call for each message
                     Signature: handler(message_data: dict)
        """
        self.message_handler = handler
        print(f"✅ Custom message handler set")
    
    def get_batch(self, batch_size: int = 32, timeout: float = 1.0) -> list:
        """
        Get batch of messages from queue.
        
        Args:
            batch_size: Number of messages to retrieve
            timeout: Timeout for each message
        
        Returns:
            List of messages
        """
        batch = []
        
        for _ in range(batch_size):
            try:
                message = self.message_queue.get(timeout=timeout)
                batch.append(message)
                self.stats['messages_processed'] += 1
            except queue.Empty:
                break
        
        return batch
    
    def get_stats(self) -> Dict[str, Any]:
        """Get connector statistics."""
        self.stats['queue_size'] = self.message_queue.qsize()
        return self.stats.copy()
    
    def print_stats(self):
        """Print statistics."""
        stats = self.get_stats()
        print(f"\n📊 MQTT Connector Statistics:")
        print(f"   Connected: {stats['connected']}")
        print(f"   Messages received: {stats['messages_received']:,}")
        print(f"   Messages processed: {stats['messages_processed']:,}")
        print(f"   Queue size: {stats['queue_size']:,}")
        print(f"   Errors: {stats['errors']}")


def demo_mqtt():
    """Demonstrate MQTT connectivity."""
    
    def message_handler(message):
        """Custom handler to print messages."""
        print(f"📨 Received: {message['topic']} - {message['payload']}")
    
    # Create connector
    connector = MQTTConnector(
        broker_host="test.mosquitto.org",  # Public test broker
        client_id="demo_client"
    )
    
    # Set handler
    connector.set_message_handler(message_handler)
    
    # Connect
    connector.connect()
    
    # Subscribe to test topic
    connector.subscribe("sensors/test/#")
    
    # Publish test message
    connector.publish("sensors/test/machine1", {
        "machine_id": "MOTOR_001",
        "vibration": 1.5,
        "temperature": 55.3,
        "timestamp": datetime.now().isoformat()
    })
    
    # Keep alive for a bit
    print("\n🔄 Listening for messages (10 seconds)...")
    time.sleep(10)
    
    # Print statistics
    connector.print_stats()
    
    # Disconnect
    connector.disconnect()


if __name__ == "__main__":
    if MQTT_AVAILABLE:
        demo_mqtt()
    else:
        print("Install paho-mqtt to run demo: pip install paho-mqtt")
