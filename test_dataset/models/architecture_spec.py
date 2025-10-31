"""
HC-GAN Architecture Specification

This module defines the complete architecture specifications for the 
Hierarchical Conditional GAN (HC-GAN) including dimensions, layer configurations,
and network topology.

Architecture Overview:
    - 4-level hierarchical conditioning (category → machine → fault → context)
    - Attention-based conditioning fusion
    - Multi-task discriminator with auxiliary classification
    - Physics-aware loss functions
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple
import json


@dataclass
class EmbeddingSpec:
    """Specification for embedding layers"""
    name: str
    num_embeddings: int  # Number of unique items
    embedding_dim: int   # Dimension of each embedding
    dropout: float = 0.1
    description: str = ""


@dataclass
class LayerSpec:
    """Specification for network layers"""
    name: str
    input_dim: int
    output_dim: int
    activation: str = "leaky_relu"
    normalization: str = "batch_norm"
    dropout: float = 0.0
    use_residual: bool = False
    use_attention: bool = False


@dataclass
class NetworkSpec:
    """Complete network specification"""
    name: str
    layers: List[LayerSpec]
    total_params: int = 0


class HCGANArchitectureSpec:
    """
    Complete HC-GAN Architecture Specification
    
    Defines all architectural components including:
    - Embedding dimensions
    - Generator architecture
    - Discriminator architecture
    - Conditioning strategy
    - Training hyperparameters
    """
    
    def __init__(self):
        self.initialize_specifications()
    
    def initialize_specifications(self):
        """Initialize all architecture specifications"""
        
        # ============================================
        # EMBEDDING SPECIFICATIONS
        # ============================================
        
        self.embeddings = {
            'category': EmbeddingSpec(
                name='category_embedding',
                num_embeddings=11,  # 11 machine categories
                embedding_dim=16,
                dropout=0.1,
                description='Category-level embeddings (motor, pump, fan, etc.)'
            ),
            'machine': EmbeddingSpec(
                name='machine_embedding',
                num_embeddings=21,  # 21 specific machines
                embedding_dim=64,
                dropout=0.1,
                description='Machine-specific embeddings with hierarchical constraint'
            ),
            'failure': EmbeddingSpec(
                name='failure_embedding',
                num_embeddings=14,  # 14 failure modes
                embedding_dim=32,
                dropout=0.1,
                description='Failure mode embeddings with severity scaling'
            )
        }
        
        # ============================================
        # CONDITIONING SPECIFICATIONS
        # ============================================
        
        self.conditioning = {
            'noise_dim': 128,           # Latent noise vector
            'category_dim': 16,         # From category embedding
            'machine_dim': 64,          # From machine embedding
            'failure_dim': 32,          # From failure embedding
            'context_dim': 10,          # Encoded continuous context
            'profile_dim': 20,          # Machine-specific baselines
            'total_input_dim': 270      # Sum of all above
        }
        
        # Context features (continuous)
        self.context_features = [
            'load_percent',
            'ambient_temperature',
            'humidity',
            'machine_age_years',
            'time_since_startup_hours',
            'time_since_maintenance_days',
            'operating_hours_total',
            'ambient_pressure',
            'coolant_flow_rate',
            'duty_cycle_percent'
        ]
        
        # Profile features (machine-specific baselines)
        self.profile_features = [
            'vibration_rms_baseline',
            'vibration_x_baseline',
            'vibration_y_baseline',
            'vibration_z_baseline',
            'temperature_bearing_de_baseline',
            'temperature_bearing_nde_baseline',
            'temperature_winding_baseline',
            'temperature_casing_baseline',
            'current_baseline',
            'voltage_baseline',
            'power_baseline',
            'speed_rpm_baseline',
            'acoustic_level_baseline',
            'oil_temp_baseline',
            'oil_pressure_baseline',
            'flow_rate_baseline',
            'discharge_pressure_baseline',
            'suction_pressure_baseline',
            'efficiency_baseline',
            'power_factor_baseline'
        ]
        
        # ============================================
        # GENERATOR ARCHITECTURE
        # ============================================
        
        self.generator = NetworkSpec(
            name='HC-GAN Generator',
            layers=[
                # Input fusion layer
                LayerSpec(
                    name='input_fc',
                    input_dim=270,
                    output_dim=512,
                    activation='leaky_relu',
                    normalization='batch_norm',
                    dropout=0.2
                ),
                
                # Category-conditioned residual block
                LayerSpec(
                    name='category_res_block_1',
                    input_dim=512,
                    output_dim=512,
                    activation='leaky_relu',
                    normalization='conditional_batch_norm',
                    dropout=0.2,
                    use_residual=True,
                    use_attention=True
                ),
                
                # Machine-conditioned residual block
                LayerSpec(
                    name='machine_res_block_1',
                    input_dim=512,
                    output_dim=512,
                    activation='leaky_relu',
                    normalization='conditional_batch_norm',
                    dropout=0.2,
                    use_residual=True,
                    use_attention=True
                ),
                
                # Machine-conditioned residual block 2
                LayerSpec(
                    name='machine_res_block_2',
                    input_dim=512,
                    output_dim=256,
                    activation='leaky_relu',
                    normalization='conditional_batch_norm',
                    dropout=0.2,
                    use_residual=True,
                    use_attention=True
                ),
                
                # Failure-conditioned residual block
                LayerSpec(
                    name='failure_res_block_1',
                    input_dim=256,
                    output_dim=256,
                    activation='leaky_relu',
                    normalization='conditional_batch_norm',
                    dropout=0.1,
                    use_residual=True,
                    use_attention=True
                ),
                
                # Context-conditioned residual block
                LayerSpec(
                    name='context_res_block_1',
                    input_dim=256,
                    output_dim=256,
                    activation='leaky_relu',
                    normalization='conditional_batch_norm',
                    dropout=0.1,
                    use_residual=True,
                    use_attention=True
                ),
                
                # Attention pooling layer
                LayerSpec(
                    name='attention_pool',
                    input_dim=256,
                    output_dim=128,
                    activation='leaky_relu',
                    normalization='batch_norm',
                    use_attention=True
                ),
                
                # Output layer (57 features)
                LayerSpec(
                    name='output_fc',
                    input_dim=128,
                    output_dim=57,
                    activation='mixed',  # Different activations per feature type
                    normalization='none'
                )
            ]
        )
        
        # ============================================
        # DISCRIMINATOR ARCHITECTURE
        # ============================================
        
        self.discriminator = NetworkSpec(
            name='HC-GAN Discriminator',
            layers=[
                # Input layer (data + all conditions)
                LayerSpec(
                    name='input_fc',
                    input_dim=199,  # 57 data + 142 conditioning
                    output_dim=256,
                    activation='leaky_relu',
                    normalization='spectral',
                    dropout=0.3
                ),
                
                # Feature extraction residual block 1
                LayerSpec(
                    name='res_block_1',
                    input_dim=256,
                    output_dim=256,
                    activation='leaky_relu',
                    normalization='spectral',
                    dropout=0.3,
                    use_residual=True
                ),
                
                # Feature extraction residual block 2
                LayerSpec(
                    name='res_block_2',
                    input_dim=256,
                    output_dim=512,
                    activation='leaky_relu',
                    normalization='spectral',
                    dropout=0.3,
                    use_residual=True
                ),
                
                # Feature extraction residual block 3
                LayerSpec(
                    name='res_block_3',
                    input_dim=512,
                    output_dim=512,
                    activation='leaky_relu',
                    normalization='spectral',
                    dropout=0.2,
                    use_residual=True
                ),
                
                # Final feature vector
                LayerSpec(
                    name='feature_fc',
                    input_dim=512,
                    output_dim=512,
                    activation='leaky_relu',
                    normalization='spectral'
                )
            ]
        )
        
        # Discriminator output heads
        self.discriminator_heads = {
            'adversarial': LayerSpec(
                name='adversarial_head',
                input_dim=512,
                output_dim=1,
                activation='none',  # Wasserstein loss, no sigmoid
                normalization='none'
            ),
            'category_classifier': LayerSpec(
                name='category_head',
                input_dim=512,
                output_dim=11,
                activation='none',  # Will use CrossEntropyLoss
                normalization='none'
            ),
            'machine_classifier': LayerSpec(
                name='machine_head',
                input_dim=512,
                output_dim=21,
                activation='none',
                normalization='none'
            ),
            'failure_classifier': LayerSpec(
                name='failure_head',
                input_dim=512,
                output_dim=14,
                activation='none',
                normalization='none'
            )
        }
        
        # ============================================
        # LOSS FUNCTION SPECIFICATIONS
        # ============================================
        
        self.losses = {
            'adversarial': {
                'type': 'wasserstein',
                'gradient_penalty_lambda': 10.0,
                'description': 'Wasserstein loss with gradient penalty'
            },
            'auxiliary_category': {
                'type': 'cross_entropy',
                'weight': 1.0,
                'description': 'Category classification loss'
            },
            'auxiliary_machine': {
                'type': 'cross_entropy',
                'weight': 1.0,
                'description': 'Machine classification loss'
            },
            'auxiliary_failure': {
                'type': 'cross_entropy',
                'weight': 1.0,
                'description': 'Failure mode classification loss'
            },
            'profile_consistency': {
                'type': 'mse',
                'weight': 5.0,
                'description': 'Profile baseline consistency loss'
            },
            'physical_constraints': {
                'type': 'custom',
                'weight': 2.0,
                'components': [
                    'temperature_consistency',
                    'vibration_physics',
                    'power_balance',
                    'bearing_frequency'
                ],
                'description': 'Physics-based constraint losses'
            }
        }
        
        # ============================================
        # TRAINING SPECIFICATIONS
        # ============================================
        
        self.training = {
            'optimizer': 'adam',
            'learning_rate_g': 0.0001,
            'learning_rate_d': 0.0001,
            'beta1': 0.5,
            'beta2': 0.999,
            'batch_size': 256,
            'n_critic': 5,  # Train discriminator 5x per generator update
            'gradient_clip': 1.0,
            'max_epochs': 500,
            'progressive_stages': [
                {
                    'name': 'category_learning',
                    'epochs': [1, 50],
                    'focus': 'category embeddings',
                    'loss_weights': {
                        'adversarial': 1.0,
                        'auxiliary_category': 5.0,
                        'auxiliary_machine': 0.1,
                        'auxiliary_failure': 0.1,
                        'profile_consistency': 1.0,
                        'physical_constraints': 0.5
                    }
                },
                {
                    'name': 'machine_learning',
                    'epochs': [51, 150],
                    'focus': 'machine embeddings and baselines',
                    'loss_weights': {
                        'adversarial': 1.0,
                        'auxiliary_category': 2.0,
                        'auxiliary_machine': 5.0,
                        'auxiliary_failure': 0.5,
                        'profile_consistency': 5.0,
                        'physical_constraints': 1.0
                    }
                },
                {
                    'name': 'fault_learning',
                    'epochs': [151, 300],
                    'focus': 'failure mode conditioning',
                    'loss_weights': {
                        'adversarial': 1.0,
                        'auxiliary_category': 1.0,
                        'auxiliary_machine': 2.0,
                        'auxiliary_failure': 5.0,
                        'profile_consistency': 3.0,
                        'physical_constraints': 2.0
                    }
                },
                {
                    'name': 'full_refinement',
                    'epochs': [301, 500],
                    'focus': 'balanced training and fine-tuning',
                    'loss_weights': {
                        'adversarial': 1.0,
                        'auxiliary_category': 1.0,
                        'auxiliary_machine': 1.0,
                        'auxiliary_failure': 1.0,
                        'profile_consistency': 5.0,
                        'physical_constraints': 2.0
                    }
                }
            ]
        }
        
        # ============================================
        # OUTPUT SPECIFICATIONS
        # ============================================
        
        self.output_features = {
            'sensors': [
                # Vibration (10 features)
                'vibration_rms', 'vibration_peak', 'vibration_crest_factor',
                'vibration_x', 'vibration_y', 'vibration_z',
                'vibration_fft_bpfo', 'vibration_fft_bpfi', 'vibration_fft_bsf', 'vibration_fft_ftf',
                
                # Temperature (8 features)
                'temperature_bearing_de', 'temperature_bearing_nde',
                'temperature_winding', 'temperature_casing',
                'temperature_ambient', 'temperature_oil',
                'temperature_inlet', 'temperature_outlet',
                
                # Current/Voltage/Power (9 features)
                'current_phase_a', 'current_phase_b', 'current_phase_c',
                'voltage_phase_a', 'voltage_phase_b', 'voltage_phase_c',
                'active_power', 'reactive_power', 'power_factor',
                
                # Speed/Torque (3 features)
                'speed_rpm', 'torque', 'load_percent',
                
                # Acoustic (3 features)
                'acoustic_level', 'acoustic_fft_peak_freq', 'acoustic_rms',
                
                # Pressure/Flow (6 features)
                'oil_pressure', 'discharge_pressure', 'suction_pressure',
                'flow_rate', 'coolant_flow', 'air_flow',
                
                # Efficiency/Performance (4 features)
                'efficiency', 'slip', 'cos_phi', 'thd',
                
                # Additional sensors (4 features)
                'magnetic_flux', 'stator_current_signature',
                'oil_quality_index', 'oil_particle_count'
            ],
            'contextual': [
                'failure_mode', 'failure_severity',
                'load_condition', 'ambient_temperature',
                'humidity', 'machine_age_years',
                'operating_hours', 'maintenance_days_since',
                'time_since_startup', 'duty_cycle'
            ]
        }
        
        # Validate total feature count
        assert len(self.output_features['sensors']) == 47, "Should have 47 sensor features"
        assert len(self.output_features['contextual']) == 10, "Should have 10 contextual features"
    
    def get_generator_params_count(self) -> int:
        """Calculate approximate number of parameters in generator"""
        total = 0
        
        # Embeddings
        total += self.embeddings['category'].num_embeddings * self.embeddings['category'].embedding_dim
        total += self.embeddings['machine'].num_embeddings * self.embeddings['machine'].embedding_dim
        total += self.embeddings['failure'].num_embeddings * self.embeddings['failure'].embedding_dim
        
        # Generator layers
        for layer in self.generator.layers:
            # Weights
            total += layer.input_dim * layer.output_dim
            # Biases
            total += layer.output_dim
            # Attention (if used)
            if layer.use_attention:
                total += layer.output_dim * 3  # Q, K, V projections
        
        return total
    
    def get_discriminator_params_count(self) -> int:
        """Calculate approximate number of parameters in discriminator"""
        total = 0
        
        # Discriminator layers
        for layer in self.discriminator.layers:
            total += layer.input_dim * layer.output_dim
            total += layer.output_dim
        
        # Output heads
        for head in self.discriminator_heads.values():
            total += head.input_dim * head.output_dim
            total += head.output_dim
        
        return total
    
    def print_architecture_summary(self):
        """Print comprehensive architecture summary"""
        print("=" * 80)
        print("HC-GAN ARCHITECTURE SPECIFICATION SUMMARY")
        print("=" * 80)
        
        print("\n📊 EMBEDDINGS:")
        print("-" * 80)
        for key, emb in self.embeddings.items():
            print(f"  {emb.name:30s} | {emb.num_embeddings:3d} × {emb.embedding_dim:3d} = {emb.num_embeddings * emb.embedding_dim:6d} params")
        
        print("\n🎯 CONDITIONING:")
        print("-" * 80)
        for key, dim in self.conditioning.items():
            print(f"  {key:30s} | {dim:3d} dimensions")
        
        print("\n🔧 GENERATOR ARCHITECTURE:")
        print("-" * 80)
        for layer in self.generator.layers:
            residual = " + Residual" if layer.use_residual else ""
            attention = " + Attention" if layer.use_attention else ""
            print(f"  {layer.name:30s} | {layer.input_dim:4d} → {layer.output_dim:4d}{residual}{attention}")
        
        print("\n🔍 DISCRIMINATOR ARCHITECTURE:")
        print("-" * 80)
        for layer in self.discriminator.layers:
            residual = " + Residual" if layer.use_residual else ""
            print(f"  {layer.name:30s} | {layer.input_dim:4d} → {layer.output_dim:4d}{residual}")
        
        print("\n📤 DISCRIMINATOR HEADS:")
        print("-" * 80)
        for key, head in self.discriminator_heads.items():
            print(f"  {head.name:30s} | {head.input_dim:4d} → {head.output_dim:4d}")
        
        print("\n⚖️ LOSS FUNCTIONS:")
        print("-" * 80)
        for key, loss_spec in self.losses.items():
            weight = loss_spec.get('weight', 'N/A')
            print(f"  {key:30s} | Type: {loss_spec['type']:15s} | Weight: {weight}")
        
        print("\n🎓 TRAINING STAGES:")
        print("-" * 80)
        for stage in self.training['progressive_stages']:
            epochs = f"Epochs {stage['epochs'][0]}-{stage['epochs'][1]}"
            print(f"  {stage['name']:30s} | {epochs:20s} | Focus: {stage['focus']}")
        
        print("\n📈 MODEL SIZE:")
        print("-" * 80)
        gen_params = self.get_generator_params_count()
        disc_params = self.get_discriminator_params_count()
        total_params = gen_params + disc_params
        print(f"  Generator parameters:          {gen_params:>12,d}")
        print(f"  Discriminator parameters:      {disc_params:>12,d}")
        print(f"  Total parameters:              {total_params:>12,d}")
        print(f"  Estimated size (fp32):         {total_params * 4 / (1024**2):>10.2f} MB")
        
        print("\n" + "=" * 80)
    
    def save_to_json(self, filepath: str):
        """Save architecture specification to JSON file"""
        spec_dict = {
            'embeddings': {k: v.__dict__ for k, v in self.embeddings.items()},
            'conditioning': self.conditioning,
            'context_features': self.context_features,
            'profile_features': self.profile_features,
            'generator': {
                'name': self.generator.name,
                'layers': [layer.__dict__ for layer in self.generator.layers]
            },
            'discriminator': {
                'name': self.discriminator.name,
                'layers': [layer.__dict__ for layer in self.discriminator.layers],
                'heads': {k: v.__dict__ for k, v in self.discriminator_heads.items()}
            },
            'losses': self.losses,
            'training': self.training,
            'output_features': self.output_features,
            'model_size': {
                'generator_params': self.get_generator_params_count(),
                'discriminator_params': self.get_discriminator_params_count(),
                'total_params': self.get_generator_params_count() + self.get_discriminator_params_count()
            }
        }
        
        with open(filepath, 'w') as f:
            json.dump(spec_dict, f, indent=2)
        
        print(f"✅ Architecture specification saved to: {filepath}")


if __name__ == "__main__":
    # Create and display architecture specification
    spec = HCGANArchitectureSpec()
    spec.print_architecture_summary()
    
    # Save to JSON
    spec.save_to_json("hcgan_architecture_spec.json")
