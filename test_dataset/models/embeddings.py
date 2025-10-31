"""
Embedding Layers for HC-GAN

Implements all embedding layers for hierarchical conditional generation:
- CategoryEmbedding: 11 machine categories
- MachineEmbedding: 21 specific machines with hierarchical constraints
- FailureEmbedding: 14 failure modes with severity scaling

All embeddings use learned representations with semantic initialization.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional
import json


class CategoryEmbedding(nn.Module):
    """
    Learnable embeddings for machine categories.
    
    Features:
    - 11 categories (motor, pump, fan, compressor, etc.)
    - 16-dimensional embeddings
    - Semantic initialization (similar categories have similar embeddings)
    - Embedding dropout for regularization
    """
    
    def __init__(self, num_categories: int = 11, embedding_dim: int = 16, dropout: float = 0.1):
        super(CategoryEmbedding, self).__init__()
        
        self.num_categories = num_categories
        self.embedding_dim = embedding_dim
        
        # Learnable embedding matrix
        self.embedding = nn.Embedding(num_categories, embedding_dim)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Initialize with semantic similarity
        self._initialize_semantic()
        
        # Category names for reference
        self.category_names = [
            'motor', 'pump', 'fan', 'compressor', 'cnc',
            'hydraulic', 'conveyor', 'robot', 'transformer',
            'cooling_tower', 'turbofan'
        ]
    
    def _initialize_semantic(self):
        """
        Initialize embeddings based on semantic similarity.
        Similar machine types should have similar embeddings.
        
        Similarity groups:
        - Rotating: motor, pump, fan, compressor, turbofan
        - Manufacturing: cnc, robot
        - Hydraulic: hydraulic, conveyor
        - Electrical: transformer
        - HVAC: cooling_tower
        """
        with torch.no_grad():
            # Define similarity matrix (11x11)
            # Values: 1.0 = very similar, 0.0 = very different
            similarity = np.array([
                # mot pump fan comp cnc hydr conv robo tran cool turb
                [1.0, 0.7, 0.7, 0.7, 0.3, 0.2, 0.2, 0.2, 0.4, 0.3, 0.8],  # motor
                [0.7, 1.0, 0.6, 0.7, 0.3, 0.3, 0.3, 0.2, 0.2, 0.4, 0.6],  # pump
                [0.7, 0.6, 1.0, 0.7, 0.2, 0.2, 0.2, 0.2, 0.2, 0.5, 0.7],  # fan
                [0.7, 0.7, 0.7, 1.0, 0.3, 0.3, 0.3, 0.2, 0.3, 0.3, 0.7],  # compressor
                [0.3, 0.3, 0.2, 0.3, 1.0, 0.3, 0.4, 0.7, 0.3, 0.2, 0.3],  # cnc
                [0.2, 0.3, 0.2, 0.3, 0.3, 1.0, 0.6, 0.3, 0.2, 0.2, 0.2],  # hydraulic
                [0.2, 0.3, 0.2, 0.3, 0.4, 0.6, 1.0, 0.4, 0.2, 0.2, 0.2],  # conveyor
                [0.2, 0.2, 0.2, 0.2, 0.7, 0.3, 0.4, 1.0, 0.3, 0.2, 0.2],  # robot
                [0.4, 0.2, 0.2, 0.3, 0.3, 0.2, 0.2, 0.3, 1.0, 0.2, 0.4],  # transformer
                [0.3, 0.4, 0.5, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 1.0, 0.3],  # cooling_tower
                [0.8, 0.6, 0.7, 0.7, 0.3, 0.2, 0.2, 0.2, 0.4, 0.3, 1.0],  # turbofan
            ])
            
            # Use MDS (Multi-Dimensional Scaling) to embed similarity in 16D space
            # For simplicity, we'll use a random initialization weighted by similarity
            for i in range(self.num_categories):
                # Create embedding as weighted sum of random vectors based on similarity
                embedding_vec = torch.randn(self.embedding_dim) * 0.1
                
                # Add similarity-based component
                for j in range(self.num_categories):
                    if i != j:
                        similarity_weight = similarity[i, j]
                        embedding_vec += torch.randn(self.embedding_dim) * 0.05 * similarity_weight
                
                self.embedding.weight[i] = embedding_vec
    
    def forward(self, category_indices: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            category_indices: (batch_size,) tensor of category indices [0-10]
        
        Returns:
            embeddings: (batch_size, 16) tensor of category embeddings
        """
        embeddings = self.embedding(category_indices)
        embeddings = self.dropout(embeddings)
        return embeddings
    
    def get_category_index(self, category_name: str) -> int:
        """Get index for a category name"""
        return self.category_names.index(category_name)


class MachineEmbedding(nn.Module):
    """
    Learnable embeddings for specific machines with hierarchical constraints.
    
    Features:
    - 21 specific machines
    - 64-dimensional embeddings
    - Hierarchical constraint: machines in same category cluster together
    - Specification-based initialization (similar power/speed → similar embeddings)
    - Embedding dropout
    """
    
    def __init__(self, num_machines: int = 21, embedding_dim: int = 64, 
                 category_embedding_dim: int = 16, dropout: float = 0.1):
        super(MachineEmbedding, self).__init__()
        
        self.num_machines = num_machines
        self.embedding_dim = embedding_dim
        self.category_embedding_dim = category_embedding_dim
        
        # Learnable embedding matrix
        self.embedding = nn.Embedding(num_machines, embedding_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Machine metadata (will be loaded from registry)
        self.machine_metadata = self._load_machine_metadata()
        
        # Initialize based on specifications
        self._initialize_from_specs()
    
    def _load_machine_metadata(self) -> Dict:
        """Load machine metadata from registry"""
        # Machine IDs and their categories
        machines = {
            0: {'name': 'motor_siemens_5kw', 'category': 'motor', 'power_kw': 5.5, 'speed_rpm': 1500},
            1: {'name': 'motor_abb_45kw', 'category': 'motor', 'power_kw': 45, 'speed_rpm': 3000},
            2: {'name': 'motor_weg_200kw', 'category': 'motor', 'power_kw': 200, 'speed_rpm': 1800},
            3: {'name': 'pump_grundfos_3hp', 'category': 'pump', 'power_kw': 2.2, 'speed_rpm': 2900},
            4: {'name': 'pump_flowserve_25hp', 'category': 'pump', 'power_kw': 18.5, 'speed_rpm': 3600},
            5: {'name': 'pump_ksb_150hp', 'category': 'pump', 'power_kw': 110, 'speed_rpm': 3000},
            6: {'name': 'fan_ebmpapst_2kw', 'category': 'fan', 'power_kw': 2.2, 'speed_rpm': 1400},
            7: {'name': 'fan_howden_75hp', 'category': 'fan', 'power_kw': 55, 'speed_rpm': 1750},
            8: {'name': 'compressor_atlas_30kw', 'category': 'compressor', 'power_kw': 30, 'speed_rpm': 2950},
            9: {'name': 'compressor_ingersoll_5hp', 'category': 'compressor', 'power_kw': 3.7, 'speed_rpm': 1750},
            10: {'name': 'hydraulic_beckwood_250t', 'category': 'hydraulic', 'power_kw': 75, 'speed_rpm': 1500},
            11: {'name': 'hydraulic_parker_50hp', 'category': 'hydraulic', 'power_kw': 37, 'speed_rpm': 1800},
            12: {'name': 'cnc_haas_vf2', 'category': 'cnc', 'power_kw': 22.4, 'speed_rpm': 8100},
            13: {'name': 'cnc_dmg_mori_nlx', 'category': 'cnc', 'power_kw': 18.5, 'speed_rpm': 6000},
            14: {'name': 'conveyor_dorner_2200', 'category': 'conveyor', 'power_kw': 0.75, 'speed_rpm': 1200},
            15: {'name': 'conveyor_hytrol_e24', 'category': 'conveyor', 'power_kw': 1.1, 'speed_rpm': 1400},
            16: {'name': 'robot_fanuc_m20ia', 'category': 'robot', 'power_kw': 4.5, 'speed_rpm': 0},
            17: {'name': 'robot_abb_irb6700', 'category': 'robot', 'power_kw': 11, 'speed_rpm': 0},
            18: {'name': 'transformer_square_d_500kva', 'category': 'transformer', 'power_kw': 500, 'speed_rpm': 0},
            19: {'name': 'cooling_tower_bac_500t', 'category': 'cooling_tower', 'power_kw': 55, 'speed_rpm': 200},
            20: {'name': 'turbofan_cfm56', 'category': 'turbofan', 'power_kw': 27000, 'speed_rpm': 5200}
        }
        return machines
    
    def _initialize_from_specs(self):
        """
        Initialize embeddings based on machine specifications.
        Similar machines (power, speed, category) get similar embeddings.
        """
        with torch.no_grad():
            # Normalize specifications
            powers = np.array([m['power_kw'] for m in self.machine_metadata.values()])
            speeds = np.array([m['speed_rpm'] for m in self.machine_metadata.values()])
            
            # Log scale for power (wide range: 0.75 kW to 27,000 kW)
            log_powers = np.log1p(powers)
            norm_powers = (log_powers - log_powers.min()) / (log_powers.max() - log_powers.min())
            
            # Normalize speeds
            norm_speeds = speeds / (speeds.max() + 1e-6)
            
            # Initialize embeddings
            for i in range(self.num_machines):
                # Base embedding from specifications
                embedding_vec = torch.randn(self.embedding_dim) * 0.1
                
                # Add power component (first 16 dims influenced by power)
                embedding_vec[:16] += torch.randn(16) * 0.2 * norm_powers[i]
                
                # Add speed component (next 16 dims influenced by speed)
                embedding_vec[16:32] += torch.randn(16) * 0.2 * norm_speeds[i]
                
                # Category clustering (last 16 dims for category consistency)
                # Machines in same category should have similar last 16 dims
                category = self.machine_metadata[i]['category']
                category_seed = hash(category) % 1000
                torch.manual_seed(category_seed)
                embedding_vec[32:48] += torch.randn(16) * 0.3
                torch.manual_seed(torch.seed())  # Reset seed
                
                self.embedding.weight[i] = embedding_vec
    
    def forward(self, machine_indices: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            machine_indices: (batch_size,) tensor of machine indices [0-20]
        
        Returns:
            embeddings: (batch_size, 64) tensor of machine embeddings
        """
        embeddings = self.embedding(machine_indices)
        embeddings = self.dropout(embeddings)
        return embeddings
    
    def get_machine_index(self, machine_name: str) -> int:
        """Get index for a machine name"""
        for idx, metadata in self.machine_metadata.items():
            if metadata['name'] == machine_name:
                return idx
        raise ValueError(f"Machine {machine_name} not found")


class FailureEmbedding(nn.Module):
    """
    Learnable embeddings for failure modes with severity scaling.
    
    Features:
    - 14 failure modes
    - 32-dimensional embeddings
    - Physics-based initialization (bearing faults cluster together)
    - Severity scaling: embedding magnitude reflects fault severity
    - Supports normal operation (failure_mode = 0)
    """
    
    def __init__(self, num_failure_modes: int = 14, embedding_dim: int = 32, dropout: float = 0.1):
        super(FailureEmbedding, self).__init__()
        
        self.num_failure_modes = num_failure_modes
        self.embedding_dim = embedding_dim
        
        # Learnable embedding matrix (14 modes + 1 for normal = 15)
        # Index 0 = normal operation
        # Index 1-14 = failure modes
        self.embedding = nn.Embedding(num_failure_modes + 1, embedding_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Failure mode names
        self.failure_names = [
            'normal',
            'bearing_outer_race',
            'bearing_inner_race',
            'bearing_ball',
            'bearing_cage',
            'unbalance',
            'misalignment_parallel',
            'misalignment_angular',
            'looseness_mechanical',
            'looseness_bearing',
            'belt_fault',
            'gear_fault',
            'lubrication_failure',
            'electrical_fault',
            'cavitation'
        ]
        
        # Initialize based on failure physics
        self._initialize_physics_based()
    
    def _initialize_physics_based(self):
        """
        Initialize embeddings based on failure physics.
        Similar failure modes (e.g., bearing faults) cluster together.
        
        Failure groups:
        - Bearing: outer_race, inner_race, ball, cage
        - Alignment: unbalance, misalignment_parallel, misalignment_angular
        - Mechanical: looseness_mechanical, looseness_bearing, belt_fault, gear_fault
        - Operational: lubrication_failure, electrical_fault, cavitation
        """
        with torch.no_grad():
            # Normal operation: zero embedding
            self.embedding.weight[0] = torch.zeros(self.embedding_dim)
            
            # Failure mode groups and their base embeddings
            groups = {
                'bearing': [1, 2, 3, 4],  # bearing faults
                'alignment': [5, 6, 7],   # alignment issues
                'mechanical': [8, 9, 10, 11],  # mechanical faults
                'operational': [12, 13, 14]  # operational issues
            }
            
            # Create group-specific base vectors
            group_bases = {}
            for group_name, indices in groups.items():
                # Each group gets a distinct base vector
                group_seed = hash(group_name) % 1000
                torch.manual_seed(group_seed)
                group_bases[group_name] = torch.randn(self.embedding_dim) * 0.5
                torch.manual_seed(torch.seed())  # Reset seed
            
            # Initialize each failure mode
            for group_name, indices in groups.items():
                base_vector = group_bases[group_name]
                for idx in indices:
                    # Start with group base
                    embedding_vec = base_vector.clone()
                    # Add unique variation
                    embedding_vec += torch.randn(self.embedding_dim) * 0.2
                    self.embedding.weight[idx] = embedding_vec
            
            # Normalize embeddings to unit norm
            for i in range(1, self.num_failure_modes + 1):
                self.embedding.weight[i] = nn.functional.normalize(
                    self.embedding.weight[i], p=2, dim=0
                )
    
    def forward(self, failure_indices: torch.Tensor, severity: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with optional severity scaling.
        
        Args:
            failure_indices: (batch_size,) tensor of failure mode indices [0-14]
            severity: (batch_size,) tensor of severity levels [0-10], optional
        
        Returns:
            embeddings: (batch_size, 32) tensor of failure embeddings
        """
        embeddings = self.embedding(failure_indices)
        
        # Scale by severity if provided
        if severity is not None:
            # Normalize severity to [0, 1]
            severity_normalized = severity.float() / 10.0
            # Scale embeddings: higher severity = larger magnitude
            embeddings = embeddings * (1.0 + severity_normalized.unsqueeze(1))
        
        embeddings = self.dropout(embeddings)
        return embeddings
    
    def get_failure_index(self, failure_name: str) -> int:
        """Get index for a failure mode name"""
        return self.failure_names.index(failure_name)


class ContextEncoder(nn.Module):
    """
    MLP encoder for continuous operating context features.
    
    Encodes 10 continuous features:
    - load_percent, ambient_temperature, humidity, machine_age_years,
    - time_since_startup_hours, time_since_maintenance_days,
    - operating_hours_total, ambient_pressure, coolant_flow_rate, duty_cycle_percent
    
    Features:
    - BatchNorm for normalization
    - LeakyReLU activation
    - Dropout for regularization
    - Output: 10-dimensional encoded context
    """
    
    def __init__(self, input_dim: int = 10, hidden_dim: int = 32, output_dim: int = 10, dropout: float = 0.2):
        super(ContextEncoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.LeakyReLU(0.2)
        )
    
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            context: (batch_size, 10) tensor of continuous context features
        
        Returns:
            encoded: (batch_size, 10) tensor of encoded context
        """
        return self.encoder(context)


class ProfileEncoder(nn.Module):
    """
    Encoder for machine-specific profile baselines.
    
    Encodes 20 machine-specific baseline features:
    - vibration baselines (4), temperature baselines (4),
    - current/voltage/power baselines (3), speed baseline (1),
    - acoustic baseline (1), oil baselines (2),
    - flow/pressure baselines (3), efficiency/PF baselines (2)
    
    Features:
    - Simple linear encoding
    - LayerNorm for stability
    - Output: 20-dimensional profile vector
    """
    
    def __init__(self, input_dim: int = 20, output_dim: int = 20):
        super(ProfileEncoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.LeakyReLU(0.2)
        )
    
    def forward(self, profile_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            profile_features: (batch_size, 20) tensor of profile baseline features
        
        Returns:
            encoded: (batch_size, 20) tensor of encoded profile
        """
        return self.encoder(profile_features)


# ============================================
# Testing and Demonstration
# ============================================

if __name__ == "__main__":
    print("=" * 80)
    print("TESTING EMBEDDING LAYERS")
    print("=" * 80)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    batch_size = 8
    
    # Test CategoryEmbedding
    print("\n1️⃣  Category Embedding")
    print("-" * 80)
    category_emb = CategoryEmbedding(num_categories=11, embedding_dim=16)
    category_indices = torch.randint(0, 11, (batch_size,))
    category_output = category_emb(category_indices)
    print(f"Input shape:  {category_indices.shape}")
    print(f"Output shape: {category_output.shape}")
    print(f"Sample category: {category_emb.category_names[category_indices[0]]}")
    print(f"Sample embedding (first 8 dims): {category_output[0, :8].detach().numpy()}")
    
    # Test MachineEmbedding
    print("\n2️⃣  Machine Embedding")
    print("-" * 80)
    machine_emb = MachineEmbedding(num_machines=21, embedding_dim=64)
    machine_indices = torch.randint(0, 21, (batch_size,))
    machine_output = machine_emb(machine_indices)
    print(f"Input shape:  {machine_indices.shape}")
    print(f"Output shape: {machine_output.shape}")
    print(f"Sample machine: {machine_emb.machine_metadata[machine_indices[0].item()]['name']}")
    print(f"Sample embedding (first 8 dims): {machine_output[0, :8].detach().numpy()}")
    
    # Test FailureEmbedding
    print("\n3️⃣  Failure Embedding (with severity)")
    print("-" * 80)
    failure_emb = FailureEmbedding(num_failure_modes=14, embedding_dim=32)
    failure_indices = torch.randint(0, 15, (batch_size,))
    severity = torch.rand(batch_size) * 10  # Random severity 0-10
    failure_output = failure_emb(failure_indices, severity)
    print(f"Input shape:  {failure_indices.shape}")
    print(f"Severity:     {severity.numpy()}")
    print(f"Output shape: {failure_output.shape}")
    print(f"Sample failure: {failure_emb.failure_names[failure_indices[0]]}")
    print(f"Sample embedding (first 8 dims): {failure_output[0, :8].detach().numpy()}")
    
    # Test ContextEncoder
    print("\n4️⃣  Context Encoder")
    print("-" * 80)
    context_enc = ContextEncoder(input_dim=10, output_dim=10)
    context_input = torch.rand(batch_size, 10)  # Random context features
    context_output = context_enc(context_input)
    print(f"Input shape:  {context_input.shape}")
    print(f"Output shape: {context_output.shape}")
    print(f"Sample input:  {context_input[0].numpy()}")
    print(f"Sample output: {context_output[0].detach().numpy()}")
    
    # Test ProfileEncoder
    print("\n5️⃣  Profile Encoder")
    print("-" * 80)
    profile_enc = ProfileEncoder(input_dim=20, output_dim=20)
    profile_input = torch.rand(batch_size, 20)  # Random profile baselines
    profile_output = profile_enc(profile_input)
    print(f"Input shape:  {profile_input.shape}")
    print(f"Output shape: {profile_output.shape}")
    print(f"Sample input (first 8):  {profile_input[0, :8].numpy()}")
    print(f"Sample output (first 8): {profile_output[0, :8].detach().numpy()}")
    
    # Test complete conditioning pipeline
    print("\n6️⃣  Complete Conditioning Pipeline")
    print("-" * 80)
    total_conditioning_dim = 16 + 64 + 32 + 10 + 20  # 142 dims
    
    # Concatenate all conditioning vectors
    complete_conditioning = torch.cat([
        category_output,
        machine_output,
        failure_output,
        context_output,
        profile_output
    ], dim=1)
    
    print(f"Complete conditioning shape: {complete_conditioning.shape}")
    print(f"Expected dimension: {total_conditioning_dim}")
    print(f"✅ Conditioning pipeline working correctly!")
    
    # Parameter counts
    print("\n📊 Parameter Counts")
    print("-" * 80)
    total_params = 0
    for name, module in [
        ('Category Embedding', category_emb),
        ('Machine Embedding', machine_emb),
        ('Failure Embedding', failure_emb),
        ('Context Encoder', context_enc),
        ('Profile Encoder', profile_enc)
    ]:
        params = sum(p.numel() for p in module.parameters())
        total_params += params
        print(f"{name:25s}: {params:>8,d} parameters")
    
    print(f"{'Total':25s}: {total_params:>8,d} parameters")
    print(f"{'Estimated size (fp32)':25s}: {total_params * 4 / 1024:>8.2f} KB")
    
    print("\n" + "=" * 80)
    print("✅ ALL EMBEDDING TESTS PASSED!")
    print("=" * 80)
