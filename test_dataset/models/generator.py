"""
HC-GAN Generator Network

Implements the hierarchical conditional generator with:
- Conditional residual blocks
- Multi-head attention mechanisms
- Progressive conditioning fusion
- Multi-scale generation
- Mixed activation outputs for different feature types
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from models.embeddings import (
    CategoryEmbedding, MachineEmbedding, FailureEmbedding,
    ContextEncoder, ProfileEncoder
)
from models.conditioning import (
    ConditionalAttention, HierarchicalFusion, ConditionalBatchNorm
)


class ConditionalResBlock(nn.Module):
    """
    Residual block with conditional batch normalization.
    
    Features:
    - Conditional batch normalization (scale/shift depend on conditioning)
    - Residual connection for gradient flow
    - Optional attention mechanism
    - LeakyReLU activation
    """
    
    def __init__(self, in_dim: int, out_dim: int, conditioning_dim: int,
                 use_attention: bool = True, dropout: float = 0.2):
        super(ConditionalResBlock, self).__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_attention = use_attention
        
        # First conv layer
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.cond_bn1 = ConditionalBatchNorm(out_dim, conditioning_dim)
        self.activation1 = nn.LeakyReLU(0.2)
        self.dropout1 = nn.Dropout(dropout)
        
        # Second conv layer
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.cond_bn2 = ConditionalBatchNorm(out_dim, conditioning_dim)
        self.activation2 = nn.LeakyReLU(0.2)
        self.dropout2 = nn.Dropout(dropout)
        
        # Residual connection (if dimensions don't match, project)
        if in_dim != out_dim:
            self.residual_proj = nn.Linear(in_dim, out_dim)
        else:
            self.residual_proj = None
        
        # Optional attention
        if use_attention:
            self.attention = ConditionalAttention(out_dim, conditioning_dim, num_heads=4)
    
    def forward(self, x: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch, in_dim) input features
            conditioning: (batch, conditioning_dim) conditioning vector
        
        Returns:
            output: (batch, out_dim) residual block output
        """
        # Save residual
        residual = x
        if self.residual_proj is not None:
            residual = self.residual_proj(residual)
        
        # First layer
        out = self.fc1(x)
        out = self.cond_bn1(out, conditioning)
        out = self.activation1(out)
        out = self.dropout1(out)
        
        # Second layer
        out = self.fc2(out)
        out = self.cond_bn2(out, conditioning)
        
        # Add residual
        out = out + residual
        out = self.activation2(out)
        out = self.dropout2(out)
        
        # Optional attention
        if self.use_attention:
            out = self.attention(out, conditioning)
        
        return out


class AttentionPooling(nn.Module):
    """
    Attention-based pooling layer.
    
    Uses self-attention to aggregate features with learned importance weights.
    """
    
    def __init__(self, in_dim: int, out_dim: int):
        super(AttentionPooling, self).__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Attention scoring
        self.attention_fc = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.Tanh(),
            nn.Linear(in_dim // 2, 1)
        )
        
        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.LeakyReLU(0.2)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch, in_dim) input features
        
        Returns:
            output: (batch, out_dim) pooled features
        """
        # Compute attention weights
        attention_scores = self.attention_fc(x)  # (batch, 1)
        attention_weights = torch.sigmoid(attention_scores)  # (batch, 1)
        
        # Weighted features
        weighted = x * attention_weights  # (batch, in_dim)
        
        # Project to output dimension
        output = self.out_proj(weighted)
        
        return output


class MixedActivationOutput(nn.Module):
    """
    Output layer with different activations for different feature types.
    
    Sensor features have different physical characteristics:
    - Vibration: positive, unbounded (ReLU)
    - Temperature: positive, bounded (Sigmoid scaled)
    - Current/Voltage: positive, unbounded (ReLU)
    - Power: positive, unbounded (ReLU)
    - Acoustic: positive, bounded (Sigmoid scaled)
    - Pressure/Flow: positive, unbounded (ReLU)
    - Efficiency/PF: bounded [0,1] (Sigmoid)
    - Others: unbounded (Tanh)
    """
    
    def __init__(self, in_dim: int, out_dim: int = 57):
        super(MixedActivationOutput, self).__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Linear projection
        self.fc = nn.Linear(in_dim, out_dim)
        
        # Feature type ranges (indices)
        # Based on MachineSpecificDataPoint schema
        self.vibration_features = list(range(0, 10))  # 0-9: vibration features
        self.temperature_features = list(range(10, 18))  # 10-17: temperature features
        self.current_voltage_features = list(range(18, 27))  # 18-26: current/voltage/power
        self.speed_features = list(range(27, 30))  # 27-29: speed/torque/load
        self.acoustic_features = list(range(30, 33))  # 30-32: acoustic
        self.pressure_flow_features = list(range(33, 39))  # 33-38: pressure/flow
        self.efficiency_features = list(range(39, 43))  # 39-42: efficiency metrics
        self.other_features = list(range(43, 47))  # 43-46: other sensors
        self.contextual_features = list(range(47, 57))  # 47-56: contextual (discrete/continuous)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with mixed activations.
        
        Args:
            x: (batch, in_dim) input features
        
        Returns:
            output: (batch, 57) generated sensor readings with appropriate activations
        """
        # Linear projection
        out = self.fc(x)  # (batch, 57)
        
        # Apply different activations per feature type
        activated = torch.zeros_like(out)
        
        # Vibration: ReLU (positive, unbounded)
        for idx in self.vibration_features:
            activated[:, idx] = F.relu(out[:, idx])
        
        # Temperature: Sigmoid scaled to [0, 200] C
        for idx in self.temperature_features:
            activated[:, idx] = torch.sigmoid(out[:, idx]) * 200.0
        
        # Current/Voltage/Power: ReLU (positive, unbounded)
        for idx in self.current_voltage_features:
            activated[:, idx] = F.relu(out[:, idx])
        
        # Speed/Torque/Load: ReLU (positive)
        for idx in self.speed_features:
            activated[:, idx] = F.relu(out[:, idx])
        
        # Acoustic: Sigmoid scaled to [0, 120] dB
        for idx in self.acoustic_features:
            activated[:, idx] = torch.sigmoid(out[:, idx]) * 120.0
        
        # Pressure/Flow: ReLU (positive)
        for idx in self.pressure_flow_features:
            activated[:, idx] = F.relu(out[:, idx])
        
        # Efficiency: Sigmoid [0, 1]
        for idx in self.efficiency_features:
            activated[:, idx] = torch.sigmoid(out[:, idx])
        
        # Other sensors: Tanh (unbounded)
        for idx in self.other_features:
            activated[:, idx] = torch.tanh(out[:, idx])
        
        # Contextual: Tanh (will be denormalized later)
        for idx in self.contextual_features:
            activated[:, idx] = torch.tanh(out[:, idx])
        
        return activated


class HCGANGenerator(nn.Module):
    """
    Hierarchical Conditional GAN Generator.
    
    Architecture:
        Input: noise [128] + conditioning [142]
          ↓
        HierarchicalFusion → [512]
          ↓
        ConditionalResBlock [512→512] (category attention)
          ↓
        ConditionalResBlock [512→512] (machine attention)
          ↓
        ConditionalResBlock [512→256] (failure attention)
          ↓
        ConditionalResBlock [256→256] (context attention)
          ↓
        AttentionPooling [256→128]
          ↓
        MixedActivationOutput [128→57]
    
    Conditioning:
        - Category (16-dim)
        - Machine (64-dim)
        - Failure (32-dim)
        - Context (10-dim)
        - Profile (20-dim)
    """
    
    def __init__(self,
                 noise_dim: int = 128,
                 num_categories: int = 11,
                 num_machines: int = 21,
                 num_failure_modes: int = 14,
                 context_dim: int = 10,
                 profile_dim: int = 20,
                 output_dim: int = 57):
        super(HCGANGenerator, self).__init__()
        
        self.noise_dim = noise_dim
        self.output_dim = output_dim
        
        # Embedding layers
        self.category_embedding = CategoryEmbedding(num_categories, embedding_dim=16)
        self.machine_embedding = MachineEmbedding(num_machines, embedding_dim=64)
        self.failure_embedding = FailureEmbedding(num_failure_modes, embedding_dim=32)
        self.context_encoder = ContextEncoder(input_dim=context_dim, output_dim=10)
        self.profile_encoder = ProfileEncoder(input_dim=profile_dim, output_dim=20)
        
        # Hierarchical fusion
        self.hierarchical_fusion = HierarchicalFusion(
            noise_dim=128,
            category_dim=16,
            machine_dim=64,
            failure_dim=32,
            context_dim=10,
            profile_dim=20,
            hidden_dim=512
        )
        
        # Conditional residual blocks with progressive conditioning
        # Block 1: Category-conditioned
        self.res_block1 = ConditionalResBlock(
            in_dim=512, out_dim=512, conditioning_dim=16,
            use_attention=True, dropout=0.2
        )
        
        # Block 2: Machine-conditioned
        self.res_block2 = ConditionalResBlock(
            in_dim=512, out_dim=512, conditioning_dim=64,
            use_attention=True, dropout=0.2
        )
        
        # Block 3: Machine-conditioned (deeper)
        self.res_block3 = ConditionalResBlock(
            in_dim=512, out_dim=256, conditioning_dim=64,
            use_attention=True, dropout=0.2
        )
        
        # Block 4: Failure-conditioned
        self.res_block4 = ConditionalResBlock(
            in_dim=256, out_dim=256, conditioning_dim=32,
            use_attention=True, dropout=0.1
        )
        
        # Block 5: Context-conditioned
        self.res_block5 = ConditionalResBlock(
            in_dim=256, out_dim=256, conditioning_dim=10,
            use_attention=True, dropout=0.1
        )
        
        # Attention pooling
        self.attention_pool = AttentionPooling(in_dim=256, out_dim=128)
        
        # Output layer with mixed activations
        self.output_layer = MixedActivationOutput(in_dim=128, out_dim=output_dim)
    
    def forward(self,
                noise: torch.Tensor,
                category_idx: torch.Tensor,
                machine_idx: torch.Tensor,
                failure_idx: torch.Tensor,
                severity: torch.Tensor,
                context: torch.Tensor,
                profile: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            noise: (batch, 128) Gaussian noise
            category_idx: (batch,) category indices [0-10]
            machine_idx: (batch,) machine indices [0-20]
            failure_idx: (batch,) failure mode indices [0-14]
            severity: (batch,) severity levels [0-10]
            context: (batch, 10) continuous context features
            profile: (batch, 20) machine-specific baselines
        
        Returns:
            generated: (batch, 57) generated sensor readings
        """
        # Embed all conditioning information
        category_emb = self.category_embedding(category_idx)  # (batch, 16)
        machine_emb = self.machine_embedding(machine_idx)  # (batch, 64)
        failure_emb = self.failure_embedding(failure_idx, severity)  # (batch, 32)
        context_enc = self.context_encoder(context)  # (batch, 10)
        profile_enc = self.profile_encoder(profile)  # (batch, 20)
        
        # Hierarchical fusion
        h = self.hierarchical_fusion(
            noise, category_emb, machine_emb, failure_emb, context_enc, profile_enc
        )  # (batch, 512)
        
        # Progressive conditional generation
        # Level 1: Category conditioning
        h = self.res_block1(h, category_emb)  # (batch, 512)
        
        # Level 2: Machine conditioning
        h = self.res_block2(h, machine_emb)  # (batch, 512)
        
        # Level 3: Machine conditioning (deeper)
        h = self.res_block3(h, machine_emb)  # (batch, 256)
        
        # Level 4: Failure conditioning
        h = self.res_block4(h, failure_emb)  # (batch, 256)
        
        # Level 5: Context conditioning
        h = self.res_block5(h, context_enc)  # (batch, 256)
        
        # Attention pooling
        h = self.attention_pool(h)  # (batch, 128)
        
        # Generate output with mixed activations
        generated = self.output_layer(h)  # (batch, 57)
        
        return generated
    
    def generate_samples(self,
                        n_samples: int,
                        category_idx: int,
                        machine_idx: int,
                        failure_idx: int = 0,
                        severity: float = 0.0,
                        context: Optional[torch.Tensor] = None,
                        profile: Optional[torch.Tensor] = None,
                        device: str = 'cpu') -> torch.Tensor:
        """
        Generate synthetic samples with specified conditions.
        
        Args:
            n_samples: Number of samples to generate
            category_idx: Category index
            machine_idx: Machine index
            failure_idx: Failure mode index (0 = normal)
            severity: Failure severity [0-10]
            context: Optional context features (batch, 10)
            profile: Optional profile baselines (batch, 20)
            device: Device to generate on
        
        Returns:
            samples: (n_samples, 57) generated samples
        """
        self.eval()
        with torch.no_grad():
            # Generate random noise
            noise = torch.randn(n_samples, self.noise_dim, device=device)
            
            # Create condition tensors
            category_tensor = torch.full((n_samples,), category_idx, dtype=torch.long, device=device)
            machine_tensor = torch.full((n_samples,), machine_idx, dtype=torch.long, device=device)
            failure_tensor = torch.full((n_samples,), failure_idx, dtype=torch.long, device=device)
            severity_tensor = torch.full((n_samples,), severity, dtype=torch.float32, device=device)
            
            # Default context if not provided
            if context is None:
                context = torch.randn(n_samples, 10, device=device) * 0.5 + 0.5
            
            # Default profile if not provided
            if profile is None:
                profile = torch.randn(n_samples, 20, device=device) * 0.5 + 0.5
            
            # Generate
            samples = self.forward(
                noise, category_tensor, machine_tensor,
                failure_tensor, severity_tensor, context, profile
            )
            
        return samples


# ============================================
# Testing and Demonstration
# ============================================

if __name__ == "__main__":
    print("=" * 80)
    print("TESTING HC-GAN GENERATOR")
    print("=" * 80)
    
    torch.manual_seed(42)
    
    # Test ConditionalResBlock
    print("\n1️⃣  Conditional Residual Block")
    print("-" * 80)
    res_block = ConditionalResBlock(
        in_dim=512, out_dim=512, conditioning_dim=64,
        use_attention=True, dropout=0.2
    )
    
    x = torch.randn(8, 512)
    conditioning = torch.randn(8, 64)
    output = res_block(x, conditioning)
    
    print(f"Input:        {x.shape}")
    print(f"Conditioning: {conditioning.shape}")
    print(f"Output:       {output.shape}")
    print(f"✅ Residual block working")
    
    # Test AttentionPooling
    print("\n2️⃣  Attention Pooling")
    print("-" * 80)
    attn_pool = AttentionPooling(in_dim=256, out_dim=128)
    
    x = torch.randn(8, 256)
    output = attn_pool(x)
    
    print(f"Input:  {x.shape}")
    print(f"Output: {output.shape}")
    print(f"✅ Attention pooling working")
    
    # Test MixedActivationOutput
    print("\n3️⃣  Mixed Activation Output")
    print("-" * 80)
    mixed_out = MixedActivationOutput(in_dim=128, out_dim=57)
    
    x = torch.randn(8, 128)
    output = mixed_out(x)
    
    print(f"Input:  {x.shape}")
    print(f"Output: {output.shape}")
    print(f"Sample output (first 10 features):")
    print(f"  {output[0, :10].detach().numpy()}")
    print(f"✅ Mixed activation output working")
    
    # Test complete HCGANGenerator
    print("\n4️⃣  Complete HC-GAN Generator")
    print("-" * 80)
    generator = HCGANGenerator(
        noise_dim=128,
        num_categories=11,
        num_machines=21,
        num_failure_modes=14,
        context_dim=10,
        profile_dim=20,
        output_dim=57
    )
    
    batch_size = 8
    
    # Create inputs
    noise = torch.randn(batch_size, 128)
    category_idx = torch.randint(0, 11, (batch_size,))
    machine_idx = torch.randint(0, 21, (batch_size,))
    failure_idx = torch.randint(0, 15, (batch_size,))
    severity = torch.rand(batch_size) * 10
    context = torch.rand(batch_size, 10)
    profile = torch.rand(batch_size, 20)
    
    # Forward pass
    generated = generator(
        noise, category_idx, machine_idx,
        failure_idx, severity, context, profile
    )
    
    print(f"Noise:      {noise.shape}")
    print(f"Category:   {category_idx.shape}")
    print(f"Machine:    {machine_idx.shape}")
    print(f"Failure:    {failure_idx.shape}")
    print(f"Severity:   {severity.shape}")
    print(f"Context:    {context.shape}")
    print(f"Profile:    {profile.shape}")
    print(f"Generated:  {generated.shape}")
    print(f"\nSample generated data (first 10 features):")
    print(f"  {generated[0, :10].detach().numpy()}")
    print(f"✅ Generator forward pass working")
    
    # Test generate_samples method
    print("\n5️⃣  Generate Samples Method")
    print("-" * 80)
    samples = generator.generate_samples(
        n_samples=100,
        category_idx=0,  # motor
        machine_idx=0,   # motor_siemens_5kw
        failure_idx=1,   # bearing_outer_race
        severity=5.0,
        device='cpu'
    )
    
    print(f"Generated samples: {samples.shape}")
    print(f"Sample statistics:")
    print(f"  Mean: {samples.mean().item():.4f}")
    print(f"  Std:  {samples.std().item():.4f}")
    print(f"  Min:  {samples.min().item():.4f}")
    print(f"  Max:  {samples.max().item():.4f}")
    print(f"✅ Batch generation working")
    
    # Parameter count
    print("\n📊 Generator Parameter Count")
    print("-" * 80)
    total_params = sum(p.numel() for p in generator.parameters())
    trainable_params = sum(p.numel() for p in generator.parameters() if p.requires_grad)
    
    print(f"Total parameters:      {total_params:>12,d}")
    print(f"Trainable parameters:  {trainable_params:>12,d}")
    print(f"Estimated size (fp32): {total_params * 4 / (1024**2):>10.2f} MB")
    
    # Detailed breakdown
    print("\n📋 Layer-wise Parameter Count")
    print("-" * 80)
    for name, module in generator.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"{name:30s}: {params:>10,d} parameters")
    
    print("\n" + "=" * 80)
    print("✅ ALL GENERATOR TESTS PASSED!")
    print("=" * 80)
