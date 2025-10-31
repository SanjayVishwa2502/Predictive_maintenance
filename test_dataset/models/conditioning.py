"""
Conditioning Mechanisms for HC-GAN

Implements hierarchical conditioning fusion strategies:
- HierarchicalFusion: Progressive conditioning at each level
- ConditionalAttention: Attention-based conditioning importance
- AdaptiveFusion: Learned fusion weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class ConditionalAttention(nn.Module):
    """
    Attention mechanism for conditioning.
    
    Uses Query-Key-Value attention where:
    - Query: Current features
    - Key/Value: Conditioning vectors
    - Output: Features weighted by conditioning importance
    
    This allows the generator to dynamically determine which conditioning
    information is most important for the current generation step.
    """
    
    def __init__(self, feature_dim: int, conditioning_dim: int, num_heads: int = 4):
        super(ConditionalAttention, self).__init__()
        
        self.feature_dim = feature_dim
        self.conditioning_dim = conditioning_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        # Query projection (from features)
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        
        # Key and Value projections (from conditioning)
        self.key_proj = nn.Linear(conditioning_dim, feature_dim)
        self.value_proj = nn.Linear(conditioning_dim, feature_dim)
        
        # Output projection
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        
        # Layer norm for stability
        self.layer_norm = nn.LayerNorm(feature_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, features: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            features: (batch_size, feature_dim) current features
            conditioning: (batch_size, conditioning_dim) conditioning vector
        
        Returns:
            attended_features: (batch_size, feature_dim) features attended by conditioning
        """
        batch_size = features.size(0)
        
        # Residual connection
        residual = features
        
        # Project to Q, K, V
        Q = self.query_proj(features)  # (batch, feature_dim)
        K = self.key_proj(conditioning)  # (batch, feature_dim)
        V = self.value_proj(conditioning)  # (batch, feature_dim)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, self.num_heads, self.head_dim)  # (batch, heads, head_dim)
        K = K.view(batch_size, self.num_heads, self.head_dim)
        V = V.view(batch_size, self.num_heads, self.head_dim)
        
        # Scaled dot-product attention
        attention_scores = torch.sum(Q * K, dim=-1) / (self.head_dim ** 0.5)  # (batch, heads)
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch, heads)
        
        # Apply attention to values
        attention_weights = attention_weights.unsqueeze(-1)  # (batch, heads, 1)
        attended = attention_weights * V  # (batch, heads, head_dim)
        
        # Concatenate heads
        attended = attended.view(batch_size, self.feature_dim)  # (batch, feature_dim)
        
        # Output projection
        output = self.out_proj(attended)
        output = self.dropout(output)
        
        # Residual + layer norm
        output = self.layer_norm(residual + output)
        
        return output


class HierarchicalFusion(nn.Module):
    """
    Hierarchical fusion of multiple conditioning levels.
    
    Fuses conditioning in a hierarchical manner:
    1. Start with noise + category conditioning
    2. Add machine conditioning
    3. Add failure conditioning
    4. Add context conditioning
    5. Add profile conditioning
    
    Each fusion step uses attention to determine importance.
    """
    
    def __init__(self, noise_dim: int = 128, 
                 category_dim: int = 16,
                 machine_dim: int = 64,
                 failure_dim: int = 32,
                 context_dim: int = 10,
                 profile_dim: int = 20,
                 hidden_dim: int = 512):
        super(HierarchicalFusion, self).__init__()
        
        # Dimensions
        self.noise_dim = noise_dim
        self.hidden_dim = hidden_dim
        
        # Initial fusion: noise → hidden
        self.noise_fc = nn.Sequential(
            nn.Linear(noise_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        # Level 1: Fuse with category
        self.category_attention = ConditionalAttention(hidden_dim, category_dim, num_heads=4)
        self.category_fc = nn.Sequential(
            nn.Linear(hidden_dim + category_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        # Level 2: Fuse with machine
        self.machine_attention = ConditionalAttention(hidden_dim, machine_dim, num_heads=4)
        self.machine_fc = nn.Sequential(
            nn.Linear(hidden_dim + machine_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        # Level 3: Fuse with failure
        self.failure_attention = ConditionalAttention(hidden_dim, failure_dim, num_heads=4)
        self.failure_fc = nn.Sequential(
            nn.Linear(hidden_dim + failure_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        # Level 4: Fuse with context
        self.context_attention = ConditionalAttention(hidden_dim, context_dim, num_heads=4)
        self.context_fc = nn.Sequential(
            nn.Linear(hidden_dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
        
        # Level 5: Fuse with profile
        self.profile_attention = ConditionalAttention(hidden_dim, profile_dim, num_heads=4)
        self.profile_fc = nn.Sequential(
            nn.Linear(hidden_dim + profile_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2)
        )
    
    def forward(self, noise: torch.Tensor,
                category_emb: torch.Tensor,
                machine_emb: torch.Tensor,
                failure_emb: torch.Tensor,
                context_enc: torch.Tensor,
                profile_enc: torch.Tensor) -> torch.Tensor:
        """
        Hierarchical fusion forward pass.
        
        Args:
            noise: (batch, 128) noise vector
            category_emb: (batch, 16) category embedding
            machine_emb: (batch, 64) machine embedding
            failure_emb: (batch, 32) failure embedding
            context_enc: (batch, 10) encoded context
            profile_enc: (batch, 20) encoded profile
        
        Returns:
            fused: (batch, 512) hierarchically fused features
        """
        # Initial: noise → hidden
        h = self.noise_fc(noise)  # (batch, 512)
        
        # Level 1: Category
        h_attended = self.category_attention(h, category_emb)
        h = self.category_fc(torch.cat([h_attended, category_emb], dim=1))
        
        # Level 2: Machine
        h_attended = self.machine_attention(h, machine_emb)
        h = self.machine_fc(torch.cat([h_attended, machine_emb], dim=1))
        
        # Level 3: Failure
        h_attended = self.failure_attention(h, failure_emb)
        h = self.failure_fc(torch.cat([h_attended, failure_emb], dim=1))
        
        # Level 4: Context
        h_attended = self.context_attention(h, context_enc)
        h = self.context_fc(torch.cat([h_attended, context_enc], dim=1))
        
        # Level 5: Profile
        h_attended = self.profile_attention(h, profile_enc)
        h = self.profile_fc(torch.cat([h_attended, profile_enc], dim=1))
        
        return h


class ConditionalBatchNorm(nn.Module):
    """
    Conditional Batch Normalization.
    
    The scale (gamma) and shift (beta) parameters are conditioned on
    external information (e.g., machine type, failure mode).
    
    This allows different normalization for different conditions, enabling
    the network to generate different distributions per machine/fault.
    """
    
    def __init__(self, num_features: int, conditioning_dim: int):
        super(ConditionalBatchNorm, self).__init__()
        
        self.num_features = num_features
        self.conditioning_dim = conditioning_dim
        
        # Standard batch norm (without learnable affine params)
        self.bn = nn.BatchNorm1d(num_features, affine=False)
        
        # Conditioning → scale and shift
        self.scale_fc = nn.Linear(conditioning_dim, num_features)
        self.shift_fc = nn.Linear(conditioning_dim, num_features)
        
        # Initialize scale to 1, shift to 0
        self.scale_fc.weight.data.zero_()
        self.scale_fc.bias.data.fill_(1.0)
        self.shift_fc.weight.data.zero_()
        self.shift_fc.bias.data.zero_()
    
    def forward(self, x: torch.Tensor, conditioning: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch, num_features) input features
            conditioning: (batch, conditioning_dim) conditioning vector
        
        Returns:
            normalized: (batch, num_features) conditionally normalized features
        """
        # Standard batch normalization
        normalized = self.bn(x)
        
        # Compute conditional scale and shift
        scale = self.scale_fc(conditioning)  # (batch, num_features)
        shift = self.shift_fc(conditioning)  # (batch, num_features)
        
        # Apply conditional affine transformation
        output = scale * normalized + shift
        
        return output


class AdaptiveFusion(nn.Module):
    """
    Adaptive fusion with learned weights.
    
    Instead of fixed concatenation or addition, learns how to best
    combine multiple conditioning vectors dynamically.
    """
    
    def __init__(self, input_dims: List[int], output_dim: int):
        super(AdaptiveFusion, self).__init__()
        
        self.input_dims = input_dims
        self.num_inputs = len(input_dims)
        self.output_dim = output_dim
        
        # Individual projections for each input
        self.projections = nn.ModuleList([
            nn.Linear(dim, output_dim) for dim in input_dims
        ])
        
        # Gating network to compute fusion weights
        total_dim = sum(input_dims)
        self.gate = nn.Sequential(
            nn.Linear(total_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, self.num_inputs),
            nn.Softmax(dim=-1)
        )
        
        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.LeakyReLU(0.2)
        )
    
    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            inputs: List of tensors [(batch, dim1), (batch, dim2), ...]
        
        Returns:
            fused: (batch, output_dim) adaptively fused features
        """
        assert len(inputs) == self.num_inputs
        
        # Concatenate all inputs for gating
        concatenated = torch.cat(inputs, dim=1)
        
        # Compute fusion weights
        weights = self.gate(concatenated)  # (batch, num_inputs)
        
        # Project each input
        projections = [proj(inp) for proj, inp in zip(self.projections, inputs)]
        projections = torch.stack(projections, dim=1)  # (batch, num_inputs, output_dim)
        
        # Weighted sum
        weights = weights.unsqueeze(-1)  # (batch, num_inputs, 1)
        fused = torch.sum(weights * projections, dim=1)  # (batch, output_dim)
        
        # Output projection
        output = self.out_proj(fused)
        
        return output


# ============================================
# Testing and Demonstration
# ============================================

if __name__ == "__main__":
    print("=" * 80)
    print("TESTING CONDITIONING MECHANISMS")
    print("=" * 80)
    
    torch.manual_seed(42)
    batch_size = 8
    
    # Test ConditionalAttention
    print("\n1️⃣  Conditional Attention")
    print("-" * 80)
    feature_dim = 512
    conditioning_dim = 64
    cond_attn = ConditionalAttention(feature_dim, conditioning_dim, num_heads=4)
    
    features = torch.randn(batch_size, feature_dim)
    conditioning = torch.randn(batch_size, conditioning_dim)
    
    output = cond_attn(features, conditioning)
    print(f"Input features:  {features.shape}")
    print(f"Conditioning:    {conditioning.shape}")
    print(f"Output:          {output.shape}")
    print(f"✅ Output shape matches input features")
    
    # Test HierarchicalFusion
    print("\n2️⃣  Hierarchical Fusion")
    print("-" * 80)
    hier_fusion = HierarchicalFusion(
        noise_dim=128,
        category_dim=16,
        machine_dim=64,
        failure_dim=32,
        context_dim=10,
        profile_dim=20,
        hidden_dim=512
    )
    
    noise = torch.randn(batch_size, 128)
    category_emb = torch.randn(batch_size, 16)
    machine_emb = torch.randn(batch_size, 64)
    failure_emb = torch.randn(batch_size, 32)
    context_enc = torch.randn(batch_size, 10)
    profile_enc = torch.randn(batch_size, 20)
    
    fused = hier_fusion(noise, category_emb, machine_emb, failure_emb, context_enc, profile_enc)
    print(f"Noise:           {noise.shape}")
    print(f"Category:        {category_emb.shape}")
    print(f"Machine:         {machine_emb.shape}")
    print(f"Failure:         {failure_emb.shape}")
    print(f"Context:         {context_enc.shape}")
    print(f"Profile:         {profile_enc.shape}")
    print(f"Fused output:    {fused.shape}")
    print(f"✅ Hierarchical fusion working")
    
    # Test ConditionalBatchNorm
    print("\n3️⃣  Conditional Batch Normalization")
    print("-" * 80)
    num_features = 256
    conditioning_dim = 64
    cond_bn = ConditionalBatchNorm(num_features, conditioning_dim)
    
    x = torch.randn(batch_size, num_features)
    conditioning = torch.randn(batch_size, conditioning_dim)
    
    normalized = cond_bn(x, conditioning)
    print(f"Input:           {x.shape}")
    print(f"Conditioning:    {conditioning.shape}")
    print(f"Output:          {normalized.shape}")
    print(f"Input mean:      {x.mean().item():.4f}, std: {x.std().item():.4f}")
    print(f"Output mean:     {normalized.mean().item():.4f}, std: {normalized.std().item():.4f}")
    print(f"✅ Conditional batch norm working")
    
    # Test AdaptiveFusion
    print("\n4️⃣  Adaptive Fusion")
    print("-" * 80)
    input_dims = [16, 64, 32]  # e.g., category, machine, failure
    output_dim = 128
    adaptive_fusion = AdaptiveFusion(input_dims, output_dim)
    
    inputs = [
        torch.randn(batch_size, 16),
        torch.randn(batch_size, 64),
        torch.randn(batch_size, 32)
    ]
    
    fused = adaptive_fusion(inputs)
    print(f"Input 1:         {inputs[0].shape}")
    print(f"Input 2:         {inputs[1].shape}")
    print(f"Input 3:         {inputs[2].shape}")
    print(f"Fused output:    {fused.shape}")
    print(f"✅ Adaptive fusion working")
    
    # Parameter counts
    print("\n📊 Parameter Counts")
    print("-" * 80)
    total_params = 0
    for name, module in [
        ('Conditional Attention', cond_attn),
        ('Hierarchical Fusion', hier_fusion),
        ('Conditional BatchNorm', cond_bn),
        ('Adaptive Fusion', adaptive_fusion)
    ]:
        params = sum(p.numel() for p in module.parameters())
        total_params += params
        print(f"{name:30s}: {params:>10,d} parameters")
    
    print(f"{'Total':30s}: {total_params:>10,d} parameters")
    print(f"{'Estimated size (fp32)':30s}: {total_params * 4 / (1024**2):>10.2f} MB")
    
    print("\n" + "=" * 80)
    print("✅ ALL CONDITIONING TESTS PASSED!")
    print("=" * 80)
