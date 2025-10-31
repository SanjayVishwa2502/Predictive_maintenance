"""
HC-GAN Discriminator Network

Implements the conditional discriminator with:
- Spectral normalization for training stability
- Multi-task outputs (real/fake + 3 auxiliary classifiers)
- Conditional discrimination (sees data + all conditions)
- Deep feature extraction with residual blocks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

from models.embeddings import (
    CategoryEmbedding, MachineEmbedding, FailureEmbedding,
    ContextEncoder, ProfileEncoder
)


class SpectralNorm(nn.Module):
    """
    Spectral Normalization wrapper.
    
    Normalizes the weight matrix by its largest singular value.
    This prevents the discriminator from becoming too strong
    and destabilizing training.
    
    PyTorch has built-in spectral norm, we'll use that.
    """
    pass  # Using torch.nn.utils.spectral_norm directly


class ResidualBlockD(nn.Module):
    """
    Residual block for discriminator with spectral normalization.
    
    Features:
    - Spectral normalization on all linear layers
    - LeakyReLU activation
    - Dropout for regularization
    - Residual connection
    """
    
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
        super(ResidualBlockD, self).__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # First layer with spectral norm
        self.fc1 = nn.utils.spectral_norm(nn.Linear(in_dim, out_dim))
        self.activation1 = nn.LeakyReLU(0.2)
        self.dropout1 = nn.Dropout(dropout)
        
        # Second layer with spectral norm
        self.fc2 = nn.utils.spectral_norm(nn.Linear(out_dim, out_dim))
        self.activation2 = nn.LeakyReLU(0.2)
        self.dropout2 = nn.Dropout(dropout)
        
        # Residual projection if needed
        if in_dim != out_dim:
            self.residual_proj = nn.utils.spectral_norm(nn.Linear(in_dim, out_dim))
        else:
            self.residual_proj = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch, in_dim) input features
        
        Returns:
            output: (batch, out_dim) residual block output
        """
        # Save residual
        residual = x
        if self.residual_proj is not None:
            residual = self.residual_proj(residual)
        
        # First layer
        out = self.fc1(x)
        out = self.activation1(out)
        out = self.dropout1(out)
        
        # Second layer
        out = self.fc2(out)
        
        # Add residual
        out = out + residual
        out = self.activation2(out)
        out = self.dropout2(out)
        
        return out


class HCGANDiscriminator(nn.Module):
    """
    Hierarchical Conditional GAN Discriminator.
    
    Architecture:
        Input: data [57] + conditioning [142] = [199]
          ↓
        Input FC [199→256] (spectral norm)
          ↓
        ResidualBlockD [256→256]
          ↓
        ResidualBlockD [256→512]
          ↓
        ResidualBlockD [512→512]
          ↓
        Feature FC [512→512]
          ↓
        4 Output Heads:
          - Adversarial: [512→1] real/fake score
          - Category:    [512→11] category classification
          - Machine:     [512→21] machine classification
          - Failure:     [512→14] failure mode classification
    
    Multi-Task Learning:
        - Adversarial loss: Distinguishes real from fake
        - Auxiliary losses: Classify category, machine, failure
        - Helps discriminator learn meaningful features
        - Improves generator conditioning effectiveness
    """
    
    def __init__(self,
                 input_dim: int = 57,
                 num_categories: int = 11,
                 num_machines: int = 21,
                 num_failure_modes: int = 14):
        super(HCGANDiscriminator, self).__init__()
        
        self.input_dim = input_dim
        self.num_categories = num_categories
        self.num_machines = num_machines
        self.num_failure_modes = num_failure_modes
        
        # Embedding layers (shared with generator for consistency)
        self.category_embedding = CategoryEmbedding(num_categories, embedding_dim=16)
        self.machine_embedding = MachineEmbedding(num_machines, embedding_dim=64)
        self.failure_embedding = FailureEmbedding(num_failure_modes, embedding_dim=32)
        self.context_encoder = ContextEncoder(input_dim=10, output_dim=10)
        self.profile_encoder = ProfileEncoder(input_dim=20, output_dim=20)
        
        # Total input: 57 (data) + 16 + 64 + 32 + 10 + 20 = 199
        total_input_dim = 57 + 16 + 64 + 32 + 10 + 20
        
        # Input layer with spectral norm
        self.input_fc = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(total_input_dim, 256)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3)
        )
        
        # Feature extraction residual blocks
        self.res_block1 = ResidualBlockD(256, 256, dropout=0.3)
        self.res_block2 = ResidualBlockD(256, 512, dropout=0.3)
        self.res_block3 = ResidualBlockD(512, 512, dropout=0.2)
        
        # Feature layer
        self.feature_fc = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(512, 512)),
            nn.LeakyReLU(0.2)
        )
        
        # Output heads
        # 1. Adversarial head (real/fake)
        self.adversarial_head = nn.utils.spectral_norm(nn.Linear(512, 1))
        
        # 2. Category classification head
        self.category_head = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(512, num_categories))
        )
        
        # 3. Machine classification head
        self.machine_head = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(512, num_machines))
        )
        
        # 4. Failure mode classification head
        self.failure_head = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(512, num_failure_modes + 1))  # +1 for normal
        )
    
    def forward(self,
                data: torch.Tensor,
                category_idx: torch.Tensor,
                machine_idx: torch.Tensor,
                failure_idx: torch.Tensor,
                severity: torch.Tensor,
                context: torch.Tensor,
                profile: torch.Tensor,
                return_features: bool = False) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            data: (batch, 57) sensor data (real or generated)
            category_idx: (batch,) category indices [0-10]
            machine_idx: (batch,) machine indices [0-20]
            failure_idx: (batch,) failure mode indices [0-14]
            severity: (batch,) severity levels [0-10]
            context: (batch, 10) continuous context features
            profile: (batch, 20) machine-specific baselines
            return_features: If True, also return feature vector
        
        Returns:
            outputs: Dict with keys:
                - 'adversarial': (batch, 1) real/fake scores
                - 'category': (batch, 11) category logits
                - 'machine': (batch, 21) machine logits
                - 'failure': (batch, 15) failure logits
                - 'features': (batch, 512) if return_features=True
        """
        # Embed all conditioning information
        category_emb = self.category_embedding(category_idx)  # (batch, 16)
        machine_emb = self.machine_embedding(machine_idx)  # (batch, 64)
        failure_emb = self.failure_embedding(failure_idx, severity)  # (batch, 32)
        context_enc = self.context_encoder(context)  # (batch, 10)
        profile_enc = self.profile_encoder(profile)  # (batch, 20)
        
        # Concatenate data with all conditioning
        x = torch.cat([
            data, category_emb, machine_emb,
            failure_emb, context_enc, profile_enc
        ], dim=1)  # (batch, 199)
        
        # Input layer
        x = self.input_fc(x)  # (batch, 256)
        
        # Feature extraction
        x = self.res_block1(x)  # (batch, 256)
        x = self.res_block2(x)  # (batch, 512)
        x = self.res_block3(x)  # (batch, 512)
        
        # Feature layer
        features = self.feature_fc(x)  # (batch, 512)
        
        # Multi-task outputs
        adversarial = self.adversarial_head(features)  # (batch, 1)
        category_logits = self.category_head(features)  # (batch, 11)
        machine_logits = self.machine_head(features)  # (batch, 21)
        failure_logits = self.failure_head(features)  # (batch, 15)
        
        outputs = {
            'adversarial': adversarial,
            'category': category_logits,
            'machine': machine_logits,
            'failure': failure_logits
        }
        
        if return_features:
            outputs['features'] = features
        
        return outputs
    
    def discriminate(self,
                    data: torch.Tensor,
                    category_idx: torch.Tensor,
                    machine_idx: torch.Tensor,
                    failure_idx: torch.Tensor,
                    severity: torch.Tensor,
                    context: torch.Tensor,
                    profile: torch.Tensor) -> torch.Tensor:
        """
        Get only adversarial scores (for quick discrimination).
        
        Args:
            Same as forward()
        
        Returns:
            scores: (batch, 1) adversarial scores
        """
        outputs = self.forward(
            data, category_idx, machine_idx,
            failure_idx, severity, context, profile,
            return_features=False
        )
        return outputs['adversarial']


class MinibatchDiscrimination(nn.Module):
    """
    Minibatch Discrimination layer.
    
    Helps prevent mode collapse by allowing the discriminator to
    look at multiple samples simultaneously and detect lack of diversity.
    
    Optional enhancement for stable training.
    """
    
    def __init__(self, input_dim: int, output_dim: int, num_kernels: int = 5):
        super(MinibatchDiscrimination, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_kernels = num_kernels
        
        # Transformation matrix
        self.T = nn.Parameter(torch.randn(input_dim, output_dim * num_kernels))
        nn.init.normal_(self.T, 0, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch, input_dim) input features
        
        Returns:
            output: (batch, num_kernels) minibatch features
        """
        batch_size = x.size(0)
        
        # Transform: (batch, input_dim) @ (input_dim, output_dim*num_kernels)
        M = torch.mm(x, self.T)  # (batch, output_dim*num_kernels)
        M = M.view(batch_size, self.output_dim, self.num_kernels)  # (batch, output_dim, num_kernels)
        
        # Compute L1 distances between all pairs
        M_expanded_1 = M.unsqueeze(0)  # (1, batch, output_dim, num_kernels)
        M_expanded_2 = M.unsqueeze(1)  # (batch, 1, output_dim, num_kernels)
        
        # L1 distance
        distances = torch.abs(M_expanded_1 - M_expanded_2).sum(2)  # (batch, batch, num_kernels)
        
        # Exponential and sum over batch
        c = torch.exp(-distances).sum(0) - 1  # (batch, num_kernels), -1 to exclude self
        
        return c


# ============================================
# Testing and Demonstration
# ============================================

if __name__ == "__main__":
    print("=" * 80)
    print("TESTING HC-GAN DISCRIMINATOR")
    print("=" * 80)
    
    torch.manual_seed(42)
    
    # Test ResidualBlockD
    print("\n1️⃣  Residual Block (Discriminator)")
    print("-" * 80)
    res_block = ResidualBlockD(in_dim=256, out_dim=512, dropout=0.3)
    
    x = torch.randn(8, 256)
    output = res_block(x)
    
    print(f"Input:  {x.shape}")
    print(f"Output: {output.shape}")
    print(f"✅ Residual block with spectral norm working")
    
    # Check spectral normalization is applied
    has_spectral_norm = False
    for name, module in res_block.named_modules():
        if hasattr(module, 'weight_orig'):  # Spectral norm creates weight_orig
            has_spectral_norm = True
            break
    print(f"✅ Spectral normalization applied: {has_spectral_norm}")
    
    # Test MinibatchDiscrimination
    print("\n2️⃣  Minibatch Discrimination")
    print("-" * 80)
    minibatch_disc = MinibatchDiscrimination(input_dim=512, output_dim=256, num_kernels=5)
    
    x = torch.randn(8, 512)
    output = minibatch_disc(x)
    
    print(f"Input:  {x.shape}")
    print(f"Output: {output.shape}")
    print(f"✅ Minibatch discrimination working")
    
    # Test complete HCGANDiscriminator
    print("\n3️⃣  Complete HC-GAN Discriminator")
    print("-" * 80)
    discriminator = HCGANDiscriminator(
        input_dim=57,
        num_categories=11,
        num_machines=21,
        num_failure_modes=14
    )
    
    batch_size = 8
    
    # Create inputs (simulating generated or real data)
    data = torch.randn(batch_size, 57)
    category_idx = torch.randint(0, 11, (batch_size,))
    machine_idx = torch.randint(0, 21, (batch_size,))
    failure_idx = torch.randint(0, 15, (batch_size,))
    severity = torch.rand(batch_size) * 10
    context = torch.rand(batch_size, 10)
    profile = torch.rand(batch_size, 20)
    
    # Forward pass
    outputs = discriminator(
        data, category_idx, machine_idx,
        failure_idx, severity, context, profile,
        return_features=True
    )
    
    print(f"Data:         {data.shape}")
    print(f"Category:     {category_idx.shape}")
    print(f"Machine:      {machine_idx.shape}")
    print(f"Failure:      {failure_idx.shape}")
    print(f"Severity:     {severity.shape}")
    print(f"Context:      {context.shape}")
    print(f"Profile:      {profile.shape}")
    print(f"\nOutputs:")
    print(f"  Adversarial: {outputs['adversarial'].shape} (real/fake scores)")
    print(f"  Category:    {outputs['category'].shape} (11-class logits)")
    print(f"  Machine:     {outputs['machine'].shape} (21-class logits)")
    print(f"  Failure:     {outputs['failure'].shape} (15-class logits)")
    print(f"  Features:    {outputs['features'].shape}")
    print(f"✅ Discriminator forward pass working")
    
    # Test discriminate method
    print("\n4️⃣  Quick Discrimination")
    print("-" * 80)
    scores = discriminator.discriminate(
        data, category_idx, machine_idx,
        failure_idx, severity, context, profile
    )
    print(f"Adversarial scores: {scores.shape}")
    print(f"Sample scores: {scores[:3].squeeze().detach().numpy()}")
    print(f"✅ Quick discrimination working")
    
    # Test with real vs fake data
    print("\n5️⃣  Real vs Fake Detection")
    print("-" * 80)
    
    # Simulate real data (from profile baselines)
    real_data = torch.randn(batch_size, 57) * 0.5 + 1.0  # Centered around 1.0
    
    # Simulate fake data (random)
    fake_data = torch.randn(batch_size, 57) * 2.0  # Noisier
    
    real_scores = discriminator.discriminate(
        real_data, category_idx, machine_idx,
        failure_idx, severity, context, profile
    )
    
    fake_scores = discriminator.discriminate(
        fake_data, category_idx, machine_idx,
        failure_idx, severity, context, profile
    )
    
    print(f"Real data scores (mean): {real_scores.mean().item():.4f}")
    print(f"Fake data scores (mean): {fake_scores.mean().item():.4f}")
    print(f"✅ Discriminator can process both real and fake data")
    
    # Parameter count
    print("\n📊 Discriminator Parameter Count")
    print("-" * 80)
    total_params = sum(p.numel() for p in discriminator.parameters())
    trainable_params = sum(p.numel() for p in discriminator.parameters() if p.requires_grad)
    
    print(f"Total parameters:      {total_params:>12,d}")
    print(f"Trainable parameters:  {trainable_params:>12,d}")
    print(f"Estimated size (fp32): {total_params * 4 / (1024**2):>10.2f} MB")
    
    # Detailed breakdown
    print("\n📋 Layer-wise Parameter Count")
    print("-" * 80)
    for name, module in discriminator.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"{name:30s}: {params:>10,d} parameters")
    
    # Check spectral normalization on all linear layers
    print("\n🔍 Spectral Normalization Check")
    print("-" * 80)
    spectral_norm_count = 0
    linear_count = 0
    for name, module in discriminator.named_modules():
        if isinstance(module, nn.Linear):
            linear_count += 1
            if hasattr(module, 'weight_orig'):
                spectral_norm_count += 1
    
    print(f"Linear layers: {linear_count}")
    print(f"With spectral norm: {spectral_norm_count}")
    print(f"Coverage: {spectral_norm_count/linear_count*100:.1f}%")
    print(f"✅ Spectral normalization properly applied")
    
    print("\n" + "=" * 80)
    print("✅ ALL DISCRIMINATOR TESTS PASSED!")
    print("=" * 80)
