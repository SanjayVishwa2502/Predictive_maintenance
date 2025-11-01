"""
Loss Functions for HC-GAN Predictive Maintenance
Phase 3.5 - Training Components

Implements:
- Adversarial losses (GAN, WGAN-GP)
- Reconstruction losses (MSE, MAE)
- Feature matching loss
- Gradient penalty for WGAN-GP
- Combined loss with weighting
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class AdversarialLoss(nn.Module):
    """
    Adversarial loss for GAN training.
    Supports multiple loss types: BCE, MSE, Hinge, WGAN
    """
    
    def __init__(self, loss_type: str = 'bce'):
        """
        Args:
            loss_type: Type of adversarial loss
                - 'bce': Binary Cross Entropy (standard GAN)
                - 'mse': Mean Squared Error (LSGAN)
                - 'hinge': Hinge loss
                - 'wgan': Wasserstein GAN loss
        """
        super().__init__()
        self.loss_type = loss_type.lower()
        
        if self.loss_type == 'bce':
            self.criterion = nn.BCEWithLogitsLoss()
        elif self.loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif self.loss_type not in ['hinge', 'wgan']:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(
        self, 
        pred: torch.Tensor, 
        target_is_real: bool
    ) -> torch.Tensor:
        """
        Compute adversarial loss.
        
        Args:
            pred: Discriminator predictions
            target_is_real: Whether target is real (True) or fake (False)
            
        Returns:
            Loss value
        """
        if self.loss_type == 'bce':
            target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
            return self.criterion(pred, target)
        
        elif self.loss_type == 'mse':
            target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
            return self.criterion(pred, target)
        
        elif self.loss_type == 'hinge':
            if target_is_real:
                # Real samples: max(0, 1 - D(x))
                return F.relu(1.0 - pred).mean()
            else:
                # Fake samples: max(0, 1 + D(G(z)))
                return F.relu(1.0 + pred).mean()
        
        elif self.loss_type == 'wgan':
            # WGAN: maximize D(x) - D(G(z))
            # For discriminator on real: -mean(D(x))
            # For discriminator on fake: mean(D(G(z)))
            # For generator: -mean(D(G(z)))
            return -pred.mean() if target_is_real else pred.mean()
        
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")


class GradientPenalty(nn.Module):
    """
    Gradient penalty for WGAN-GP training.
    Enforces Lipschitz constraint on discriminator.
    """
    
    def __init__(self, lambda_gp: float = 10.0):
        """
        Args:
            lambda_gp: Weight for gradient penalty term
        """
        super().__init__()
        self.lambda_gp = lambda_gp
    
    def forward(
        self,
        discriminator: nn.Module,
        real_samples: torch.Tensor,
        fake_samples: torch.Tensor,
        category_idx: torch.Tensor,
        machine_idx: torch.Tensor,
        failure_idx: torch.Tensor,
        severity: torch.Tensor,
        context: torch.Tensor,
        profile: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute gradient penalty.
        
        Args:
            discriminator: Discriminator model
            real_samples: Real data samples [batch, features]
            fake_samples: Generated fake samples [batch, features]
            category_idx: Category indices [batch]
            machine_idx: Machine indices [batch]
            failure_idx: Failure mode indices [batch]
            severity: Failure severity [batch]
            context: Context vector [batch, 10]
            profile: Profile baselines [batch, 20]
            
        Returns:
            Gradient penalty loss
        """
        batch_size = real_samples.size(0)
        device = real_samples.device
        
        # Random weight for interpolation
        alpha = torch.rand(batch_size, 1, device=device)
        
        # Interpolate between real and fake samples
        interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
        
        # Get discriminator output for interpolated samples
        d_interpolates = discriminator(
            interpolates, category_idx, machine_idx, failure_idx,
            severity, context, profile
        )['adversarial']
        
        # Compute gradients with respect to interpolated samples
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Flatten gradients
        gradients = gradients.view(batch_size, -1)
        
        # Compute gradient norm
        gradient_norm = gradients.norm(2, dim=1)
        
        # Gradient penalty: (||grad|| - 1)^2
        penalty = self.lambda_gp * ((gradient_norm - 1) ** 2).mean()
        
        return penalty


class ReconstructionLoss(nn.Module):
    """
    Reconstruction loss for generated time series.
    Combines multiple reconstruction metrics.
    """
    
    def __init__(
        self,
        loss_type: str = 'mse',
        use_temporal_weighting: bool = True
    ):
        """
        Args:
            loss_type: Type of reconstruction loss ('mse', 'mae', 'huber')
            use_temporal_weighting: Weight recent timesteps more heavily
        """
        super().__init__()
        self.loss_type = loss_type.lower()
        self.use_temporal_weighting = use_temporal_weighting
        
        if self.loss_type == 'mse':
            self.criterion = nn.MSELoss(reduction='none')
        elif self.loss_type == 'mae':
            self.criterion = nn.L1Loss(reduction='none')
        elif self.loss_type == 'huber':
            self.criterion = nn.SmoothL1Loss(reduction='none')
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute reconstruction loss.
        
        Args:
            pred: Generated samples [batch, features] or [batch, seq_len, features]
            target: Real samples [batch, features] or [batch, seq_len, features]
            
        Returns:
            Reconstruction loss
        """
        # Compute base loss
        loss = self.criterion(pred, target)
        
        # Only apply temporal weighting if we have a sequence dimension
        if self.use_temporal_weighting and pred.dim() == 3:
            # Weight recent timesteps more heavily (exponential decay backwards)
            seq_len = pred.size(1)
            weights = torch.linspace(0.5, 1.0, seq_len, device=pred.device)
            weights = weights.view(1, -1, 1)  # [1, seq_len, 1]
            loss = loss * weights
        
        return loss.mean()


class FeatureMatchingLoss(nn.Module):
    """
    Feature matching loss to stabilize GAN training.
    Matches statistics of intermediate discriminator features.
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(
        self,
        real_features: torch.Tensor,
        fake_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute feature matching loss.
        
        Args:
            real_features: Features from real samples [batch, feature_dim]
            fake_features: Features from fake samples [batch, feature_dim]
            
        Returns:
            Feature matching loss
        """
        # L2 distance between mean features
        return F.mse_loss(fake_features.mean(0), real_features.mean(0))


class HCGANLoss(nn.Module):
    """
    Combined loss function for HC-GAN training.
    Manages all loss components with configurable weights.
    """
    
    def __init__(
        self,
        adversarial_type: str = 'wgan',
        use_gradient_penalty: bool = True,
        lambda_gp: float = 10.0,
        lambda_recon: float = 1.0,
        lambda_fm: float = 0.1,
        reconstruction_type: str = 'mse'
    ):
        """
        Args:
            adversarial_type: Type of adversarial loss
            use_gradient_penalty: Whether to use gradient penalty (WGAN-GP)
            lambda_gp: Weight for gradient penalty
            lambda_recon: Weight for reconstruction loss
            lambda_fm: Weight for feature matching loss
            reconstruction_type: Type of reconstruction loss
        """
        super().__init__()
        
        self.adversarial_loss = AdversarialLoss(adversarial_type)
        self.gradient_penalty = GradientPenalty(lambda_gp) if use_gradient_penalty else None
        self.reconstruction_loss = ReconstructionLoss(reconstruction_type)
        self.feature_matching_loss = FeatureMatchingLoss()
        
        self.use_gradient_penalty = use_gradient_penalty
        self.lambda_recon = lambda_recon
        self.lambda_fm = lambda_fm
    
    def compute_discriminator_loss(
        self,
        discriminator: nn.Module,
        real_samples: torch.Tensor,
        fake_samples: torch.Tensor,
        category_idx: torch.Tensor,
        machine_idx: torch.Tensor,
        failure_idx: torch.Tensor,
        severity: torch.Tensor,
        context: torch.Tensor,
        profile: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute discriminator loss.
        
        Args:
            discriminator: Discriminator model
            real_samples: Real data [batch, features]
            fake_samples: Generated data [batch, features]
            category_idx, machine_idx, failure_idx, severity, context, profile: Conditioning
            
        Returns:
            Total loss and loss components dict
        """
        # Discriminator predictions
        pred_real = discriminator(
            real_samples, category_idx, machine_idx, failure_idx,
            severity, context, profile
        )['adversarial']
        
        pred_fake = discriminator(
            fake_samples.detach(), category_idx, machine_idx, failure_idx,
            severity, context, profile
        )['adversarial']
        
        # Adversarial losses
        loss_real = self.adversarial_loss(pred_real, target_is_real=True)
        loss_fake = self.adversarial_loss(pred_fake, target_is_real=False)
        loss_adv = loss_real + loss_fake
        
        # Gradient penalty (if using WGAN-GP)
        loss_gp = torch.tensor(0.0, device=real_samples.device)
        if self.use_gradient_penalty and self.gradient_penalty is not None:
            loss_gp = self.gradient_penalty(
                discriminator, real_samples, fake_samples,
                category_idx, machine_idx, failure_idx, severity, context, profile
            )
        
        # Total discriminator loss
        loss_total = loss_adv + loss_gp
        
        # Loss components for logging
        loss_dict = {
            'D/loss_total': loss_total.item(),
            'D/loss_real': loss_real.item(),
            'D/loss_fake': loss_fake.item(),
            'D/loss_gp': loss_gp.item() if self.use_gradient_penalty else 0.0,
            'D/pred_real': pred_real.mean().item(),
            'D/pred_fake': pred_fake.mean().item()
        }
        
        return loss_total, loss_dict
    
    def compute_generator_loss(
        self,
        discriminator: nn.Module,
        fake_samples: torch.Tensor,
        category_idx: torch.Tensor,
        machine_idx: torch.Tensor,
        failure_idx: torch.Tensor,
        severity: torch.Tensor,
        context: torch.Tensor,
        profile: torch.Tensor,
        real_samples: Optional[torch.Tensor] = None,
        real_features: Optional[torch.Tensor] = None,
        fake_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute generator loss.
        
        Args:
            discriminator: Discriminator model
            fake_samples: Generated data [batch, features]
            category_idx, machine_idx, failure_idx, severity, context, profile: Conditioning
            real_samples: Real data for reconstruction loss (optional)
            real_features: Real features for feature matching (optional)
            fake_features: Fake features for feature matching (optional)
            
        Returns:
            Total loss and loss components dict
        """
        # Discriminator prediction on fake samples
        pred_fake = discriminator(
            fake_samples, category_idx, machine_idx, failure_idx,
            severity, context, profile
        )['adversarial']
        
        # Adversarial loss (fool discriminator)
        loss_adv = self.adversarial_loss(pred_fake, target_is_real=True)
        
        # Reconstruction loss (if real samples provided)
        loss_recon = torch.tensor(0.0, device=fake_samples.device)
        if real_samples is not None:
            loss_recon = self.lambda_recon * self.reconstruction_loss(
                fake_samples, real_samples
            )
        
        # Feature matching loss (if features provided)
        loss_fm = torch.tensor(0.0, device=fake_samples.device)
        if real_features is not None and fake_features is not None:
            loss_fm = self.lambda_fm * self.feature_matching_loss(
                real_features, fake_features
            )
        
        # Total generator loss
        loss_total = loss_adv + loss_recon + loss_fm
        
        # Loss components for logging
        loss_dict = {
            'G/loss_total': loss_total.item(),
            'G/loss_adv': loss_adv.item(),
            'G/loss_recon': loss_recon.item(),
            'G/loss_fm': loss_fm.item(),
            'G/pred_fake': pred_fake.mean().item()
        }
        
        return loss_total, loss_dict


def test_losses():
    """Test loss functions with dummy data."""
    print("Testing HC-GAN Loss Functions...")
    
    batch_size = 4
    features = 57  # HC-GAN expects 57 features (47 sensors + 10 contextual)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create dummy data
    real_samples = torch.randn(batch_size, features, device=device)
    fake_samples = torch.randn(batch_size, features, device=device)
    
    # Test adversarial losses
    print("\n1. Testing Adversarial Losses:")
    for loss_type in ['bce', 'mse', 'hinge', 'wgan']:
        adv_loss = AdversarialLoss(loss_type).to(device)
        pred = torch.randn(batch_size, 1, device=device)
        
        loss_real = adv_loss(pred, target_is_real=True)
        loss_fake = adv_loss(pred, target_is_real=False)
        
        print(f"  {loss_type.upper():8s} - Real: {loss_real.item():.4f}, Fake: {loss_fake.item():.4f}")
    
    # Test gradient penalty
    print("\n2. Testing Gradient Penalty:")
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    from models.discriminator import HCGANDiscriminator
    from config.machine_registry import MachineRegistry
    
    num_machines = len(MachineRegistry.MACHINES)
    discriminator = HCGANDiscriminator(
        input_dim=features,
        num_machines=num_machines,
        num_categories=11,
        num_failure_modes=14
    ).to(device)
    
    gp = GradientPenalty(lambda_gp=10.0)
    
    # Create conditioning tensors
    category_idx = torch.randint(0, 11, (batch_size,), device=device)
    machine_idx = torch.randint(0, num_machines, (batch_size,), device=device)
    failure_idx = torch.randint(0, 14, (batch_size,), device=device)
    severity = torch.rand(batch_size, device=device) * 10  # 0-10 scale
    context = torch.randn(batch_size, 10, device=device)  # 10-dim context
    profile = torch.randn(batch_size, 20, device=device)  # 20-dim profile
    
    penalty = gp(
        discriminator,
        real_samples,
        fake_samples,
        category_idx, machine_idx, failure_idx, severity, context, profile
    )
    print(f"  Gradient Penalty: {penalty.item():.4f}")
    
    # Test reconstruction losses
    print("\n3. Testing Reconstruction Losses:")
    for loss_type in ['mse', 'mae', 'huber']:
        recon_loss = ReconstructionLoss(loss_type).to(device)
        loss = recon_loss(fake_samples, real_samples)
        print(f"  {loss_type.upper():8s}: {loss.item():.4f}")
    
    # Test feature matching
    print("\n4. Testing Feature Matching Loss:")
    fm_loss = FeatureMatchingLoss()
    real_feat = torch.randn(batch_size, 128, device=device)
    fake_feat = torch.randn(batch_size, 128, device=device)
    loss = fm_loss(real_feat, fake_feat)
    print(f"  Feature Matching: {loss.item():.4f}")
    
    # Test combined loss
    print("\n5. Testing Combined HC-GAN Loss:")
    hcgan_loss = HCGANLoss(
        adversarial_type='wgan',
        use_gradient_penalty=True,
        lambda_gp=10.0,
        lambda_recon=1.0,
        lambda_fm=0.1
    ).to(device)
    
    # Discriminator loss
    d_loss, d_dict = hcgan_loss.compute_discriminator_loss(
        discriminator,
        real_samples,
        fake_samples,
        category_idx, machine_idx, failure_idx, severity, context, profile
    )
    print(f"\n  Discriminator Loss: {d_loss.item():.4f}")
    for key, value in d_dict.items():
        print(f"    {key}: {value:.4f}")
    
    # Generator loss
    g_loss, g_dict = hcgan_loss.compute_generator_loss(
        discriminator,
        fake_samples,
        category_idx, machine_idx, failure_idx, severity, context, profile,
        real_samples=real_samples,
        real_features=real_feat,
        fake_features=fake_feat
    )
    print(f"\n  Generator Loss: {g_loss.item():.4f}")
    for key, value in g_dict.items():
        print(f"    {key}: {value:.4f}")
    
    print("\n✅ All loss functions working correctly!")


if __name__ == '__main__':
    test_losses()
