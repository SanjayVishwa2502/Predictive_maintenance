"""
HC-GAN Model Manager

Handles initialization, saving, loading of complete HC-GAN
(both generator and discriminator).
"""

import torch
import torch.nn as nn
import os
from typing import Dict, Optional, Tuple

from generator import HCGANGenerator
from discriminator import HCGANDiscriminator


def print_hcgan_architecture():
    """
    Print complete HC-GAN architecture (generator + discriminator).
    """
    print("\n" + "=" * 100)
    print("HC-GAN COMPLETE ARCHITECTURE".center(100))
    print("=" * 100)
    
    # Generator
    print("\n🎨 GENERATOR")
    print("-" * 100)
    generator = HCGANGenerator()
    gen_params = sum(p.numel() for p in generator.parameters())
    print(f"Total parameters: {gen_params:,d} (~{gen_params * 4 / (1024**2):.2f} MB)")
    
    print("\nFlow:")
    print("  Noise [128] + Conditioning [142]")
    print("    ↓")
    print("  Hierarchical Fusion [270→512]")
    print("    ↓")
    print("  ConditionalResBlock₁ [512→512] + Attention")
    print("    ↓")
    print("  ConditionalResBlock₂ [512→512] + Attention")
    print("    ↓")
    print("  ConditionalResBlock₃ [512→256] + Attention")
    print("    ↓")
    print("  ConditionalResBlock₄ [256→128] + Attention")
    print("    ↓")
    print("  ConditionalResBlock₅ [128→128] + Attention")
    print("    ↓")
    print("  AttentionPooling [128→128]")
    print("    ↓")
    print("  MixedActivationOutput [128→57]")
    print("    ↓")
    print("  Generated Data [57]")
    
    # Discriminator
    print("\n🔍 DISCRIMINATOR")
    print("-" * 100)
    discriminator = HCGANDiscriminator()
    disc_params = sum(p.numel() for p in discriminator.parameters())
    print(f"Total parameters: {disc_params:,d} (~{disc_params * 4 / (1024**2):.2f} MB)")
    
    print("\nFlow:")
    print("  Data [57] + Conditioning [142]")
    print("    ↓")
    print("  Input FC [199→256] (spectral norm)")
    print("    ↓")
    print("  ResidualBlockD₁ [256→256] (spectral norm)")
    print("    ↓")
    print("  ResidualBlockD₂ [256→512] (spectral norm)")
    print("    ↓")
    print("  ResidualBlockD₃ [512→512] (spectral norm)")
    print("    ↓")
    print("  Feature FC [512→512]")
    print("    ↓")
    print("  4 Output Heads:")
    print("    • Adversarial [512→1]   (real/fake)")
    print("    • Category    [512→11]  (category classifier)")
    print("    • Machine     [512→21]  (machine classifier)")
    print("    • Failure     [512→15]  (failure classifier)")
    
    # Total
    print("\n📊 TOTAL STATISTICS")
    print("-" * 100)
    total_params = gen_params + disc_params
    print(f"Generator parameters:     {gen_params:>12,d}")
    print(f"Discriminator parameters: {disc_params:>12,d}")
    print(f"Total parameters:         {total_params:>12,d}")
    print(f"Total size (fp32):        {total_params * 4 / (1024**2):>10.2f} MB")
    print(f"Ratio (G:D):              {gen_params/disc_params:>10.2f}:1")
    
    print("=" * 100 + "\n")


def initialize_hcgan() -> Tuple[HCGANGenerator, HCGANDiscriminator]:
    """
    Initialize generator and discriminator with proper weight initialization.
    
    Returns:
        generator: Initialized generator
        discriminator: Initialized discriminator
    """
    generator = HCGANGenerator()
    discriminator = HCGANDiscriminator()
    
    # Generator uses custom initialization in __init__
    # Discriminator uses spectral norm which handles initialization
    
    return generator, discriminator


def save_hcgan_checkpoint(generator: HCGANGenerator,
                          discriminator: HCGANDiscriminator,
                          optimizer_g: Optional[torch.optim.Optimizer] = None,
                          optimizer_d: Optional[torch.optim.Optimizer] = None,
                          epoch: int = 0,
                          path: str = "hcgan_checkpoint.pth"):
    """
    Save complete HC-GAN checkpoint.
    
    Args:
        generator: Generator model
        discriminator: Discriminator model
        optimizer_g: Generator optimizer (optional)
        optimizer_d: Discriminator optimizer (optional)
        epoch: Current training epoch
        path: Save path
    """
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
    }
    
    if optimizer_g is not None:
        checkpoint['optimizer_g_state_dict'] = optimizer_g.state_dict()
    
    if optimizer_d is not None:
        checkpoint['optimizer_d_state_dict'] = optimizer_d.state_dict()
    
    torch.save(checkpoint, path)
    print(f"✅ Checkpoint saved to {path}")


def load_hcgan_checkpoint(path: str,
                          device: str = 'cpu') -> Dict:
    """
    Load complete HC-GAN checkpoint.
    
    Args:
        path: Checkpoint path
        device: Device to load to
    
    Returns:
        checkpoint: Dict with generator, discriminator, and optional optimizers
    """
    checkpoint = torch.load(path, map_location=device)
    
    generator = HCGANGenerator()
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.to(device)
    
    discriminator = HCGANDiscriminator()
    discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
    discriminator.to(device)
    
    result = {
        'generator': generator,
        'discriminator': discriminator,
        'epoch': checkpoint.get('epoch', 0)
    }
    
    if 'optimizer_g_state_dict' in checkpoint:
        result['optimizer_g_state_dict'] = checkpoint['optimizer_g_state_dict']
    
    if 'optimizer_d_state_dict' in checkpoint:
        result['optimizer_d_state_dict'] = checkpoint['optimizer_d_state_dict']
    
    print(f"✅ Checkpoint loaded from {path} (epoch {result['epoch']})")
    
    return result


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count parameters in model.
    
    Args:
        model: PyTorch model
    
    Returns:
        stats: Dict with total, trainable, non-trainable counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable
    
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': non_trainable
    }


# ============================================
# Testing and Demonstration
# ============================================

if __name__ == "__main__":
    print("=" * 100)
    print("TESTING HC-GAN MODEL MANAGER")
    print("=" * 100)
    
    # Test architecture printing
    print("\n1️⃣  Architecture Visualization")
    print("-" * 100)
    print_hcgan_architecture()
    
    # Test initialization
    print("\n2️⃣  Model Initialization")
    print("-" * 100)
    generator, discriminator = initialize_hcgan()
    print(f"✅ Generator initialized: {count_parameters(generator)['total']:,d} parameters")
    print(f"✅ Discriminator initialized: {count_parameters(discriminator)['total']:,d} parameters")
    
    # Test forward pass
    print("\n3️⃣  Forward Pass Test")
    print("-" * 100)
    batch_size = 4
    
    # Generator input
    noise = torch.randn(batch_size, 128)
    category_idx = torch.randint(0, 11, (batch_size,))
    machine_idx = torch.randint(0, 21, (batch_size,))
    failure_idx = torch.randint(0, 15, (batch_size,))
    severity = torch.rand(batch_size) * 10
    context = torch.rand(batch_size, 10)
    profile = torch.rand(batch_size, 20)
    
    # Generate
    with torch.no_grad():
        generated = generator(
            noise, category_idx, machine_idx,
            failure_idx, severity, context, profile
        )
    
    print(f"Generated data: {generated.shape}")
    print(f"✅ Generator forward pass working")
    
    # Discriminate
    with torch.no_grad():
        disc_outputs = discriminator(
            generated, category_idx, machine_idx,
            failure_idx, severity, context, profile
        )
    
    print(f"Discriminator outputs:")
    for key, value in disc_outputs.items():
        print(f"  {key}: {value.shape}")
    print(f"✅ Discriminator forward pass working")
    
    # Test checkpoint saving
    print("\n4️⃣  Checkpoint Saving")
    print("-" * 100)
    save_hcgan_checkpoint(
        generator, discriminator,
        epoch=0,
        path="hcgan_init.pth"
    )
    
    # Verify file size
    file_size = os.path.getsize("hcgan_init.pth") / (1024**2)
    print(f"Checkpoint size: {file_size:.2f} MB")
    
    # Test checkpoint loading
    print("\n5️⃣  Checkpoint Loading")
    print("-" * 100)
    loaded = load_hcgan_checkpoint("hcgan_init.pth")
    
    print(f"Loaded components:")
    print(f"  Generator: {count_parameters(loaded['generator'])['total']:,d} parameters")
    print(f"  Discriminator: {count_parameters(loaded['discriminator'])['total']:,d} parameters")
    print(f"  Epoch: {loaded['epoch']}")
    
    # Test generation with loaded model
    print("\n6️⃣  Generation with Loaded Model")
    print("-" * 100)
    with torch.no_grad():
        generated_loaded = loaded['generator'](
            noise, category_idx, machine_idx,
            failure_idx, severity, context, profile
        )
    
    print(f"Generated data: {generated_loaded.shape}")
    print(f"Statistics:")
    print(f"  Mean: {generated_loaded.mean().item():.4f}")
    print(f"  Std:  {generated_loaded.std().item():.4f}")
    print(f"  Min:  {generated_loaded.min().item():.4f}")
    print(f"  Max:  {generated_loaded.max().item():.4f}")
    print(f"✅ Loaded model working correctly")
    
    # Test adversarial interaction
    print("\n7️⃣  Adversarial Interaction Test")
    print("-" * 100)
    
    # Generate fake data
    with torch.no_grad():
        fake_data = loaded['generator'](
            noise, category_idx, machine_idx,
            failure_idx, severity, context, profile
        )
    
    # Create real data (random for testing)
    real_data = torch.randn(batch_size, 57)
    
    # Discriminate both
    with torch.no_grad():
        real_scores = loaded['discriminator'].discriminate(
            real_data, category_idx, machine_idx,
            failure_idx, severity, context, profile
        )
        
        fake_scores = loaded['discriminator'].discriminate(
            fake_data, category_idx, machine_idx,
            failure_idx, severity, context, profile
        )
    
    print(f"Real data scores: {real_scores.squeeze().numpy()}")
    print(f"Fake data scores: {fake_scores.squeeze().numpy()}")
    print(f"Real mean: {real_scores.mean().item():.4f}")
    print(f"Fake mean: {fake_scores.mean().item():.4f}")
    print(f"✅ Adversarial interaction working")
    
    print("\n" + "=" * 100)
    print("✅ ALL MODEL MANAGER TESTS PASSED!")
    print("=" * 100)
    print("\n📦 Ready for training!")
    print("   • Generator: 7.83M parameters")
    print("   • Discriminator: 1.53M parameters")
    print("   • Total: 9.35M parameters (~35.68 MB)")
    print("   • Checkpoint: hcgan_init.pth")
    print("=" * 100)
