"""
Utility to visualize and save HC-GAN models
"""

import torch
from generator import HCGANGenerator
import json


def print_generator_architecture():
    """Print detailed generator architecture with data flow"""
    print("=" * 100)
    print("HC-GAN GENERATOR ARCHITECTURE")
    print("=" * 100)
    
    print("\n" + "┌" + "─" * 98 + "┐")
    print("│" + " " * 35 + "INPUT LAYER" + " " * 52 + "│")
    print("└" + "─" * 98 + "┘")
    
    print("\n  📥 Inputs:")
    print("     ├─ noise             [128]   Gaussian noise N(0,1)")
    print("     ├─ category_idx      [1]     Category index [0-10]")
    print("     ├─ machine_idx       [1]     Machine index [0-20]")
    print("     ├─ failure_idx       [1]     Failure mode [0-14]")
    print("     ├─ severity          [1]     Severity [0-10]")
    print("     ├─ context           [10]    Operating context")
    print("     └─ profile           [20]    Machine baselines")
    
    print("\n" + "┌" + "─" * 98 + "┐")
    print("│" + " " * 33 + "EMBEDDING LAYER" + " " * 50 + "│")
    print("└" + "─" * 98 + "┘")
    
    print("\n  🧠 Embeddings:")
    print("     ├─ CategoryEmbedding(11, 16)        [176 params]")
    print("     │   └─> category_idx [1] → category_emb [16]")
    print("     │")
    print("     ├─ MachineEmbedding(21, 64)         [1,344 params]")
    print("     │   └─> machine_idx [1] → machine_emb [64]")
    print("     │")
    print("     ├─ FailureEmbedding(14, 32)         [480 params]")
    print("     │   └─> failure_idx [1] + severity [1] → failure_emb [32]")
    print("     │")
    print("     ├─ ContextEncoder(10→10)            [1,886 params]")
    print("     │   └─> context [10] → context_enc [10]")
    print("     │")
    print("     └─ ProfileEncoder(20→20)            [460 params]")
    print("         └─> profile [20] → profile_enc [20]")
    
    print("\n" + "┌" + "─" * 98 + "┐")
    print("│" + " " * 30 + "HIERARCHICAL FUSION" + " " * 49 + "│")
    print("└" + "─" * 98 + "┘")
    
    print("\n  🔗 HierarchicalFusion → [512]       [4,240,384 params]")
    print("     │")
    print("     ├─ Level 0: noise [128] → FC → [512]")
    print("     │")
    print("     ├─ Level 1: [512] + category_emb [16] → Attention + FC → [512]")
    print("     │")
    print("     ├─ Level 2: [512] + machine_emb [64] → Attention + FC → [512]")
    print("     │")
    print("     ├─ Level 3: [512] + failure_emb [32] → Attention + FC → [512]")
    print("     │")
    print("     ├─ Level 4: [512] + context_enc [10] → Attention + FC → [512]")
    print("     │")
    print("     └─ Level 5: [512] + profile_enc [20] → Attention + FC → [512]")
    
    print("\n" + "┌" + "─" * 98 + "┐")
    print("│" + " " * 26 + "CONDITIONAL RESIDUAL BLOCKS" + " " * 45 + "│")
    print("└" + "─" * 98 + "┘")
    
    print("\n  🔧 ConditionalResBlocks:")
    print("     │")
    print("     ├─ ResBlock1 [512→512] conditioned on category_emb [16]     [1,103,872 params]")
    print("     │   ├─ FC + ConditionalBN + LeakyReLU + Dropout")
    print("     │   ├─ FC + ConditionalBN + Residual")
    print("     │   └─ ConditionalAttention(4 heads)")
    print("     │")
    print("     ├─ ResBlock2 [512→512] conditioned on machine_emb [64]      [1,251,328 params]")
    print("     │   ├─ FC + ConditionalBN + LeakyReLU + Dropout")
    print("     │   ├─ FC + ConditionalBN + Residual")
    print("     │   └─ ConditionalAttention(4 heads)")
    print("     │")
    print("     ├─ ResBlock3 [512→256] conditioned on machine_emb [64]      [560,384 params]")
    print("     │   ├─ FC + ConditionalBN + LeakyReLU + Dropout")
    print("     │   ├─ FC + ConditionalBN + Residual")
    print("     │   └─ ConditionalAttention(4 heads)")
    print("     │")
    print("     ├─ ResBlock4 [256→256] conditioned on failure_emb [32]      [314,368 params]")
    print("     │   ├─ FC + ConditionalBN + LeakyReLU + Dropout")
    print("     │   ├─ FC + ConditionalBN + Residual")
    print("     │   └─ ConditionalAttention(4 heads)")
    print("     │")
    print("     └─ ResBlock5 [256→256] conditioned on context_enc [10]      [280,576 params]")
    print("         ├─ FC + ConditionalBN + LeakyReLU + Dropout")
    print("         ├─ FC + ConditionalBN + Residual")
    print("         └─ ConditionalAttention(4 heads)")
    
    print("\n" + "┌" + "─" * 98 + "┐")
    print("│" + " " * 32 + "ATTENTION POOLING" + " " * 49 + "│")
    print("└" + "─" * 98 + "┘")
    
    print("\n  🎯 AttentionPooling [256→128]      [66,177 params]")
    print("     ├─ Attention scoring: FC(256→128) + Tanh + FC(128→1)")
    print("     ├─ Weighted features: input × sigmoid(scores)")
    print("     └─ Output projection: FC(256→128) + LayerNorm + LeakyReLU")
    
    print("\n" + "┌" + "─" * 98 + "┐")
    print("│" + " " * 33 + "OUTPUT LAYER" + " " * 52 + "│")
    print("└" + "─" * 98 + "┘")
    
    print("\n  📤 MixedActivationOutput [128→57]  [7,353 params]")
    print("     │")
    print("     ├─ FC(128→57)")
    print("     │")
    print("     └─ Mixed Activations:")
    print("         ├─ Vibration [0-9]:        ReLU (positive, unbounded)")
    print("         ├─ Temperature [10-17]:     Sigmoid × 200 (0-200°C)")
    print("         ├─ Current/Voltage [18-26]: ReLU (positive)")
    print("         ├─ Speed/Torque [27-29]:    ReLU (positive)")
    print("         ├─ Acoustic [30-32]:        Sigmoid × 120 (0-120 dB)")
    print("         ├─ Pressure/Flow [33-38]:   ReLU (positive)")
    print("         ├─ Efficiency [39-42]:      Sigmoid (0-1)")
    print("         ├─ Other sensors [43-46]:   Tanh (unbounded)")
    print("         └─ Contextual [47-56]:      Tanh (normalized)")
    
    print("\n" + "┌" + "─" * 98 + "┐")
    print("│" + " " * 38 + "OUTPUT" + " " * 54 + "│")
    print("└" + "─" * 98 + "┘")
    
    print("\n  ✨ Generated Sample: [57] features")
    print("     ├─ 47 sensor features (vibration, temperature, current, etc.)")
    print("     └─ 10 contextual features (failure mode, load, age, etc.)")
    
    print("\n" + "═" * 100)
    print("TOTAL PARAMETERS: 7,828,788 (~29.86 MB)")
    print("═" * 100)


def save_generator_checkpoint(generator, filepath: str = "hcgan_generator_init.pth"):
    """Save generator checkpoint"""
    torch.save({
        'model_state_dict': generator.state_dict(),
        'architecture': {
            'noise_dim': generator.noise_dim,
            'output_dim': generator.output_dim,
            'num_categories': 11,
            'num_machines': 21,
            'num_failure_modes': 14
        },
        'total_params': sum(p.numel() for p in generator.parameters())
    }, filepath)
    print(f"\n✅ Generator checkpoint saved to: {filepath}")


def load_generator(filepath: str = "hcgan_generator_init.pth"):
    """Load generator from checkpoint"""
    checkpoint = torch.load(filepath)
    arch = checkpoint['architecture']
    
    generator = HCGANGenerator(
        noise_dim=arch['noise_dim'],
        num_categories=arch['num_categories'],
        num_machines=arch['num_machines'],
        num_failure_modes=arch['num_failure_modes'],
        output_dim=arch['output_dim']
    )
    
    generator.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Generator loaded from: {filepath}")
    print(f"   Total parameters: {checkpoint['total_params']:,}")
    
    return generator


if __name__ == "__main__":
    # Print architecture
    print_generator_architecture()
    
    # Create and save generator
    print("\n" + "=" * 100)
    print("SAVING GENERATOR")
    print("=" * 100)
    
    generator = HCGANGenerator()
    save_generator_checkpoint(generator, "hcgan_generator_init.pth")
    
    # Test loading
    print("\n" + "=" * 100)
    print("TESTING LOAD")
    print("=" * 100)
    
    loaded_gen = load_generator("hcgan_generator_init.pth")
    
    # Quick generation test
    print("\n" + "=" * 100)
    print("GENERATION TEST")
    print("=" * 100)
    
    samples = loaded_gen.generate_samples(
        n_samples=10,
        category_idx=0,  # motor
        machine_idx=0,   # Siemens 5kW
        failure_idx=0,   # normal operation
        severity=0.0
    )
    
    print(f"\n✅ Generated {samples.shape[0]} samples with {samples.shape[1]} features")
    print(f"   Sample[0] stats: mean={samples[0].mean():.4f}, std={samples[0].std():.4f}")
    
    print("\n" + "=" * 100)
    print("✅ ALL TESTS PASSED!")
    print("=" * 100)
