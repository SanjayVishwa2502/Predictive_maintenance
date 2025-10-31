"""
Curriculum Learning Strategy for HC-GAN Training
Phase 3.5 - Progressive Training

Implements progressive difficulty increase:
- Stage 1: Category-level learning (normal operation focus)
- Stage 2: Machine-specific learning (varying loads/conditions)
- Stage 3: Fault conditioning (introduce failures)
- Stage 4: Full refinement (complex multi-fault scenarios)
"""

import torch
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CurriculumStage:
    """Configuration for a curriculum learning stage"""
    stage_num: int
    start_epoch: int
    end_epoch: int
    name: str
    description: str
    
    # Loss weights for this stage
    lambda_recon: float = 1.0
    lambda_fm: float = 0.1
    lambda_gp: float = 10.0
    
    # Training parameters
    d_steps_per_g: int = 5  # Discriminator steps per generator step
    learning_rate_g: float = 0.0002
    learning_rate_d: float = 0.0001
    
    # Data sampling strategy
    normal_ratio: float = 0.7  # Ratio of normal vs fault samples
    max_severity: float = 10.0  # Maximum fault severity
    use_all_machines: bool = False  # Whether to use all machines or subset
    
    # Conditioning complexity
    enable_category: bool = True
    enable_machine: bool = False
    enable_fault: bool = False
    enable_context: bool = False


class CurriculumScheduler:
    """
    Manages curriculum learning progression through training stages.
    Automatically adjusts training difficulty and parameters.
    """
    
    def __init__(self):
        """Initialize curriculum with 4 progressive stages"""
        
        self.stages = [
            # Stage 1: Category-level learning (Epochs 1-50)
            CurriculumStage(
                stage_num=1,
                start_epoch=1,
                end_epoch=50,
                name="Category Foundation",
                description="Learn basic category-level patterns, focus on normal operation",
                lambda_recon=2.0,  # High reconstruction weight
                lambda_fm=0.05,
                lambda_gp=10.0,
                d_steps_per_g=5,
                learning_rate_g=0.0002,
                learning_rate_d=0.0001,
                normal_ratio=0.95,  # 95% normal samples
                max_severity=2.0,   # Very mild faults only
                use_all_machines=False,  # Start with subset
                enable_category=True,
                enable_machine=False,
                enable_fault=False,
                enable_context=False
            ),
            
            # Stage 2: Machine-specific learning (Epochs 51-150)
            CurriculumStage(
                stage_num=2,
                start_epoch=51,
                end_epoch=150,
                name="Machine Specialization",
                description="Learn machine-specific baselines and operating conditions",
                lambda_recon=1.5,
                lambda_fm=0.1,
                lambda_gp=10.0,
                d_steps_per_g=5,
                learning_rate_g=0.0002,
                learning_rate_d=0.0001,
                normal_ratio=0.85,  # 85% normal
                max_severity=4.0,   # Mild to moderate faults
                use_all_machines=True,
                enable_category=True,
                enable_machine=True,
                enable_fault=False,
                enable_context=True  # Add operating context
            ),
            
            # Stage 3: Fault conditioning (Epochs 151-300)
            CurriculumStage(
                stage_num=3,
                start_epoch=151,
                end_epoch=300,
                name="Fault Pattern Learning",
                description="Introduce failure modes and fault progression",
                lambda_recon=1.0,
                lambda_fm=0.1,
                lambda_gp=10.0,
                d_steps_per_g=3,  # Reduce D steps
                learning_rate_g=0.0001,  # Lower LR for stability
                learning_rate_d=0.00005,
                normal_ratio=0.7,   # 70% normal
                max_severity=7.0,   # Moderate to severe faults
                use_all_machines=True,
                enable_category=True,
                enable_machine=True,
                enable_fault=True,  # Enable fault conditioning
                enable_context=True
            ),
            
            # Stage 4: Full refinement (Epochs 301-500)
            CurriculumStage(
                stage_num=4,
                start_epoch=301,
                end_epoch=500,
                name="Full Refinement",
                description="Full conditioning, complex scenarios, fine-tuning",
                lambda_recon=0.8,   # Reduce reconstruction weight
                lambda_fm=0.15,     # Increase feature matching
                lambda_gp=10.0,
                d_steps_per_g=2,
                learning_rate_g=0.00005,  # Fine-tuning LR
                learning_rate_d=0.000025,
                normal_ratio=0.6,   # 60% normal, 40% faults
                max_severity=10.0,  # All severity levels
                use_all_machines=True,
                enable_category=True,
                enable_machine=True,
                enable_fault=True,
                enable_context=True
            )
        ]
        
        self.current_stage = None
        self.current_epoch = 0
    
    def get_stage(self, epoch: int) -> CurriculumStage:
        """
        Get curriculum stage for given epoch.
        
        Args:
            epoch: Current training epoch
            
        Returns:
            CurriculumStage configuration
        """
        for stage in self.stages:
            if stage.start_epoch <= epoch <= stage.end_epoch:
                return stage
        
        # After all stages, return final stage
        return self.stages[-1]
    
    def update(self, epoch: int) -> Tuple[bool, Optional[CurriculumStage]]:
        """
        Update curriculum for new epoch.
        
        Args:
            epoch: Current training epoch
            
        Returns:
            (stage_changed, new_stage) tuple
        """
        self.current_epoch = epoch
        new_stage = self.get_stage(epoch)
        
        stage_changed = (self.current_stage is None or 
                        new_stage.stage_num != self.current_stage.stage_num)
        
        self.current_stage = new_stage
        return stage_changed, new_stage if stage_changed else None
    
    def get_loss_weights(self, epoch: int) -> Dict[str, float]:
        """Get loss weights for current epoch"""
        stage = self.get_stage(epoch)
        return {
            'lambda_recon': stage.lambda_recon,
            'lambda_fm': stage.lambda_fm,
            'lambda_gp': stage.lambda_gp
        }
    
    def get_training_params(self, epoch: int) -> Dict[str, any]:
        """Get training parameters for current epoch"""
        stage = self.get_stage(epoch)
        return {
            'd_steps_per_g': stage.d_steps_per_g,
            'learning_rate_g': stage.learning_rate_g,
            'learning_rate_d': stage.learning_rate_d
        }
    
    def get_sampling_strategy(self, epoch: int) -> Dict[str, any]:
        """Get data sampling strategy for current epoch"""
        stage = self.get_stage(epoch)
        return {
            'normal_ratio': stage.normal_ratio,
            'max_severity': stage.max_severity,
            'use_all_machines': stage.use_all_machines
        }
    
    def get_conditioning_config(self, epoch: int) -> Dict[str, bool]:
        """Get which conditioning components to enable"""
        stage = self.get_stage(epoch)
        return {
            'enable_category': stage.enable_category,
            'enable_machine': stage.enable_machine,
            'enable_fault': stage.enable_fault,
            'enable_context': stage.enable_context
        }
    
    def should_validate(self, epoch: int) -> bool:
        """Check if should run validation this epoch"""
        # Validate at end of each stage and every 10 epochs in final stage
        stage = self.get_stage(epoch)
        
        if epoch == stage.end_epoch:
            return True
        
        if stage.stage_num == 4 and epoch % 10 == 0:
            return True
        
        return False
    
    def print_stage_info(self, stage: CurriculumStage):
        """Print information about curriculum stage"""
        print("\n" + "="*70)
        print(f"📚 CURRICULUM STAGE {stage.stage_num}: {stage.name}")
        print("="*70)
        print(f"Description: {stage.description}")
        print(f"Epochs: {stage.start_epoch} - {stage.end_epoch}")
        print(f"\nLoss Weights:")
        print(f"  λ_recon: {stage.lambda_recon:.2f}")
        print(f"  λ_fm: {stage.lambda_fm:.2f}")
        print(f"  λ_gp: {stage.lambda_gp:.2f}")
        print(f"\nTraining Params:")
        print(f"  D steps per G: {stage.d_steps_per_g}")
        print(f"  LR_G: {stage.learning_rate_g:.6f}")
        print(f"  LR_D: {stage.learning_rate_d:.6f}")
        print(f"\nData Strategy:")
        print(f"  Normal ratio: {stage.normal_ratio:.1%}")
        print(f"  Max severity: {stage.max_severity:.1f}/10")
        print(f"  All machines: {'Yes' if stage.use_all_machines else 'No'}")
        print(f"\nConditioning:")
        print(f"  Category: {'✓' if stage.enable_category else '✗'}")
        print(f"  Machine: {'✓' if stage.enable_machine else '✗'}")
        print(f"  Fault: {'✓' if stage.enable_fault else '✗'}")
        print(f"  Context: {'✓' if stage.enable_context else '✗'}")
        print("="*70 + "\n")


def test_curriculum():
    """Test curriculum scheduler"""
    print("Testing Curriculum Learning Scheduler...\n")
    
    scheduler = CurriculumScheduler()
    
    # Test key epochs
    test_epochs = [1, 50, 51, 150, 151, 300, 301, 500, 600]
    
    for epoch in test_epochs:
        stage_changed, new_stage = scheduler.update(epoch)
        
        if stage_changed:
            scheduler.print_stage_info(new_stage)
        else:
            print(f"Epoch {epoch}: Stage {scheduler.current_stage.stage_num} - {scheduler.current_stage.name}")
        
        # Show some parameters
        weights = scheduler.get_loss_weights(epoch)
        params = scheduler.get_training_params(epoch)
        sampling = scheduler.get_sampling_strategy(epoch)
        
        if epoch in [1, 51, 151, 301]:
            print(f"\n  Current config at epoch {epoch}:")
            print(f"    Loss weights: {weights}")
            print(f"    Training params: {params}")
            print(f"    Sampling: {sampling}")
            print(f"    Should validate: {scheduler.should_validate(epoch)}\n")
    
    print("✅ Curriculum scheduler test complete!")


if __name__ == '__main__':
    test_curriculum()
