"""
HC-GAN Trainer
Phase 3.5 - Training Loop Implementation

Main training orchestration with:
- Progressive curriculum learning
- Discriminator/Generator training steps
- Callback system integration
- Checkpointing and validation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.generator import HCGANGenerator
from models.discriminator import HCGANDiscriminator
from models.losses import HCGANLoss
from training.curriculum import CurriculumScheduler
from training.callbacks import Callback


class HCGANTrainer:
    """
    Main trainer for HC-GAN with curriculum learning.
    Manages training loop, optimization, and callbacks.
    """
    
    def __init__(
        self,
        generator: HCGANGenerator,
        discriminator: HCGANDiscriminator,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        use_curriculum: bool = True,
        callbacks: Optional[List[Callback]] = None
    ):
        """
        Args:
            generator: HC-GAN generator model
            discriminator: HC-GAN discriminator model
            train_dataloader: Training data loader
            val_dataloader: Validation data loader (optional)
            device: 'cuda' or 'cpu'
            use_curriculum: Whether to use curriculum learning
            callbacks: List of training callbacks
        """
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.device = device
        
        # Curriculum learning
        self.use_curriculum = use_curriculum
        self.curriculum = CurriculumScheduler() if use_curriculum else None
        
        # Loss function (will be updated by curriculum)
        self.loss_fn = HCGANLoss(
            adversarial_type='wgan',
            use_gradient_penalty=True,
            lambda_gp=10.0,
            lambda_recon=1.0,
            lambda_fm=0.1
        ).to(device)
        
        # Optimizers (will be updated by curriculum)
        self.optimizer_g = torch.optim.Adam(
            self.generator.parameters(),
            lr=0.0002,
            betas=(0.5, 0.999)
        )
        self.optimizer_d = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=0.0001,
            betas=(0.5, 0.999)
        )
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.stop_training = False
        
        # Callbacks
        self.callbacks = callbacks or []
        
        # Metrics tracking
        self.epoch_metrics = {}
        
        print(f"🚀 HC-GAN Trainer initialized on {device}")
        print(f"   Generator params: {sum(p.numel() for p in generator.parameters()):,}")
        print(f"   Discriminator params: {sum(p.numel() for p in discriminator.parameters()):,}")
        print(f"   Curriculum learning: {'Enabled' if use_curriculum else 'Disabled'}")
    
    def train(self, num_epochs: int):
        """
        Main training loop.
        
        Args:
            num_epochs: Number of epochs to train
        """
        print(f"\n{'='*70}")
        print(f"🎯 Starting HC-GAN Training for {num_epochs} epochs")
        print(f"{'='*70}\n")
        
        # Trigger callbacks
        for callback in self.callbacks:
            callback.on_train_begin(self)
        
        try:
            for epoch in range(1, num_epochs + 1):
                if self.stop_training:
                    print("\n⚠️  Training stopped early")
                    break
                
                self.current_epoch = epoch
                
                # Update curriculum if enabled
                if self.use_curriculum:
                    self._update_curriculum(epoch)
                
                # Trigger epoch start callbacks
                for callback in self.callbacks:
                    callback.on_epoch_begin(epoch, self)
                
                # Train one epoch
                epoch_logs = self._train_epoch(epoch)
                
                # Trigger epoch end callbacks
                for callback in self.callbacks:
                    callback.on_epoch_end(epoch, epoch_logs, self)
        
        except KeyboardInterrupt:
            print("\n⚠️  Training interrupted by user")
        
        finally:
            # Trigger train end callbacks
            for callback in self.callbacks:
                callback.on_train_end(self)
        
        print(f"\n{'='*70}")
        print("✅ Training Complete!")
        print(f"{'='*70}\n")
    
    def _update_curriculum(self, epoch: int):
        """Update curriculum for new epoch"""
        stage_changed, new_stage = self.curriculum.update(epoch)
        
        if stage_changed:
            # Print stage info
            self.curriculum.print_stage_info(new_stage)
            
            # Update loss weights
            self.loss_fn.lambda_recon = new_stage.lambda_recon
            self.loss_fn.lambda_fm = new_stage.lambda_fm
            self.loss_fn.gradient_penalty.lambda_gp = new_stage.lambda_gp
            
            # Update learning rates
            for param_group in self.optimizer_g.param_groups:
                param_group['lr'] = new_stage.learning_rate_g
            for param_group in self.optimizer_d.param_groups:
                param_group['lr'] = new_stage.learning_rate_d
            
            print(f"✨ Curriculum updated: {new_stage.name}")
    
    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Dictionary of epoch metrics
        """
        self.generator.train()
        self.discriminator.train()
        
        # Get D steps per G from curriculum
        if self.use_curriculum:
            d_steps_per_g = self.curriculum.current_stage.d_steps_per_g
        else:
            d_steps_per_g = 5
        
        # Metrics accumulators
        d_losses = []
        g_losses = []
        batch_logs = {}
        
        for batch_idx, batch_data in enumerate(self.train_dataloader):
            self.global_step += 1
            
            # Move data to device
            real_data, conditioning = self._prepare_batch(batch_data)
            
            # Train Discriminator
            if batch_idx % d_steps_per_g == 0:
                d_loss, d_metrics = self._train_discriminator_step(real_data, conditioning)
                d_losses.append(d_loss)
                batch_logs.update(d_metrics)
            
            # Train Generator
            g_loss, g_metrics = self._train_generator_step(real_data, conditioning)
            g_losses.append(g_loss)
            batch_logs.update(g_metrics)
            
            # Trigger batch end callbacks
            for callback in self.callbacks:
                callback.on_batch_end(batch_idx, batch_logs, self)
        
        # Compute epoch averages
        epoch_logs = {
            'D/loss_avg': sum(d_losses) / len(d_losses) if d_losses else 0.0,
            'G/loss_avg': sum(g_losses) / len(g_losses) if g_losses else 0.0,
            'epoch': epoch
        }
        
        # Add last batch metrics
        epoch_logs.update({k: v for k, v in batch_logs.items()})
        
        return epoch_logs
    
    def _prepare_batch(self, batch_data) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Prepare batch data and conditioning.
        
        Args:
            batch_data: Batch from dataloader
            
        Returns:
            (real_data, conditioning_dict)
        """
        # Unpack batch (format depends on your dataset)
        # Assuming: (data, category_idx, machine_idx, failure_idx, severity, context, profile)
        
        if isinstance(batch_data, (list, tuple)):
            real_data = batch_data[0].to(self.device)
            
            conditioning = {
                'category_idx': batch_data[1].to(self.device) if len(batch_data) > 1 else None,
                'machine_idx': batch_data[2].to(self.device) if len(batch_data) > 2 else None,
                'failure_idx': batch_data[3].to(self.device) if len(batch_data) > 3 else None,
                'severity': batch_data[4].to(self.device) if len(batch_data) > 4 else None,
                'context': batch_data[5].to(self.device) if len(batch_data) > 5 else None,
                'profile': batch_data[6].to(self.device) if len(batch_data) > 6 else None
            }
        else:
            # Handle dict batch
            real_data = batch_data['data'].to(self.device)
            conditioning = {
                key: batch_data[key].to(self.device)
                for key in ['category_idx', 'machine_idx', 'failure_idx', 
                           'severity', 'context', 'profile']
                if key in batch_data
            }
        
        return real_data, conditioning
    
    def _train_discriminator_step(
        self,
        real_data: torch.Tensor,
        conditioning: Dict[str, torch.Tensor]
    ) -> Tuple[float, Dict[str, float]]:
        """
        Single discriminator training step.
        
        Args:
            real_data: Real samples [batch, features]
            conditioning: Conditioning tensors
            
        Returns:
            (loss_value, metrics_dict)
        """
        self.optimizer_d.zero_grad()
        
        batch_size = real_data.size(0)
        
        # Generate fake data
        noise = torch.randn(batch_size, 128, device=self.device)
        
        with torch.no_grad():
            fake_data = self.generator(
                noise,
                conditioning['category_idx'],
                conditioning['machine_idx'],
                conditioning['failure_idx'],
                conditioning['severity'],
                conditioning['context'],
                conditioning['profile']
            )
        
        # Compute discriminator loss
        d_loss, d_metrics = self.loss_fn.compute_discriminator_loss(
            self.discriminator,
            real_data,
            fake_data,
            conditioning['category_idx'],
            conditioning['machine_idx'],
            conditioning['failure_idx'],
            conditioning['severity'],
            conditioning['context'],
            conditioning['profile']
        )
        
        # Backward and optimize
        d_loss.backward()
        self.optimizer_d.step()
        
        return d_loss.item(), d_metrics
    
    def _train_generator_step(
        self,
        real_data: torch.Tensor,
        conditioning: Dict[str, torch.Tensor]
    ) -> Tuple[float, Dict[str, float]]:
        """
        Single generator training step.
        
        Args:
            real_data: Real samples (for reconstruction loss)
            conditioning: Conditioning tensors
            
        Returns:
            (loss_value, metrics_dict)
        """
        self.optimizer_g.zero_grad()
        
        batch_size = real_data.size(0)
        
        # Generate fake data
        noise = torch.randn(batch_size, 128, device=self.device)
        
        fake_data = self.generator(
            noise,
            conditioning['category_idx'],
            conditioning['machine_idx'],
            conditioning['failure_idx'],
            conditioning['severity'],
            conditioning['context'],
            conditioning['profile']
        )
        
        # Get features for feature matching (optional)
        real_features = None
        fake_features = None
        
        if self.loss_fn.lambda_fm > 0:
            with torch.no_grad():
                real_out = self.discriminator(
                    real_data,
                    conditioning['category_idx'],
                    conditioning['machine_idx'],
                    conditioning['failure_idx'],
                    conditioning['severity'],
                    conditioning['context'],
                    conditioning['profile'],
                    return_features=True
                )
                real_features = real_out.get('features')
            
            fake_out = self.discriminator(
                fake_data,
                conditioning['category_idx'],
                conditioning['machine_idx'],
                conditioning['failure_idx'],
                conditioning['severity'],
                conditioning['context'],
                conditioning['profile'],
                return_features=True
            )
            fake_features = fake_out.get('features')
        
        # Compute generator loss
        g_loss, g_metrics = self.loss_fn.compute_generator_loss(
            self.discriminator,
            fake_data,
            conditioning['category_idx'],
            conditioning['machine_idx'],
            conditioning['failure_idx'],
            conditioning['severity'],
            conditioning['context'],
            conditioning['profile'],
            real_samples=real_data if self.loss_fn.lambda_recon > 0 else None,
            real_features=real_features,
            fake_features=fake_features
        )
        
        # Backward and optimize
        g_loss.backward()
        self.optimizer_g.step()
        
        return g_loss.item(), g_metrics
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Run validation.
        
        Returns:
            Dictionary of validation metrics
        """
        if self.val_dataloader is None:
            return {}
        
        self.generator.eval()
        self.discriminator.eval()
        
        val_d_losses = []
        val_g_losses = []
        
        for batch_data in self.val_dataloader:
            real_data, conditioning = self._prepare_batch(batch_data)
            
            batch_size = real_data.size(0)
            noise = torch.randn(batch_size, 128, device=self.device)
            
            # Generate fake data
            fake_data = self.generator(
                noise,
                conditioning['category_idx'],
                conditioning['machine_idx'],
                conditioning['failure_idx'],
                conditioning['severity'],
                conditioning['context'],
                conditioning['profile']
            )
            
            # Compute losses (no gradients)
            d_loss, _ = self.loss_fn.compute_discriminator_loss(
                self.discriminator,
                real_data,
                fake_data,
                conditioning['category_idx'],
                conditioning['machine_idx'],
                conditioning['failure_idx'],
                conditioning['severity'],
                conditioning['context'],
                conditioning['profile']
            )
            val_d_losses.append(d_loss.item())
            
            g_loss, _ = self.loss_fn.compute_generator_loss(
                self.discriminator,
                fake_data,
                conditioning['category_idx'],
                conditioning['machine_idx'],
                conditioning['failure_idx'],
                conditioning['severity'],
                conditioning['context'],
                conditioning['profile'],
                real_samples=real_data
            )
            val_g_losses.append(g_loss.item())
        
        return {
            'val_d_loss': sum(val_d_losses) / len(val_d_losses),
            'val_g_loss': sum(val_g_losses) / len(val_g_losses),
            'val_loss': (sum(val_d_losses) + sum(val_g_losses)) / (len(val_d_losses) + len(val_g_losses))
        }
    
    def save_checkpoint(self, filepath: str):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
        }
        torch.save(checkpoint, filepath)
        print(f"💾 Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load training checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f"📂 Checkpoint loaded: {filepath}")
        print(f"   Resuming from epoch {self.current_epoch}")


def test_trainer():
    """Test trainer with dummy data"""
    print("Testing HC-GAN Trainer...\n")
    
    # Create dummy models
    from config.machine_registry import MachineRegistry
    
    num_machines = len(MachineRegistry.MACHINES)
    
    generator = HCGANGenerator(
        noise_dim=128,
        output_dim=57,
        num_categories=11,
        num_machines=num_machines,
        num_failure_modes=14
    )
    
    discriminator = HCGANDiscriminator(
        input_dim=57,
        num_categories=11,
        num_machines=num_machines,
        num_failure_modes=14
    )
    
    # Create dummy dataset
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples=100):
            self.num_samples = num_samples
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            return {
                'data': torch.randn(57),
                'category_idx': torch.randint(0, 11, (1,)).squeeze(),
                'machine_idx': torch.randint(0, num_machines, (1,)).squeeze(),
                'failure_idx': torch.randint(0, 14, (1,)).squeeze(),
                'severity': torch.rand(1).squeeze() * 10,
                'context': torch.randn(10),
                'profile': torch.randn(20)
            }
    
    train_loader = DataLoader(DummyDataset(100), batch_size=4, shuffle=True)
    val_loader = DataLoader(DummyDataset(20), batch_size=4)
    
    # Create trainer with callbacks
    from training.callbacks import ModelCheckpoint, LossLogger
    
    callbacks = [
        ModelCheckpoint(checkpoint_dir='test_checkpoints', save_frequency=2),
        LossLogger(log_dir='test_logs', log_frequency=5)
    ]
    
    trainer = HCGANTrainer(
        generator=generator,
        discriminator=discriminator,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        device='cpu',  # Use CPU for testing
        use_curriculum=True,
        callbacks=callbacks
    )
    
    # Train for 2 epochs
    print("\n🧪 Running test training (2 epochs)...\n")
    trainer.train(num_epochs=2)
    
    print("\n✅ Trainer test complete!")


if __name__ == '__main__':
    test_trainer()
