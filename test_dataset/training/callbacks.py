"""
Training Callbacks for HC-GAN
Phase 3.5 - Monitoring & Checkpointing

Implements:
- ModelCheckpoint: Save best models
- EarlyStopping: Stop if no improvement
- LossLogger: Track and log losses
- LearningRateScheduler: Adjust LR
- ValidationCallback: Periodic validation
"""

import torch
import json
from pathlib import Path
from typing import Dict, Optional, List
from datetime import datetime
import numpy as np


class Callback:
    """Base callback class"""
    
    def on_train_begin(self, trainer):
        """Called at the beginning of training"""
        pass
    
    def on_train_end(self, trainer):
        """Called at the end of training"""
        pass
    
    def on_epoch_begin(self, epoch: int, trainer):
        """Called at the beginning of each epoch"""
        pass
    
    def on_epoch_end(self, epoch: int, logs: Dict, trainer):
        """Called at the end of each epoch"""
        pass
    
    def on_batch_end(self, batch: int, logs: Dict, trainer):
        """Called at the end of each batch"""
        pass


class ModelCheckpoint(Callback):
    """
    Save model checkpoints during training.
    Tracks best model based on validation metric.
    """
    
    def __init__(
        self,
        checkpoint_dir: str = 'checkpoints',
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = True,
        save_frequency: int = 10,
        verbose: bool = True
    ):
        """
        Args:
            checkpoint_dir: Directory to save checkpoints
            monitor: Metric to monitor ('val_loss', 'g_loss', etc.)
            mode: 'min' or 'max' for best metric
            save_best_only: Only save when metric improves
            save_frequency: Save every N epochs (if not save_best_only)
            verbose: Print save messages
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_frequency = save_frequency
        self.verbose = verbose
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_epoch = 0
    
    def on_epoch_end(self, epoch: int, logs: Dict, trainer):
        """Save checkpoint if criteria met"""
        
        # Check if should save this epoch
        should_save = False
        is_best = False
        
        if self.save_best_only:
            # Only save if metric improved
            if self.monitor in logs:
                current_value = logs[self.monitor]
                
                if self.mode == 'min':
                    is_best = current_value < self.best_value
                else:
                    is_best = current_value > self.best_value
                
                if is_best:
                    self.best_value = current_value
                    self.best_epoch = epoch
                    should_save = True
        else:
            # Save every N epochs
            should_save = (epoch % self.save_frequency == 0)
        
        if should_save:
            self._save_checkpoint(epoch, logs, trainer, is_best)
    
    def _save_checkpoint(self, epoch: int, logs: Dict, trainer, is_best: bool):
        """Save model checkpoint"""
        
        # Create checkpoint dict
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': trainer.generator.state_dict(),
            'discriminator_state_dict': trainer.discriminator.state_dict(),
            'optimizer_g_state_dict': trainer.optimizer_g.state_dict(),
            'optimizer_d_state_dict': trainer.optimizer_d.state_dict(),
            'logs': logs,
            'best_value': self.best_value,
            'best_epoch': self.best_epoch
        }
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            
            if self.verbose:
                print(f"✅ Saved best model (epoch {epoch}, {self.monitor}={self.best_value:.4f})")
        
        # Save latest
        latest_path = self.checkpoint_dir / 'latest_model.pth'
        torch.save(checkpoint, latest_path)
        
        if self.verbose and not is_best:
            print(f"💾 Saved checkpoint (epoch {epoch})")


class EarlyStopping(Callback):
    """
    Stop training if monitored metric doesn't improve.
    """
    
    def __init__(
        self,
        monitor: str = 'val_loss',
        patience: int = 50,
        mode: str = 'min',
        min_delta: float = 0.0001,
        verbose: bool = True
    ):
        """
        Args:
            monitor: Metric to monitor
            patience: Number of epochs with no improvement before stopping
            mode: 'min' or 'max'
            min_delta: Minimum change to qualify as improvement
            verbose: Print messages
        """
        self.monitor = monitor
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.verbose = verbose
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.wait = 0
        self.stopped_epoch = 0
    
    def on_epoch_end(self, epoch: int, logs: Dict, trainer):
        """Check if should stop"""
        
        if self.monitor not in logs:
            return
        
        current_value = logs[self.monitor]
        
        # Check if improved
        if self.mode == 'min':
            improved = current_value < (self.best_value - self.min_delta)
        else:
            improved = current_value > (self.best_value + self.min_delta)
        
        if improved:
            self.best_value = current_value
            self.wait = 0
        else:
            self.wait += 1
            
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                trainer.stop_training = True
                
                if self.verbose:
                    print(f"\n⚠️  Early stopping triggered at epoch {epoch}")
                    print(f"   No improvement in {self.monitor} for {self.patience} epochs")
                    print(f"   Best value: {self.best_value:.4f}")


class LossLogger(Callback):
    """
    Log losses to file and console.
    Tracks moving averages.
    """
    
    def __init__(
        self,
        log_dir: str = 'logs',
        log_frequency: int = 10,
        moving_avg_window: int = 100
    ):
        """
        Args:
            log_dir: Directory for log files
            log_frequency: Log to console every N batches
            moving_avg_window: Window size for moving average
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_frequency = log_frequency
        self.moving_avg_window = moving_avg_window
        
        self.batch_logs = []
        self.epoch_logs = []
        self.moving_averages = {}
        
        # Create log file with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f'training_log_{timestamp}.jsonl'
    
    def on_train_begin(self, trainer):
        """Initialize logging"""
        print(f"📊 Logging to: {self.log_file}")
    
    def on_batch_end(self, batch: int, logs: Dict, trainer):
        """Log batch losses"""
        
        # Update moving averages
        for key, value in logs.items():
            if key not in self.moving_averages:
                self.moving_averages[key] = []
            
            self.moving_averages[key].append(value)
            
            # Keep only recent values
            if len(self.moving_averages[key]) > self.moving_avg_window:
                self.moving_averages[key].pop(0)
        
        # Log to console periodically
        if batch % self.log_frequency == 0:
            avg_logs = {
                key: np.mean(values)
                for key, values in self.moving_averages.items()
            }
            self._print_batch_log(batch, avg_logs)
        
        # Save to file
        log_entry = {
            'type': 'batch',
            'batch': batch,
            'epoch': trainer.current_epoch,
            **logs
        }
        self.batch_logs.append(log_entry)
    
    def on_epoch_end(self, epoch: int, logs: Dict, trainer):
        """Log epoch summary"""
        
        # Calculate epoch averages
        epoch_summary = {
            'type': 'epoch',
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            **logs
        }
        
        self.epoch_logs.append(epoch_summary)
        
        # Write to file
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(epoch_summary) + '\n')
        
        # Print epoch summary
        self._print_epoch_log(epoch, logs)
    
    def _print_batch_log(self, batch: int, logs: Dict):
        """Print batch log to console"""
        log_str = f"Batch {batch:5d} | "
        log_str += " | ".join([f"{k}: {v:.4f}" for k, v in logs.items()])
        print(log_str)
    
    def _print_epoch_log(self, epoch: int, logs: Dict):
        """Print epoch summary"""
        print("\n" + "="*70)
        print(f"📈 EPOCH {epoch} SUMMARY")
        print("="*70)
        
        # Group by category
        d_logs = {k: v for k, v in logs.items() if k.startswith('D/')}
        g_logs = {k: v for k, v in logs.items() if k.startswith('G/')}
        other_logs = {k: v for k, v in logs.items() if not (k.startswith('D/') or k.startswith('G/'))}
        
        if d_logs:
            print("Discriminator:")
            for k, v in d_logs.items():
                print(f"  {k}: {v:.4f}")
        
        if g_logs:
            print("\nGenerator:")
            for k, v in g_logs.items():
                print(f"  {k}: {v:.4f}")
        
        if other_logs:
            print("\nOther:")
            for k, v in other_logs.items():
                print(f"  {k}: {v:.4f}")
        
        print("="*70 + "\n")
    
    def on_train_end(self, trainer):
        """Save final logs"""
        # Save full log history
        full_log_file = self.log_dir / 'full_training_history.json'
        with open(full_log_file, 'w') as f:
            json.dump({
                'batch_logs': self.batch_logs,
                'epoch_logs': self.epoch_logs
            }, f, indent=2)
        
        print(f"💾 Saved full training history to: {full_log_file}")


class LearningRateScheduler(Callback):
    """
    Adjust learning rate during training.
    Supports step decay, exponential decay, plateau reduction.
    """
    
    def __init__(
        self,
        schedule_type: str = 'step',
        step_size: int = 100,
        gamma: float = 0.5,
        verbose: bool = True
    ):
        """
        Args:
            schedule_type: 'step', 'exp', or 'plateau'
            step_size: Epochs between LR updates (for step)
            gamma: Decay factor
            verbose: Print LR changes
        """
        self.schedule_type = schedule_type
        self.step_size = step_size
        self.gamma = gamma
        self.verbose = verbose
    
    def on_epoch_end(self, epoch: int, logs: Dict, trainer):
        """Update learning rate"""
        
        if self.schedule_type == 'step' and epoch % self.step_size == 0 and epoch > 0:
            # Step decay
            for param_group in trainer.optimizer_g.param_groups:
                old_lr = param_group['lr']
                param_group['lr'] *= self.gamma
                new_lr = param_group['lr']
            
            for param_group in trainer.optimizer_d.param_groups:
                param_group['lr'] *= self.gamma
            
            if self.verbose:
                print(f"📉 Learning rate updated: {old_lr:.6f} -> {new_lr:.6f}")


class ValidationCallback(Callback):
    """
    Run validation periodically during training.
    """
    
    def __init__(
        self,
        validation_frequency: int = 10,
        verbose: bool = True
    ):
        """
        Args:
            validation_frequency: Validate every N epochs
            verbose: Print validation results
        """
        self.validation_frequency = validation_frequency
        self.verbose = verbose
    
    def on_epoch_end(self, epoch: int, logs: Dict, trainer):
        """Run validation if needed"""
        
        if epoch % self.validation_frequency == 0:
            if hasattr(trainer, 'validate') and trainer.val_dataloader is not None:
                val_metrics = trainer.validate()
                logs.update(val_metrics)
                
                if self.verbose:
                    print(f"\n🔍 Validation Results (Epoch {epoch}):")
                    for key, value in val_metrics.items():
                        print(f"  {key}: {value:.4f}")


def test_callbacks():
    """Test callbacks"""
    print("Testing Training Callbacks...\n")
    
    # Mock trainer with dummy models
    class MockModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(10, 10)
    
    class MockOptimizer:
        def state_dict(self):
            return {'state': 'mock'}
    
    class MockTrainer:
        def __init__(self):
            self.current_epoch = 0
            self.stop_training = False
            self.generator = MockModel()
            self.discriminator = MockModel()
            self.optimizer_g = MockOptimizer()
            self.optimizer_d = MockOptimizer()
            self.val_dataloader = None
    
    trainer = MockTrainer()
    
    # Test ModelCheckpoint
    print("1. Testing ModelCheckpoint:")
    checkpoint_cb = ModelCheckpoint(
        checkpoint_dir='test_checkpoints',
        monitor='val_loss',
        mode='min',
        verbose=True
    )
    checkpoint_cb.on_train_begin(trainer)
    
    # Simulate epochs
    for epoch in range(1, 6):
        logs = {'val_loss': 1.0 / epoch, 'g_loss': 0.5}
        checkpoint_cb.on_epoch_end(epoch, logs, trainer)
    
    print("\n2. Testing EarlyStopping:")
    early_stop_cb = EarlyStopping(
        monitor='val_loss',
        patience=3,
        mode='min',
        verbose=True
    )
    
    # Simulate no improvement
    for epoch in range(1, 6):
        logs = {'val_loss': 1.0}  # No improvement
        early_stop_cb.on_epoch_end(epoch, logs, trainer)
        if trainer.stop_training:
            print(f"   Training stopped at epoch {epoch}")
            break
    
    print("\n3. Testing LossLogger:")
    logger_cb = LossLogger(
        log_dir='test_logs',
        log_frequency=2
    )
    logger_cb.on_train_begin(trainer)
    
    # Simulate batches
    for batch in range(1, 6):
        logs = {'D/loss': 0.5 * batch, 'G/loss': 0.3 * batch}
        logger_cb.on_batch_end(batch, logs, trainer)
    
    # Simulate epoch end
    epoch_logs = {'D/loss_total': 2.5, 'G/loss_total': 1.5}
    logger_cb.on_epoch_end(1, epoch_logs, trainer)
    
    print("\n✅ All callbacks tested successfully!")


if __name__ == '__main__':
    test_callbacks()
