"""
Phase 2.1.1: Data Augmentation for Time-Series
Last Updated: November 12, 2025

Augmentation techniques for sensor data:
- Jittering (add noise)
- Scaling (amplitude variation)
- Time warping
- Rotation (for 3-axis sensors)
- Permutation (shuffle segments)
"""

import numpy as np
from typing import Tuple, Optional, List
import random


class TimeSeriesAugmenter:
    """
    Data augmentation for time-series sensor data.
    Helps models generalize better and handle noise.
    """
    
    def __init__(self, seed: int = 42):
        """Initialize augmenter with random seed."""
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        
        print(f"✅ TimeSeriesAugmenter initialized")
    
    def jitter(
        self,
        x: np.ndarray,
        sigma: float = 0.05
    ) -> np.ndarray:
        """
        Add random Gaussian noise (jittering).
        
        Simulates sensor noise and measurement errors.
        
        Args:
            x: Input array [seq_len, features]
            sigma: Standard deviation of noise
        
        Returns:
            Augmented array
        """
        noise = np.random.normal(0, sigma, x.shape)
        return x + noise
    
    def scaling(
        self,
        x: np.ndarray,
        sigma: float = 0.1
    ) -> np.ndarray:
        """
        Scale amplitude by random factor.
        
        Simulates variations in operating conditions.
        
        Args:
            x: Input array [seq_len, features]
            sigma: Standard deviation of scaling factor
        
        Returns:
            Augmented array
        """
        factor = np.random.normal(1.0, sigma, (1, x.shape[1]))
        return x * factor
    
    def rotation(
        self,
        x: np.ndarray,
        angle: Optional[float] = None
    ) -> np.ndarray:
        """
        Rotate 3-axis sensor data.
        
        Useful for vibration sensors (X, Y, Z axes).
        
        Args:
            x: Input array [seq_len, features]
            angle: Rotation angle in degrees (random if None)
        
        Returns:
            Augmented array
        """
        if angle is None:
            angle = np.random.uniform(-10, 10)  # Random rotation ±10°
        
        # Convert to radians
        theta = np.radians(angle)
        
        # Rotation matrix (simplified 2D for demonstration)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        
        # Apply rotation to pairs of features (e.g., X-Y axes)
        x_rot = x.copy()
        
        # Assuming features are grouped as [x1, y1, z1, x2, y2, z2, ...]
        for i in range(0, x.shape[1] - 1, 3):
            if i + 1 < x.shape[1]:
                x_new = x[:, i] * cos_theta - x[:, i+1] * sin_theta
                y_new = x[:, i] * sin_theta + x[:, i+1] * cos_theta
                x_rot[:, i] = x_new
                x_rot[:, i+1] = y_new
        
        return x_rot
    
    def time_warp(
        self,
        x: np.ndarray,
        sigma: float = 0.2,
        knot: int = 4
    ) -> np.ndarray:
        """
        Random time warping.
        
        Simulates variations in process speed.
        
        Args:
            x: Input array [seq_len, features]
            sigma: Standard deviation of warping
            knot: Number of warping points
        
        Returns:
            Augmented array
        """
        from scipy.interpolate import CubicSpline
        
        orig_steps = np.arange(x.shape[0])
        
        # Create random warping curve
        random_warps = np.random.normal(0, sigma, size=(knot + 2,))
        warp_steps = np.linspace(0, x.shape[0] - 1, num=knot + 2)
        
        # Interpolate warping curve
        cs = CubicSpline(warp_steps, warp_steps + random_warps)
        warped_steps = cs(orig_steps)
        
        # Clip to valid range
        warped_steps = np.clip(warped_steps, 0, x.shape[0] - 1)
        
        # Interpolate original signal at warped positions
        x_warped = np.zeros_like(x)
        for i in range(x.shape[1]):
            x_warped[:, i] = np.interp(warped_steps, orig_steps, x[:, i])
        
        return x_warped
    
    def permutation(
        self,
        x: np.ndarray,
        n_segments: int = 5
    ) -> np.ndarray:
        """
        Randomly permute segments.
        
        Breaks temporal dependencies while preserving local patterns.
        
        Args:
            x: Input array [seq_len, features]
            n_segments: Number of segments to split into
        
        Returns:
            Augmented array
        """
        seq_len = x.shape[0]
        segment_len = seq_len // n_segments
        
        # Split into segments
        segments = []
        for i in range(n_segments):
            start = i * segment_len
            end = start + segment_len if i < n_segments - 1 else seq_len
            segments.append(x[start:end])
        
        # Randomly permute
        random.shuffle(segments)
        
        # Concatenate back
        return np.vstack(segments)
    
    def magnitude_warp(
        self,
        x: np.ndarray,
        sigma: float = 0.2,
        knot: int = 4
    ) -> np.ndarray:
        """
        Smooth magnitude warping.
        
        Applies smooth amplitude changes over time.
        
        Args:
            x: Input array [seq_len, features]
            sigma: Standard deviation of warping
            knot: Number of warping points
        
        Returns:
            Augmented array
        """
        from scipy.interpolate import CubicSpline
        
        orig_steps = np.arange(x.shape[0])
        
        # Create random magnitude curve
        random_warps = np.random.normal(1.0, sigma, size=(knot + 2,))
        warp_steps = np.linspace(0, x.shape[0] - 1, num=knot + 2)
        
        # Interpolate magnitude curve
        cs = CubicSpline(warp_steps, random_warps)
        magnitude_curve = cs(orig_steps)
        
        # Apply magnitude warping
        return x * magnitude_curve[:, np.newaxis]
    
    def augment(
        self,
        x: np.ndarray,
        methods: List[str] = ['jitter', 'scaling'],
        **kwargs
    ) -> np.ndarray:
        """
        Apply multiple augmentation methods.
        
        Args:
            x: Input array [seq_len, features]
            methods: List of methods to apply
            **kwargs: Arguments for each method
        
        Returns:
            Augmented array
        """
        x_aug = x.copy()
        
        for method in methods:
            if method == 'jitter':
                x_aug = self.jitter(x_aug, **kwargs.get('jitter', {}))
            elif method == 'scaling':
                x_aug = self.scaling(x_aug, **kwargs.get('scaling', {}))
            elif method == 'rotation':
                x_aug = self.rotation(x_aug, **kwargs.get('rotation', {}))
            elif method == 'time_warp':
                x_aug = self.time_warp(x_aug, **kwargs.get('time_warp', {}))
            elif method == 'permutation':
                x_aug = self.permutation(x_aug, **kwargs.get('permutation', {}))
            elif method == 'magnitude_warp':
                x_aug = self.magnitude_warp(x_aug, **kwargs.get('magnitude_warp', {}))
        
        return x_aug
    
    def augment_batch(
        self,
        X: np.ndarray,
        augmentation_factor: int = 2,
        methods: List[str] = ['jitter', 'scaling']
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment entire batch.
        
        Args:
            X: Input batch [batch_size, seq_len, features]
            augmentation_factor: How many augmented copies per sample
            methods: Augmentation methods to use
        
        Returns:
            Tuple of (augmented_X, original_indices)
        """
        batch_size = X.shape[0]
        augmented_samples = [X]  # Include original
        
        for _ in range(augmentation_factor - 1):
            aug_batch = np.array([
                self.augment(x, methods=methods)
                for x in X
            ])
            augmented_samples.append(aug_batch)
        
        # Stack all augmented samples
        X_aug = np.vstack(augmented_samples)
        
        # Track original indices
        indices = np.repeat(np.arange(batch_size), augmentation_factor)
        
        print(f"✅ Augmented batch: {X.shape} → {X_aug.shape}")
        
        return X_aug, indices


def demo_augmentation():
    """Demonstrate augmentation techniques."""
    import matplotlib.pyplot as plt
    
    # Create synthetic signal
    t = np.linspace(0, 1, 100)
    x = np.sin(2 * np.pi * 5 * t)[:, np.newaxis]
    
    # Initialize augmenter
    augmenter = TimeSeriesAugmenter()
    
    # Apply different augmentations
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    
    methods = [
        ('Original', x),
        ('Jitter', augmenter.jitter(x)),
        ('Scaling', augmenter.scaling(x)),
        ('Time Warp', augmenter.time_warp(x)),
        ('Permutation', augmenter.permutation(x, n_segments=5)),
        ('Magnitude Warp', augmenter.magnitude_warp(x))
    ]
    
    for ax, (title, signal) in zip(axes.flat, methods):
        ax.plot(signal)
        ax.set_title(title)
        ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('augmentation_demo.png')
    print("✅ Saved augmentation_demo.png")


if __name__ == "__main__":
    demo_augmentation()
