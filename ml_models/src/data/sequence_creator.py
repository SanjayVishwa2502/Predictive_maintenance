"""
Phase 2.1.1: Time-Series Sequence Creator with Sliding Window
Last Updated: November 12, 2025

Creates sliding window sequences for LSTM/GRU/CNN/Transformer models.
Converts tabular data into time-series format.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, List
from tqdm import tqdm
import json


class TimeSeriesSequencer:
    """
    Create time-series sequences using sliding window.
    
    For predictive maintenance, we need sequences of sensor readings
    to capture temporal patterns leading to failures.
    """
    
    def __init__(
        self,
        window_size: int = 100,
        stride: int = 50,
        target_column: str = 'failure_mode',
        sensor_columns: Optional[List[str]] = None
    ):
        """
        Initialize sequencer.
        
        Args:
            window_size: Number of timesteps per sequence
            stride: Stride for sliding window (overlap = window_size - stride)
            target_column: Column containing labels
            sensor_columns: List of sensor columns (auto-detect if None)
        """
        self.window_size = window_size
        self.stride = stride
        self.target_column = target_column
        self.sensor_columns = sensor_columns
        
        print(f"✅ TimeSeriesSequencer initialized:")
        print(f"   Window size: {window_size}")
        print(f"   Stride: {stride}")
        print(f"   Overlap: {window_size - stride} timesteps")
    
    def create_sequences(
        self,
        data: pd.DataFrame,
        group_by: str = 'machine_id'
    ) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
        """
        Create sliding window sequences from tabular data.
        
        Args:
            data: Input DataFrame
            group_by: Column to group by (e.g., machine_id)
        
        Returns:
            Tuple of (sequences, targets, metadata)
            sequences: [num_sequences, window_size, num_features]
            targets: [num_sequences]
            metadata: List of dicts with sequence info
        """
        # Auto-detect sensor columns
        if self.sensor_columns is None:
            exclude_cols = [self.target_column, group_by, 'timestamp', 'sample_id',
                          'category', 'severity', 'age_years', 'maintenance_hours']
            self.sensor_columns = [col for col in data.columns if col not in exclude_cols]
        
        sequences_list = []
        targets_list = []
        metadata_list = []
        
        # Group by machine/sample to maintain temporal coherence
        if group_by in data.columns:
            groups = data.groupby(group_by)
        else:
            # If no grouping, treat entire dataset as one group
            groups = [(None, data)]
        
        print(f"\n🔄 Creating sequences with sliding window...")
        
        for group_id, group_df in tqdm(groups, desc="Processing groups"):
            # Reset index for each group
            group_df = group_df.reset_index(drop=True)
            
            # Extract features and target
            features = group_df[self.sensor_columns].values
            targets = group_df[self.target_column].values
            
            # Create sliding windows
            num_sequences = (len(features) - self.window_size) // self.stride + 1
            
            for i in range(num_sequences):
                start_idx = i * self.stride
                end_idx = start_idx + self.window_size
                
                if end_idx <= len(features):
                    # Extract window
                    seq = features[start_idx:end_idx]
                    
                    # Target is the label at the end of the window
                    target = targets[end_idx - 1]
                    
                    sequences_list.append(seq)
                    targets_list.append(target)
                    
                    # Store metadata
                    metadata_list.append({
                        'group_id': group_id,
                        'start_idx': start_idx,
                        'end_idx': end_idx,
                        'target': target
                    })
        
        # Convert to numpy arrays
        sequences = np.array(sequences_list, dtype=np.float32)
        targets = np.array(targets_list)
        
        print(f"\n✅ Sequences created:")
        print(f"   Shape: {sequences.shape}")
        print(f"   Targets: {len(targets)}")
        print(f"   Metadata entries: {len(metadata_list)}")
        
        return sequences, targets, metadata_list
    
    def save_sequences(
        self,
        sequences: np.ndarray,
        targets: np.ndarray,
        metadata: List[dict],
        output_dir: Path,
        split_name: str
    ):
        """
        Save sequences to disk.
        
        Args:
            sequences: Sequence array
            targets: Target array
            metadata: Metadata list
            output_dir: Output directory
            split_name: Name of split (train/val/test)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save sequences as numpy arrays
        seq_file = output_dir / f"{split_name}_sequences.npy"
        target_file = output_dir / f"{split_name}_targets.npy"
        meta_file = output_dir / f"{split_name}_metadata.json"
        
        np.save(seq_file, sequences)
        np.save(target_file, targets)
        
        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n💾 Saved {split_name} sequences:")
        print(f"   Sequences: {seq_file}")
        print(f"   Targets: {target_file}")
        print(f"   Metadata: {meta_file}")
        
        # Print statistics
        mb_size = (sequences.nbytes + targets.nbytes) / (1024**2)
        print(f"   Size: {mb_size:.2f} MB")


def create_all_sequences(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str = "data/processed/sequences",
    window_size: int = 100,
    stride: int = 50
) -> dict:
    """
    Create sequences for all splits.
    
    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame
        output_dir: Output directory
        window_size: Window size
        stride: Stride
    
    Returns:
        Dictionary with statistics
    """
    output_dir = Path(output_dir)
    
    # Initialize sequencer
    sequencer = TimeSeriesSequencer(
        window_size=window_size,
        stride=stride
    )
    
    stats = {}
    
    # Process each split
    for split_name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        print(f"\n{'='*80}")
        print(f"Processing {split_name.upper()} split")
        print(f"{'='*80}")
        
        # Create sequences
        sequences, targets, metadata = sequencer.create_sequences(df)
        
        # Save sequences
        sequencer.save_sequences(
            sequences, targets, metadata,
            output_dir, split_name
        )
        
        # Store statistics
        stats[split_name] = {
            'num_sequences': len(sequences),
            'shape': sequences.shape,
            'num_features': sequences.shape[2] if len(sequences.shape) == 3 else None,
            'unique_targets': len(np.unique(targets))
        }
    
    # Save overall statistics
    stats_file = output_dir / "sequence_statistics.json"
    with open(stats_file, 'w') as f:
        json.dump({k: {**v, 'shape': str(v['shape'])} for k, v in stats.items()}, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"✅ ALL SEQUENCES CREATED")
    print(f"{'='*80}")
    
    for split_name, split_stats in stats.items():
        print(f"\n{split_name.upper()}:")
        print(f"   Sequences: {split_stats['num_sequences']:,}")
        print(f"   Shape: {split_stats['shape']}")
        print(f"   Classes: {split_stats['unique_targets']}")
    
    return stats


def main():
    """Test sequence creation."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from data.data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    train_df, val_df, test_df = loader.load_all_splits()
    
    # Create sequences
    stats = create_all_sequences(
        train_df, val_df, test_df,
        window_size=100,
        stride=50
    )
    
    print(f"\n✅ Sequence creation test complete!")
    return stats


if __name__ == "__main__":
    main()
