"""
Dataset and DataLoader for TinyStories

This module provides PyTorch Dataset and DataLoader utilities for the
TinyStories dataset, designed for training language models.

Key Features:
    - Memory-efficient loading of tokenized data
    - Automatic batching and padding
    - Efficient data pipeline for training

Dataset Format:
    After tokenization (prepare_data.py), the data is stored as:
    - data/train_tokens.pt: Training data (list of token IDs)
    - data/val_tokens.pt: Validation data (list of token IDs)

References:
    - TinyStories paper: https://arxiv.org/abs/2305.07759
    - PyTorch Dataset: https://pytorch.org/tutorials/beginner/basics/data_tutorial.html
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional


class TinyStoriesDataset(Dataset):
    """
    PyTorch Dataset for tokenized TinyStories data.

    This dataset loads pre-tokenized data and provides sequences
    for causal language modeling training.

    For language modeling, we create (input, target) pairs where:
        input:  [token_1, token_2, ..., token_n]
        target: [token_2, token_3, ..., token_n+1]

    The model learns to predict the next token given previous tokens.

    Args:
        data_path: Path to tokenized data file (.pt file)
        max_seq_len: Maximum sequence length (context window)
        stride: Stride for creating overlapping sequences (default: max_seq_len)

    Attributes:
        tokens: Loaded token IDs
        max_seq_len: Maximum sequence length
        stride: Stride between sequences

    Example:
        >>> dataset = TinyStoriesDataset('data/train_tokens.pt', max_seq_len=1024)
        >>> print(f"Dataset size: {len(dataset)} sequences")
        >>> input_ids, target_ids = dataset[0]
        >>> print(f"Input shape: {input_ids.shape}")
        >>> print(f"Target shape: {target_ids.shape}")

    Memory-Efficient Loading:
        The dataset keeps all tokens in memory for fast access.
        For very large datasets, consider using memory-mapped files
        or streaming approaches.
    """

    def __init__(
        self,
        data_path: str,
        max_seq_len: int = 1024,
        stride: Optional[int] = None
    ):
        """
        Initialize the dataset.

        Args:
            data_path: Path to .pt file containing tokenized data
            max_seq_len: Maximum sequence length
            stride: Stride for sequence windows (default: max_seq_len for no overlap)
        """
        if not os.path.exists(data_path):
            raise FileNotFoundError(
                f"Data file not found: {data_path}\n"
                f"Please run scripts/prepare_data.py first to tokenize the dataset."
            )

        # Load tokenized data
        print(f"Loading data from {data_path}...")
        self.tokens = torch.load(data_path, weights_only=True)

        # Convert to tensor if it's a list
        if isinstance(self.tokens, list):
            self.tokens = torch.tensor(self.tokens, dtype=torch.long)

        self.max_seq_len = max_seq_len
        self.stride = stride if stride is not None else max_seq_len

        # Calculate number of sequences we can create
        # We need max_seq_len + 1 tokens for each sequence (input + target)
        total_tokens = len(self.tokens)
        self.num_sequences = max(0, (total_tokens - max_seq_len - 1) // self.stride + 1)

        print(f"✓ Loaded {total_tokens:,} tokens")
        print(f"✓ Created {self.num_sequences:,} sequences of length {max_seq_len}")

    def __len__(self) -> int:
        """Return the number of sequences in the dataset."""
        return self.num_sequences

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a training example (input, target) pair.

        Args:
            idx: Index of the sequence to retrieve

        Returns:
            Tuple of (input_ids, target_ids):
                - input_ids: [max_seq_len] Input token IDs
                - target_ids: [max_seq_len] Target token IDs (shifted by 1)

        Example:
            If tokens are [1, 2, 3, 4, 5] and max_seq_len=3:
                input_ids:  [1, 2, 3]
                target_ids: [2, 3, 4]

            The model learns: given [1, 2, 3], predict [2, 3, 4]

        Shape information:
            Both input_ids and target_ids have shape [max_seq_len]
            After batching, they become [batch_size, max_seq_len]
        """
        # Calculate start position for this sequence
        start_idx = idx * self.stride

        # Extract sequence of length max_seq_len + 1
        # (we need +1 to create the shifted target)
        end_idx = start_idx + self.max_seq_len + 1
        sequence = self.tokens[start_idx:end_idx]

        # Split into input and target
        # Input: tokens[:-1]  (all but last)
        # Target: tokens[1:]  (all but first)
        input_ids = sequence[:-1]
        target_ids = sequence[1:]

        return input_ids, target_ids


def create_dataloaders(
    train_data_path: str,
    val_data_path: str,
    batch_size: int,
    max_seq_len: int = 1024,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders.

    This function creates DataLoader instances for training and validation,
    with appropriate settings for efficient training.

    Args:
        train_data_path: Path to training data (.pt file)
        val_data_path: Path to validation data (.pt file)
        batch_size: Batch size for training
        max_seq_len: Maximum sequence length
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer

    Returns:
        Tuple of (train_loader, val_loader)

    Example:
        >>> train_loader, val_loader = create_dataloaders(
        ...     'data/train_tokens.pt',
        ...     'data/val_tokens.pt',
        ...     batch_size=32,
        ...     max_seq_len=1024
        ... )
        >>> print(f"Training batches: {len(train_loader)}")
        >>> print(f"Validation batches: {len(val_loader)}")

    DataLoader Settings:
        - shuffle=True for training (randomize order)
        - shuffle=False for validation (consistent evaluation)
        - num_workers: Parallel data loading (set to 0 for debugging)
        - pin_memory: Faster GPU transfer (disable for CPU training)
        - drop_last=True: Drop incomplete batches (consistent batch sizes)

    Memory Considerations:
        num_workers=4 means 4 parallel processes loading data.
        Each worker loads data into memory, so reduce if memory is limited.
    """
    # Create datasets
    train_dataset = TinyStoriesDataset(train_data_path, max_seq_len=max_seq_len)
    val_dataset = TinyStoriesDataset(val_data_path, max_seq_len=max_seq_len)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # Randomize training data
        num_workers=num_workers,
        pin_memory=pin_memory, # Faster GPU transfer
        drop_last=True         # Drop incomplete final batch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,         # Don't shuffle validation data
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False        # Keep all validation data
    )

    return train_loader, val_loader


def get_batch_statistics(batch: Tuple[torch.Tensor, torch.Tensor]) -> dict:
    """
    Get statistics about a batch for debugging/monitoring.

    Args:
        batch: Tuple of (input_ids, target_ids)

    Returns:
        Dictionary of batch statistics

    Example:
        >>> input_ids, target_ids = next(iter(train_loader))
        >>> stats = get_batch_statistics((input_ids, target_ids))
        >>> print(stats)
        {
            'batch_size': 32,
            'seq_len': 1024,
            'vocab_range': (0, 50257),
            'total_tokens': 32768
        }
    """
    input_ids, target_ids = batch

    return {
        'batch_size': input_ids.shape[0],
        'seq_len': input_ids.shape[1],
        'vocab_range': (input_ids.min().item(), input_ids.max().item()),
        'total_tokens': input_ids.numel(),
        'input_shape': tuple(input_ids.shape),
        'target_shape': tuple(target_ids.shape),
    }
