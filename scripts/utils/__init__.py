"""
Training Utilities for Custom Transformer

This package contains utilities for training, evaluation, and data management.
All utilities are designed with the same educational philosophy as the model code.

Modules:
    checkpoint: Save and load model checkpoints
    logging_utils: Logging, metrics, and progress tracking
    data: Dataset and DataLoader for TinyStories
    trainer: Complete training loop with all features
"""

from .checkpoint import save_checkpoint, load_checkpoint, get_latest_checkpoint
from .logging_utils import (
    setup_logging,
    log_metrics,
    create_progress_bar,
    print_training_header,
    print_config_summary
)
from .data import TinyStoriesDataset, create_dataloaders
from .trainer import Trainer

__all__ = [
    # Checkpointing
    'save_checkpoint',
    'load_checkpoint',
    'get_latest_checkpoint',

    # Logging
    'setup_logging',
    'log_metrics',
    'create_progress_bar',
    'print_training_header',
    'print_config_summary',

    # Data
    'TinyStoriesDataset',
    'create_dataloaders',

    # Training
    'Trainer',
]
