"""
Checkpoint Management for Training

This module handles saving and loading model checkpoints during training.
Checkpoints include model weights, optimizer state, and training progress.

Key Features:
    - Save complete training state (model, optimizer, scheduler, step count)
    - Resume training from checkpoint
    - Keep best model based on validation metrics
    - Automatic cleanup of old checkpoints

References:
    - PyTorch Saving & Loading Models: https://pytorch.org/tutorials/beginner/saving_loading_models.html
"""

import os
import glob
import torch
from typing import Dict, Optional, Tuple


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    step: int,
    loss: float,
    checkpoint_dir: str,
    model_config: Optional[Dict] = None,
    is_best: bool = False,
    keep_last_n: int = 3
) -> str:
    """
    Save a training checkpoint with complete state.

    A checkpoint contains everything needed to resume training:
    - Model state dict (weights and biases)
    - Model configuration (architecture parameters)
    - Optimizer state dict (momentum, learning rates, etc.)
    - Scheduler state dict (current step in schedule)
    - Training metadata (step count, loss)

    Args:
        model: The transformer model
        optimizer: The optimizer (typically AdamW)
        scheduler: Learning rate scheduler (optional)
        step: Current training step
        loss: Current training loss
        checkpoint_dir: Directory to save checkpoints
        model_config: Model configuration dict (d_model, n_layers, etc.)
        is_best: Whether this is the best model so far (saves separately)
        keep_last_n: Number of recent checkpoints to keep (saves space)

    Returns:
        Path to the saved checkpoint file

    Example:
        >>> checkpoint_path = save_checkpoint(
        ...     model, optimizer, scheduler,
        ...     step=10000, loss=2.5,
        ...     checkpoint_dir='checkpoints/',
        ...     is_best=False
        ... )
        >>> print(f"Saved checkpoint to {checkpoint_path}")

    File naming:
        - Regular checkpoints: checkpoint_step_{step}.pt
        - Best checkpoint: best_model.pt

    Checkpoint cleanup:
        Keeps only the last N checkpoints to save disk space.
        Best model is never deleted.
    """
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Prepare checkpoint dictionary
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'model_config': model_config,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'loss': loss,
    }

    # Save regular checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_step_{step}.pt')
    torch.save(checkpoint, checkpoint_path)

    # Save best model separately
    if is_best:
        best_path = os.path.join(checkpoint_dir, 'best_model.pt')
        torch.save(checkpoint, best_path)
        print(f"✓ Saved best model to {best_path} (loss: {loss:.4f})")

    # Clean up old checkpoints (keep last N)
    if keep_last_n > 0:
        _cleanup_old_checkpoints(checkpoint_dir, keep_last_n)

    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    device: str = 'cpu'
) -> Tuple[int, float, Optional[Dict]]:
    """
    Load a checkpoint and restore training state.

    This function loads all saved state and restores the model,
    optimizer, and scheduler to their saved states.

    Args:
        checkpoint_path: Path to the checkpoint file
        model: Model to load weights into
        optimizer: Optimizer to restore state (optional, for resuming training)
        scheduler: Scheduler to restore state (optional, for resuming training)
        device: Device to load tensors to ('cpu' or 'cuda')

    Returns:
        Tuple of (step, loss, model_config) from the checkpoint
        model_config will be None if not present in checkpoint (backwards compatibility)

    Example:
        >>> # Resume training
        >>> step, loss, config = load_checkpoint(
        ...     'checkpoints/checkpoint_step_10000.pt',
        ...     model, optimizer, scheduler,
        ...     device='cuda'
        ... )
        >>> print(f"Resumed from step {step}, loss {loss:.4f}")

        >>> # Load for inference (no optimizer/scheduler)
        >>> step, loss, config = load_checkpoint(
        ...     'checkpoints/best_model.pt',
        ...     model,
        ...     device='cuda'
        ... )

    Note:
        When loading for inference only, you can omit optimizer and scheduler.
        The function will only restore model weights in that case.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint from {checkpoint_path}...")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Restore model weights
    model.load_state_dict(checkpoint['model_state_dict'])

    # Restore optimizer state (if provided and resuming training)
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Restore scheduler state (if provided and resuming training)
    if scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    step = checkpoint.get('step', 0)
    loss = checkpoint.get('loss', float('inf'))
    model_config = checkpoint.get('model_config', None)

    print(f"✓ Loaded checkpoint from step {step} (loss: {loss:.4f})")

    return step, loss, model_config


def get_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Find the most recent checkpoint in a directory.

    Useful for automatically resuming training from the latest checkpoint.

    Args:
        checkpoint_dir: Directory containing checkpoints

    Returns:
        Path to the latest checkpoint, or None if no checkpoints found

    Example:
        >>> latest = get_latest_checkpoint('checkpoints/')
        >>> if latest:
        ...     step, loss = load_checkpoint(latest, model, optimizer)
        ...     print(f"Resuming from step {step}")
        ... else:
        ...     print("No checkpoint found, starting from scratch")

    Implementation:
        Finds all files matching 'checkpoint_step_*.pt' and returns
        the one with the highest step number.
    """
    if not os.path.exists(checkpoint_dir):
        return None

    # Find all checkpoint files
    pattern = os.path.join(checkpoint_dir, 'checkpoint_step_*.pt')
    checkpoints = glob.glob(pattern)

    if not checkpoints:
        return None

    # Extract step numbers and find the maximum
    # Filename format: checkpoint_step_{step}.pt
    def extract_step(path):
        filename = os.path.basename(path)
        step_str = filename.replace('checkpoint_step_', '').replace('.pt', '')
        return int(step_str)

    latest = max(checkpoints, key=extract_step)
    return latest


def _cleanup_old_checkpoints(checkpoint_dir: str, keep_last_n: int):
    """
    Remove old checkpoints, keeping only the most recent N.

    This prevents checkpoints from filling up disk space during long training runs.
    The best_model.pt is never deleted.

    Args:
        checkpoint_dir: Directory containing checkpoints
        keep_last_n: Number of recent checkpoints to keep

    Implementation:
        1. Find all checkpoint_step_*.pt files
        2. Sort by step number
        3. Delete all except the most recent N
    """
    pattern = os.path.join(checkpoint_dir, 'checkpoint_step_*.pt')
    checkpoints = glob.glob(pattern)

    if len(checkpoints) <= keep_last_n:
        return  # Nothing to clean up

    # Sort checkpoints by step number
    def extract_step(path):
        filename = os.path.basename(path)
        step_str = filename.replace('checkpoint_step_', '').replace('.pt', '')
        return int(step_str)

    checkpoints.sort(key=extract_step)

    # Delete old checkpoints (keep last N)
    to_delete = checkpoints[:-keep_last_n]
    for checkpoint_path in to_delete:
        try:
            os.remove(checkpoint_path)
        except OSError as e:
            print(f"Warning: Failed to delete {checkpoint_path}: {e}")
