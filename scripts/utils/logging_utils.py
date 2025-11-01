"""
Logging and Metrics Tracking

This module provides utilities for logging training metrics, creating progress bars,
and setting up tensorboard visualization.

Key Features:
    - Tensorboard integration for metric visualization
    - Progress bars with tqdm
    - Structured logging with timestamps
    - Metric aggregation and reporting

References:
    - Tensorboard: https://www.tensorflow.org/tensorboard
    - tqdm: https://github.com/tqdm/tqdm
"""

import os
from datetime import datetime
from typing import Dict, Optional, Any

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


class MetricsLogger:
    """
    Logger for training metrics with tensorboard integration.

    This class handles all logging for training, including:
    - Tensorboard metrics (loss, learning rate, etc.)
    - Console output with timestamps
    - Metric aggregation (moving averages)

    Args:
        log_dir: Directory for tensorboard logs
        experiment_name: Name of the experiment (creates subdirectory)

    Example:
        >>> logger = MetricsLogger('runs/', 'my_experiment')
        >>> logger.log_metrics({'loss': 2.5, 'lr': 3e-4}, step=1000)
        >>> logger.close()

    Tensorboard Usage:
        After logging, view metrics with:
        $ tensorboard --logdir runs/
        Then open http://localhost:6006 in your browser
    """

    def __init__(self, log_dir: str = 'runs/', experiment_name: Optional[str] = None):
        """
        Initialize the metrics logger.

        Args:
            log_dir: Base directory for all tensorboard logs
            experiment_name: Name for this experiment (creates timestamped subdirectory)
        """
        # Create timestamped experiment directory
        if experiment_name is None:
            experiment_name = 'experiment'

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_dir = os.path.join(log_dir, f'{experiment_name}_{timestamp}')

        # Create tensorboard writer
        self.writer = SummaryWriter(self.log_dir)

        print(f"Logging to {self.log_dir}")
        print(f"View metrics: tensorboard --logdir {log_dir}")

    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ''):
        """
        Log metrics to tensorboard and console.

        Args:
            metrics: Dictionary of metric names and values
            step: Current training step
            prefix: Prefix for metric names (e.g., 'train/' or 'val/')

        Example:
            >>> logger.log_metrics({
            ...     'loss': 2.5,
            ...     'perplexity': 12.18,
            ...     'lr': 3e-4
            ... }, step=1000, prefix='train/')
        """
        for name, value in metrics.items():
            full_name = f'{prefix}{name}' if prefix else name
            self.writer.add_scalar(full_name, value, step)

    def log_text(self, tag: str, text: str, step: int):
        """
        Log text to tensorboard (useful for generated samples).

        Args:
            tag: Name for the text (e.g., 'generated_text')
            text: The text content
            step: Current training step

        Example:
            >>> logger.log_text('generated', "Once upon a time...", step=1000)
        """
        self.writer.add_text(tag, text, step)

    def log_model_graph(self, model: torch.nn.Module, input_sample: torch.Tensor):
        """
        Log the model architecture graph to tensorboard.

        This creates a visualization of the model's computational graph.

        Args:
            model: The model to visualize
            input_sample: Sample input tensor (used to trace the graph)

        Example:
            >>> sample_input = torch.randint(0, 10000, (1, 128))
            >>> logger.log_model_graph(model, sample_input)
        """
        try:
            self.writer.add_graph(model, input_sample)
        except Exception as e:
            print(f"Warning: Could not log model graph: {e}")

    def close(self):
        """Close the tensorboard writer."""
        self.writer.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def setup_logging(log_dir: str = 'runs/', experiment_name: Optional[str] = None) -> MetricsLogger:
    """
    Set up logging for training.

    Convenience function to create a MetricsLogger with standard settings.

    Args:
        log_dir: Directory for logs
        experiment_name: Name of the experiment

    Returns:
        Configured MetricsLogger instance

    Example:
        >>> logger = setup_logging('runs/', 'gpt_tinystories')
        >>> # Train...
        >>> logger.close()
    """
    return MetricsLogger(log_dir, experiment_name)


def create_progress_bar(iterable, desc: str = '', total: Optional[int] = None, **kwargs):
    """
    Create a tqdm progress bar with consistent styling.

    This wraps tqdm to provide consistent progress bar styling across
    all training scripts.

    Args:
        iterable: Iterable to wrap (e.g., dataloader)
        desc: Description text to show
        total: Total number of iterations (if not inferrable from iterable)
        **kwargs: Additional arguments passed to tqdm

    Returns:
        tqdm progress bar

    Example:
        >>> for batch in create_progress_bar(dataloader, desc='Training'):
        ...     # Process batch
        ...     pass

    Progress bar format:
        Training: 100%|██████████| 1000/1000 [00:30<00:00, 33.33it/s, loss=2.5]

    Updating the bar with metrics:
        >>> pbar = create_progress_bar(dataloader, desc='Training')
        >>> for batch in pbar:
        ...     loss = train_step(batch)
        ...     pbar.set_postfix({'loss': f'{loss:.4f}'})
    """
    # Default tqdm settings for consistent look
    defaults = {
        'ncols': 100,           # Width of progress bar
        'leave': True,          # Keep bar after completion
        'dynamic_ncols': True,  # Auto-adjust to terminal width
    }
    defaults.update(kwargs)

    return tqdm(iterable, desc=desc, total=total, **defaults)


def log_metrics(
    logger: MetricsLogger,
    metrics: Dict[str, float],
    step: int,
    prefix: str = '',
    console: bool = True
):
    """
    Log metrics to tensorboard and optionally print to console.

    This is a convenience function that logs to tensorboard and
    also prints metrics to the console in a readable format.

    Args:
        logger: MetricsLogger instance
        metrics: Dictionary of metrics to log
        step: Current training step
        prefix: Prefix for metric names
        console: Whether to also print to console

    Example:
        >>> log_metrics(logger, {
        ...     'loss': 2.5,
        ...     'perplexity': 12.18,
        ...     'lr': 3e-4
        ... }, step=1000, prefix='train/', console=True)
        [Step 1000] train/loss: 2.5000 | train/perplexity: 12.18 | train/lr: 0.0003
    """
    # Log to tensorboard
    logger.log_metrics(metrics, step, prefix)

    # Print to console
    if console:
        timestamp = datetime.now().strftime('%H:%M:%S')
        metrics_str = ' | '.join([f'{k}: {v:.4f}' if isinstance(v, float) else f'{k}: {v}'
                                   for k, v in metrics.items()])
        print(f'[{timestamp}] [Step {step}] {prefix}{metrics_str}')


def print_training_header():
    """
    Print a nice header at the start of training.

    Example output:
        ╔═══════════════════════════════════════════════════════════╗
        ║           TRAINING CUSTOM TRANSFORMER MODEL               ║
        ║              TinyStories Dataset                          ║
        ╚═══════════════════════════════════════════════════════════╝
    """
    print("\n")
    print("╔" + "═" * 63 + "╗")
    print("║" + " " * 12 + "TRAINING CUSTOM TRANSFORMER MODEL" + " " * 17 + "║")
    print("║" + " " * 18 + "TinyStories Dataset" + " " * 26 + "║")
    print("╚" + "═" * 63 + "╝")
    print("\n")


def print_config_summary(config: Dict[str, Any]):
    """
    Print a summary of the training configuration.

    Args:
        config: Dictionary of configuration parameters

    Example:
        >>> config = {
        ...     'batch_size': 32,
        ...     'd_model': 512,
        ...     'n_layers': 6,
        ...     'learning_rate': 3e-4
        ... }
        >>> print_config_summary(config)
    """
    print("=" * 65)
    print("TRAINING CONFIGURATION")
    print("=" * 65)

    # Group related configs
    model_keys = ['vocab_size', 'd_model', 'n_layers', 'n_heads', 'd_ff', 'max_seq_len']
    training_keys = ['batch_size', 'learning_rate', 'max_steps', 'warmup_steps', 'gradient_clip']
    other_keys = [k for k in config.keys() if k not in model_keys + training_keys]

    # Print model config
    if any(k in config for k in model_keys):
        print("\nModel Architecture:")
        for key in model_keys:
            if key in config:
                print(f"  {key:20s}: {config[key]}")

    # Print training config
    if any(k in config for k in training_keys):
        print("\nTraining Settings:")
        for key in training_keys:
            if key in config:
                print(f"  {key:20s}: {config[key]}")

    # Print other config
    if other_keys:
        print("\nOther Settings:")
        for key in other_keys:
            print(f"  {key:20s}: {config[key]}")

    print("=" * 65)
    print()


class AverageMeter:
    """
    Computes and stores the average and current value of metrics.

    Useful for tracking metrics over multiple batches.

    Example:
        >>> loss_meter = AverageMeter()
        >>> for batch in dataloader:
        ...     loss = compute_loss(batch)
        ...     loss_meter.update(loss.item(), batch_size)
        >>> print(f"Average loss: {loss_meter.avg:.4f}")
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all statistics."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1):
        """
        Update the meter with a new value.

        Args:
            val: New value to add
            n: Weight of this value (typically batch size)
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0

    def __str__(self):
        return f'{self.avg:.4f}'
