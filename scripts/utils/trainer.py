"""
Trainer Class for Transformer Training

This module contains the main training loop with all essential features:
- Mixed precision training (FP16/BF16)
- Gradient clipping
- Learning rate scheduling (warmup + cosine decay)
- Checkpointing
- Validation and logging

The Trainer class encapsulates all training logic, making it easy to
start training with minimal boilerplate code.

References:
    - PyTorch AMP: https://pytorch.org/docs/stable/amp.html
    - Learning rate warmup: "Accurate, Large Minibatch SGD" (Goyal et al., 2017)
    - Cosine annealing: "SGDR: Stochastic Gradient Descent with Warm Restarts" (Loshchilov & Hutter, 2016)
"""

import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from typing import Optional, Dict
from dataclasses import asdict

from .logging_utils import MetricsLogger, AverageMeter, create_progress_bar
from .checkpoint import save_checkpoint


class Trainer:
    """
    Complete training loop for transformer language models.

    This class handles:
    - Forward/backward passes with mixed precision
    - Gradient clipping and optimization
    - Learning rate scheduling
    - Checkpointing and logging
    - Validation

    Args:
        model: The transformer model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        config: Training configuration dictionary
        device: Device to train on ('cuda' or 'cpu')
        logger: MetricsLogger for logging

    Example:
        >>> from model import GPTModel, ModelConfig
        >>> from scripts.utils import Trainer, create_dataloaders, setup_logging
        >>>
        >>> # Setup
        >>> model = GPTModel(ModelConfig())
        >>> train_loader, val_loader = create_dataloaders(...)
        >>> logger = setup_logging()
        >>>
        >>> # Train
        >>> trainer = Trainer(model, train_loader, val_loader, config, 'cuda', logger)
        >>> trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        config: Dict,
        device: str,
        logger: MetricsLogger
    ):
        """Initialize the trainer."""
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = logger

        # Training hyperparameters
        self.max_steps = config.get('max_steps', 100_000)
        self.eval_interval = config.get('eval_interval', 1000)
        self.save_interval = config.get('save_interval', 5000)
        self.gradient_clip = config.get('gradient_clip', 1.0)
        self.checkpoint_dir = config.get('checkpoint_dir', 'checkpoints')

        # Initialize optimizer
        self.optimizer = self._create_optimizer()

        # Initialize learning rate scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision training (use bfloat16 if available, else float16)
        self.use_amp = config.get('use_amp', True) and device == 'cuda'
        self.scaler = GradScaler(enabled=self.use_amp)

        # Training state
        self.current_step = 0
        self.best_val_loss = float('inf')

        print("✓ Trainer initialized")
        print(f"  Device: {device}")
        print(f"  Mixed precision: {self.use_amp}")
        print(f"  Max steps: {self.max_steps:,}")
        print(f"  Gradient clip: {self.gradient_clip}")

    def _create_optimizer(self) -> AdamW:
        """
        Create AdamW optimizer with weight decay.

        AdamW is the standard optimizer for transformers. It separates
        weight decay from the gradient update, leading to better performance.

        Configuration:
            - Learning rate: Set by scheduler (starts at lr / warmup)
            - Betas: (0.9, 0.999) - standard for transformers
            - Weight decay: 0.1 - prevents overfitting
            - Epsilon: 1e-8 - numerical stability

        References:
            - "Decoupled Weight Decay Regularization" (Loshchilov & Hutter, 2017)
            - GPT-2/GPT-3 use AdamW with these settings
        """
        learning_rate = self.config.get('learning_rate', 3e-4)
        weight_decay = self.config.get('weight_decay', 0.1)

        return AdamW(
            self.model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay
        )

    def _create_scheduler(self) -> LambdaLR:
        """
        Create learning rate scheduler with warmup and cosine decay.

        Learning rate schedule:
        1. Warmup: Linear increase from 0 to max_lr (first warmup_steps)
        2. Cosine decay: Gradual decrease from max_lr to 0 (remaining steps)

        This schedule helps with:
        - Warmup: Stabilizes training at the beginning
        - Cosine decay: Smooth convergence at the end

        Mathematical formula:
            During warmup (step < warmup_steps):
                lr = max_lr * (step / warmup_steps)

            After warmup (step >= warmup_steps):
                progress = (step - warmup_steps) / (max_steps - warmup_steps)
                lr = max_lr * 0.5 * (1 + cos(π * progress))

        References:
            - Warmup: "Accurate, Large Minibatch SGD" (Goyal et al., 2017)
            - Cosine: "SGDR" (Loshchilov & Hutter, 2016)
        """
        warmup_steps = self.config.get('warmup_steps', 2000)
        max_steps = self.max_steps

        def lr_lambda(step):
            # Warmup phase
            if step < warmup_steps:
                return step / warmup_steps

            # Cosine decay phase
            progress = (step - warmup_steps) / (max_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return LambdaLR(self.optimizer, lr_lambda)

    def train_step(self, batch) -> Dict[str, float]:
        """
        Perform a single training step.

        This method:
        1. Moves batch to device
        2. Forward pass (with mixed precision if enabled)
        3. Backward pass and gradient clipping
        4. Optimizer step
        5. Learning rate scheduler step

        Args:
            batch: Tuple of (input_ids, target_ids)

        Returns:
            Dictionary of metrics (loss, learning rate, etc.)
        """
        self.model.train()

        # Move batch to device
        input_ids, target_ids = batch
        input_ids = input_ids.to(self.device)
        target_ids = target_ids.to(self.device)

        # Zero gradients
        self.optimizer.zero_grad()

        # Forward pass with mixed precision
        with autocast(self.device, enabled=self.use_amp):
            logits, loss = self.model(input_ids, target_ids)

        # Backward pass
        self.scaler.scale(loss).backward()

        # Gradient clipping (prevents exploding gradients)
        if self.gradient_clip > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)

        # Optimizer step
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # Learning rate scheduler step
        self.scheduler.step()

        # Compute metrics
        metrics = {
            'loss': loss.item(),
            'lr': self.optimizer.param_groups[0]['lr'],
            'perplexity': math.exp(min(loss.item(), 20))  # Cap for numerical stability
        }

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Run validation on the validation set.

        Computes average loss and perplexity on the validation data.

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        val_loss_meter = AverageMeter()

        pbar = create_progress_bar(self.val_loader, desc='Validation')
        for batch in pbar:
            input_ids, target_ids = batch
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)

            # Forward pass
            logits, loss = self.model(input_ids, target_ids)

            # Update meter
            val_loss_meter.update(loss.item(), input_ids.size(0))

            # Update progress bar
            pbar.set_postfix({'loss': f'{val_loss_meter.avg:.4f}'})

        metrics = {
            'loss': val_loss_meter.avg,
            'perplexity': math.exp(min(val_loss_meter.avg, 20))
        }

        return metrics

    def train(self, resume_from: Optional[str] = None):
        """
        Main training loop.

        Args:
            resume_from: Path to checkpoint to resume from (optional)

        Training process:
        1. Iterate through batches
        2. Perform training step
        3. Log metrics
        4. Validate periodically
        5. Save checkpoints
        6. Stop when max_steps reached
        """
        # Resume from checkpoint if provided
        if resume_from:
            from .checkpoint import load_checkpoint
            self.current_step, _ = load_checkpoint(
                resume_from, self.model, self.optimizer,
                self.scheduler, self.device
            )

        # Training loop
        epoch = 0
        while self.current_step < self.max_steps:
            epoch += 1
            pbar = create_progress_bar(
                self.train_loader,
                desc=f'Epoch {epoch}',
                total=min(len(self.train_loader), self.max_steps - self.current_step)
            )

            for batch in pbar:
                # Training step
                metrics = self.train_step(batch)
                self.current_step += 1

                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{metrics["loss"]:.4f}',
                    'lr': f'{metrics["lr"]:.2e}'
                })

                # Log metrics
                if self.current_step % 100 == 0:
                    self.logger.log_metrics(metrics, self.current_step, prefix='train/')

                # Validation
                if self.current_step % self.eval_interval == 0:
                    val_metrics = self.validate()
                    self.logger.log_metrics(val_metrics, self.current_step, prefix='val/')

                    # Save best model
                    is_best = val_metrics['loss'] < self.best_val_loss
                    if is_best:
                        self.best_val_loss = val_metrics['loss']

                    # Save checkpoint
                    save_checkpoint(
                        self.model, self.optimizer, self.scheduler,
                        self.current_step, val_metrics['loss'],
                        self.checkpoint_dir,
                        model_config=asdict(self.model.config),
                        is_best=is_best
                    )

                # Regular checkpoint
                if self.current_step % self.save_interval == 0:
                    save_checkpoint(
                        self.model, self.optimizer, self.scheduler,
                        self.current_step, metrics['loss'],
                        self.checkpoint_dir,
                        model_config=asdict(self.model.config)
                    )

                # Stop if max steps reached
                if self.current_step >= self.max_steps:
                    break

        print(f"\n✓ Training complete! Trained for {self.current_step:,} steps")
        print(f"✓ Best validation loss: {self.best_val_loss:.4f}")
