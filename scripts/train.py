"""
Train Transformer on TinyStories Dataset

This is the main training script that brings everything together:
- Model initialization
- Data loading
- Training loop with all features
- Checkpointing and logging

Usage:
    # Basic training with defaults
    python scripts/train.py

    # Custom configuration
    python scripts/train.py --batch_size 64 --n_layers 8 --d_model 768

    # Resume from checkpoint
    python scripts/train.py --resume checkpoints/checkpoint_step_50000.pt

Features:
    ✓ Mixed precision training (FP16/BF16)
    ✓ Gradient clipping
    ✓ Learning rate warmup + cosine decay
    ✓ Automatic checkpointing
    ✓ Tensorboard logging
    ✓ Validation and best model tracking

References:
    - TinyStories paper: https://arxiv.org/abs/2305.07759
    - GPT-2 training setup: https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
"""

import os
import sys
import argparse
import torch

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model import GPTModel, ModelConfig
from scripts.utils import (
    Trainer,
    create_dataloaders,
    setup_logging,
    print_training_header,
    print_config_summary
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train transformer on TinyStories",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train with default settings (6 layers, 512 dim)
  python scripts/train.py

  # Train larger model
  python scripts/train.py --n_layers 12 --d_model 768 --n_heads 12

  # Train smaller model (faster iteration)
  python scripts/train.py --n_layers 4 --d_model 256 --n_heads 4

  # Resume training from checkpoint
  python scripts/train.py --resume checkpoints/checkpoint_step_50000.pt

  # Custom hyperparameters
  python scripts/train.py --batch_size 64 --learning_rate 1e-4 --max_steps 200000

Hardware Recommendations:
  - GPU with 8GB+ VRAM: Default settings should work
  - GPU with 4GB VRAM: Reduce batch_size to 16 or d_model to 256
  - CPU only: Reduce batch_size to 8 and use smaller model

Training Time (approximate, on RTX 3090):
  - 100K steps: ~12 hours (default config)
  - Full training (until convergence): ~24-48 hours
        """
    )

    # Model architecture
    model_group = parser.add_argument_group('Model Architecture')
    model_group.add_argument('--vocab_size', type=int, default=50257,
                            help='Vocabulary size (GPT-2 tokenizer: 50257)')
    model_group.add_argument('--d_model', type=int, default=512,
                            help='Model dimension (default: 512)')
    model_group.add_argument('--n_layers', type=int, default=6,
                            help='Number of transformer layers (default: 6)')
    model_group.add_argument('--n_heads', type=int, default=8,
                            help='Number of attention heads (default: 8)')
    model_group.add_argument('--d_ff', type=int, default=2048,
                            help='FFN dimension (default: 2048, 4x d_model)')
    model_group.add_argument('--max_seq_len', type=int, default=1024,
                            help='Maximum sequence length (default: 1024)')
    model_group.add_argument('--dropout', type=float, default=0.1,
                            help='Dropout probability (default: 0.1)')

    # Training hyperparameters
    train_group = parser.add_argument_group('Training Hyperparameters')
    train_group.add_argument('--batch_size', type=int, default=32,
                            help='Batch size (default: 32)')
    train_group.add_argument('--learning_rate', type=float, default=3e-4,
                            help='Learning rate (default: 3e-4)')
    train_group.add_argument('--weight_decay', type=float, default=0.1,
                            help='Weight decay (default: 0.1)')
    train_group.add_argument('--max_steps', type=int, default=100000,
                            help='Maximum training steps (default: 100000)')
    train_group.add_argument('--warmup_steps', type=int, default=2000,
                            help='Warmup steps (default: 2000)')
    train_group.add_argument('--gradient_clip', type=float, default=1.0,
                            help='Gradient clipping (default: 1.0)')

    # Data
    data_group = parser.add_argument_group('Data')
    data_group.add_argument('--data_dir', type=str, default='./data',
                           help='Data directory (default: ./data)')
    data_group.add_argument('--num_workers', type=int, default=4,
                           help='DataLoader workers (default: 4)')

    # Checkpointing and logging
    checkpoint_group = parser.add_argument_group('Checkpointing & Logging')
    checkpoint_group.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                                 help='Checkpoint directory (default: ./checkpoints)')
    checkpoint_group.add_argument('--log_dir', type=str, default='./runs',
                                 help='Tensorboard log directory (default: ./runs)')
    checkpoint_group.add_argument('--eval_interval', type=int, default=1000,
                                 help='Validation interval (default: 1000)')
    checkpoint_group.add_argument('--save_interval', type=int, default=5000,
                                 help='Checkpoint save interval (default: 5000)')
    checkpoint_group.add_argument('--experiment_name', type=str, default=None,
                                 help='Experiment name for logging')

    # Resume training
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')

    # Device
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu, default: auto-detect)')
    parser.add_argument('--no_amp', action='store_true',
                       help='Disable mixed precision training')

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    # Print header
    print_training_header()

    # Auto-detect device if not specified
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"Device: {args.device}")
    if args.device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # Create model configuration
    model_config = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout
    )

    # Create model
    print("Initializing model...")
    model = GPTModel(model_config)

    # Print configuration
    config_dict = {
        'vocab_size': args.vocab_size,
        'd_model': args.d_model,
        'n_layers': args.n_layers,
        'n_heads': args.n_heads,
        'd_ff': args.d_ff,
        'max_seq_len': args.max_seq_len,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'max_steps': args.max_steps,
        'warmup_steps': args.warmup_steps,
        'gradient_clip': args.gradient_clip,
    }
    print_config_summary(config_dict)

    # Create dataloaders
    print("Loading data...")
    train_data_path = os.path.join(args.data_dir, 'train_tokens.pt')
    val_data_path = os.path.join(args.data_dir, 'val_tokens.pt')

    if not os.path.exists(train_data_path):
        print(f"\n✗ Error: Training data not found at {train_data_path}")
        print("\nPlease run the following scripts first:")
        print("  1. python scripts/download_data.py")
        print("  2. python scripts/prepare_data.py")
        return 1

    try:
        train_loader, val_loader = create_dataloaders(
            train_data_path,
            val_data_path,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            num_workers=args.num_workers,
            pin_memory=(args.device == 'cuda')
        )
    except Exception as e:
        print(f"\n✗ Error loading data: {e}")
        return 1

    print(f"✓ Training batches: {len(train_loader):,}")
    print(f"✓ Validation batches: {len(val_loader):,}")

    # Setup logging
    experiment_name = args.experiment_name or f"gpt_d{args.d_model}_l{args.n_layers}"
    logger = setup_logging(args.log_dir, experiment_name)

    # Create training configuration
    training_config = {
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'max_steps': args.max_steps,
        'warmup_steps': args.warmup_steps,
        'gradient_clip': args.gradient_clip,
        'eval_interval': args.eval_interval,
        'save_interval': args.save_interval,
        'checkpoint_dir': args.checkpoint_dir,
        'use_amp': not args.no_amp,
    }

    # Create trainer
    print("\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=training_config,
        device=args.device,
        logger=logger
    )

    # Start training
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    print("\nView training progress:")
    print(f"  tensorboard --logdir {args.log_dir}")
    print("  Then open: http://localhost:6006")
    print()

    try:
        trainer.train(resume_from=args.resume)

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print(f"✓ Progress saved to {args.checkpoint_dir}")
        print("✓ Resume with: python scripts/train.py --resume <checkpoint_path>")

    except Exception as e:
        print(f"\n✗ Training error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        logger.close()

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\n✓ Checkpoints saved to: {args.checkpoint_dir}")
    print(f"✓ Logs saved to: {args.log_dir}")
    print("\nNext steps:")
    print(f"  1. Evaluate: python scripts/evaluate.py --checkpoint {args.checkpoint_dir}/best_model.pt")
    print(f"  2. Generate: python scripts/generate.py --checkpoint {args.checkpoint_dir}/best_model.pt")

    return 0


if __name__ == "__main__":
    exit(main())
