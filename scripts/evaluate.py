"""
Evaluate Trained Transformer Model

This script evaluates a trained model on the validation set,
computing metrics like perplexity and loss.

Perplexity is the primary metric for language models:
- Lower perplexity = better model
- Perplexity of 1 = perfect prediction
- Perplexity measures how "surprised" the model is by the validation data

Usage:
    # Evaluate best model
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt

    # Evaluate specific checkpoint
    python scripts/evaluate.py --checkpoint checkpoints/checkpoint_step_50000.pt

    # Evaluate on custom data
    python scripts/evaluate.py --checkpoint checkpoints/best_model.pt --data_path data/test_tokens.pt

Metrics Computed:
    - Average loss (cross-entropy)
    - Perplexity (exp(loss))
    - Tokens per second (inference speed)

References:
    - Perplexity: https://en.wikipedia.org/wiki/Perplexity
    - Language model evaluation: https://nlp.stanford.edu/~wcmac/papers/20050421-smoothing-tutorial.pdf
"""

import os
import sys
import argparse
import time
import math
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model import GPTModel
from scripts.utils import TinyStoriesDataset, load_checkpoint, AverageMeter
from torch.utils.data import DataLoader


def evaluate_model(
    model: GPTModel,
    dataloader: DataLoader,
    device: str,
    verbose: bool = True
) -> dict:
    """
    Evaluate model on a dataset.

    Args:
        model: The model to evaluate
        dataloader: DataLoader for evaluation data
        device: Device to evaluate on
        verbose: Whether to print progress

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    model.to(device)

    loss_meter = AverageMeter()
    total_tokens = 0
    start_time = time.time()

    with torch.no_grad():
        if verbose:
            pbar = tqdm(dataloader, desc='Evaluating')
        else:
            pbar = dataloader

        for batch in pbar:
            input_ids, target_ids = batch
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)

            # Forward pass
            logits, loss = model(input_ids, target_ids)

            # Update metrics
            batch_size = input_ids.size(0)
            loss_meter.update(loss.item(), batch_size)
            total_tokens += input_ids.numel()

            # Update progress bar
            if verbose and isinstance(pbar, tqdm):
                pbar.set_postfix({
                    'loss': f'{loss_meter.avg:.4f}',
                    'ppl': f'{math.exp(min(loss_meter.avg, 20)):.2f}'
                })

    # Compute final metrics
    elapsed_time = time.time() - start_time
    avg_loss = loss_meter.avg
    perplexity = math.exp(min(avg_loss, 20))  # Cap for numerical stability
    tokens_per_sec = total_tokens / elapsed_time

    metrics = {
        'loss': avg_loss,
        'perplexity': perplexity,
        'num_batches': len(dataloader),
        'total_tokens': total_tokens,
        'tokens_per_second': tokens_per_sec,
        'time_seconds': elapsed_time,
    }

    return metrics


def print_evaluation_results(metrics: dict, checkpoint_path: str):
    """
    Print evaluation results in a nice format.

    Args:
        metrics: Dictionary of evaluation metrics
        checkpoint_path: Path to the evaluated checkpoint
    """
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    print(f"\nCheckpoint: {checkpoint_path}")

    print("\nMetrics:")
    print(f"  Loss:                {metrics['loss']:.4f}")
    print(f"  Perplexity:          {metrics['perplexity']:.2f}")

    print("\nPerformance:")
    print(f"  Batches evaluated:   {metrics['num_batches']:,}")
    print(f"  Total tokens:        {metrics['total_tokens']:,}")
    print(f"  Tokens per second:   {metrics['tokens_per_second']:.0f}")
    print(f"  Evaluation time:     {metrics['time_seconds']:.1f} seconds")

    print("\nPerplexity Interpretation:")
    ppl = metrics['perplexity']
    if ppl < 10:
        interpretation = "Excellent - Model has learned the data very well"
    elif ppl < 20:
        interpretation = "Very good - Model is performing well"
    elif ppl < 50:
        interpretation = "Good - Model is learning"
    elif ppl < 100:
        interpretation = "Fair - Model needs more training"
    else:
        interpretation = "Poor - Model needs significant improvement"

    print(f"  {interpretation}")

    print("\n" + "=" * 70)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained transformer model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate best model
  python scripts/evaluate.py --checkpoint checkpoints/best_model.pt

  # Evaluate specific checkpoint
  python scripts/evaluate.py --checkpoint checkpoints/checkpoint_step_50000.pt

  # Evaluate on custom data
  python scripts/evaluate.py --checkpoint checkpoints/best_model.pt \\
      --data_path data/test_tokens.pt

Metrics:
  Loss:       Cross-entropy loss (lower is better)
  Perplexity: exp(loss), measures prediction quality (lower is better)

  Perplexity interpretation:
    <10:   Excellent
    10-20: Very good
    20-50: Good
    50+:   Needs improvement
        """
    )

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_path', type=str, default='./data/val_tokens.pt',
                       help='Path to evaluation data (default: ./data/val_tokens.pt)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation (default: 32)')
    parser.add_argument('--max_seq_len', type=int, default=1024,
                       help='Maximum sequence length (default: 1024)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu, default: auto-detect)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='DataLoader workers (default: 4)')

    args = parser.parse_args()

    # Auto-detect device
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    print(f"\nDevice: {args.device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Data: {args.data_path}")

    # Check if files exist
    if not os.path.exists(args.checkpoint):
        print(f"\n✗ Error: Checkpoint not found: {args.checkpoint}")
        return 1

    if not os.path.exists(args.data_path):
        print(f"\n✗ Error: Data file not found: {args.data_path}")
        print("\nPlease run: python scripts/prepare_data.py")
        return 1

    # Create dataset and dataloader
    print("\nLoading data...")
    try:
        dataset = TinyStoriesDataset(args.data_path, max_seq_len=args.max_seq_len)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(args.device == 'cuda')
        )
        print(f"✓ Loaded {len(dataset):,} sequences")
    except Exception as e:
        print(f"\n✗ Error loading data: {e}")
        return 1

    # Create model (we'll load the config from checkpoint)
    print("\nLoading model...")
    try:
        # First, load checkpoint to get model config
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)

        # Extract model config from checkpoint
        from model import ModelConfig

        config_dict = checkpoint.get('model_config')
        if config_dict is None:
            # Backwards compatibility: use default config if not saved in checkpoint
            print("⚠ Warning: Checkpoint does not contain model_config, using default configuration")
            print("  This may cause errors if the checkpoint was trained with different architecture")
            model_config = ModelConfig(
                vocab_size=50257,  # GPT-2 tokenizer vocab
                d_model=512,
                n_layers=6,
                n_heads=8,
                d_ff=2048,
                max_seq_len=1024,
                dropout=0.0  # No dropout for evaluation
            )
        else:
            # Create config from saved dict
            # Set dropout=0.0 for evaluation (overrides training dropout)
            config_dict['dropout'] = 0.0
            model_config = ModelConfig(**config_dict)
            print(f"✓ Loaded model config: d_model={model_config.d_model}, n_layers={model_config.n_layers}, n_heads={model_config.n_heads}")

        model = GPTModel(model_config)

        # Load weights (load_checkpoint now returns config as third element, but we already extracted it)
        step, loss, _ = load_checkpoint(
            args.checkpoint,
            model,
            device=args.device
        )

        print(f"✓ Loaded checkpoint from step {step}")

    except Exception as e:
        print(f"\n✗ Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Evaluate
    print("\nEvaluating...")
    try:
        metrics = evaluate_model(model, dataloader, args.device, verbose=True)
    except Exception as e:
        print(f"\n✗ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Print results
    print_evaluation_results(metrics, args.checkpoint)

    return 0


if __name__ == "__main__":
    exit(main())
