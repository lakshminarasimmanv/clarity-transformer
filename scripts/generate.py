"""
Generate Text from Trained Transformer

This script loads a trained model and generates text using various sampling strategies.

Sampling Strategies:
    - Greedy: Always pick the most likely token (deterministic)
    - Top-k: Sample from the k most likely tokens
    - Temperature: Control randomness (lower = more focused, higher = more creative)

Usage:
    # Interactive generation
    python scripts/generate.py --checkpoint checkpoints/best_model.pt

    # Generate from prompt
    python scripts/generate.py --checkpoint checkpoints/best_model.pt \\
        --prompt "Once upon a time"

    # Creative generation (high temperature, large top-k)
    python scripts/generate.py --checkpoint checkpoints/best_model.pt \\
        --prompt "The little girl" --temperature 1.2 --top_k 100

    # Focused generation (low temperature, small top-k)
    python scripts/generate.py --checkpoint checkpoints/best_model.pt \\
        --prompt "The little girl" --temperature 0.7 --top_k 40

References:
    - Temperature sampling: "The Curious Case of Neural Text Degeneration" (Holtzman et al., 2019)
    - Top-k sampling: Used in GPT-2, GPT-3, etc.
"""

import os
import sys
import argparse
import torch
from transformers import GPT2TokenizerFast

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model import GPTModel, ModelConfig
from scripts.utils import load_checkpoint


def generate_text(
    model: GPTModel,
    tokenizer: GPT2TokenizerFast,
    prompt: str,
    max_length: int = 200,
    temperature: float = 1.0,
    top_k: int = 50,
    device: str = 'cpu'
) -> str:
    """
    Generate text from a prompt.

    Args:
        model: Trained GPTModel
        tokenizer: Tokenizer (GPT-2)
        prompt: Starting text
        max_length: Maximum total length (prompt + generated)
        temperature: Sampling temperature (default: 1.0)
        top_k: Top-k filtering (default: 50)
        device: Device to run on

    Returns:
        Generated text (including prompt)
    """
    model.eval()
    model.to(device)

    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)

    # Generate
    with torch.no_grad():
        generated = model.generate(
            input_ids,
            max_new_tokens=max_length - input_ids.size(1),
            temperature=temperature,
            top_k=top_k
        )

    # Decode
    text = tokenizer.decode(generated[0], skip_special_tokens=True)

    return text


def interactive_generation(
    model: GPTModel,
    tokenizer: GPT2TokenizerFast,
    device: str,
    default_temperature: float = 1.0,
    default_top_k: int = 50,
    default_max_length: int = 200
):
    """
    Interactive text generation loop.

    Args:
        model: Trained model
        tokenizer: GPT-2 tokenizer
        device: Device to run on
        default_temperature: Default temperature
        default_top_k: Default top-k
        default_max_length: Default max length
    """
    print("\n" + "=" * 70)
    print("INTERACTIVE TEXT GENERATION")
    print("=" * 70)

    print("\nCommands:")
    print("  [text]          Generate from text prompt")
    print("  /temp <value>   Set temperature (0.1-2.0)")
    print("  /topk <value>   Set top-k (1-100)")
    print("  /length <value> Set max length")
    print("  /settings       Show current settings")
    print("  /quit or /exit  Exit")

    print("\nCurrent settings:")
    print(f"  Temperature: {default_temperature}")
    print(f"  Top-k: {default_top_k}")
    print(f"  Max length: {default_max_length}")

    temperature = default_temperature
    top_k = default_top_k
    max_length = default_max_length

    print("\n" + "-" * 70)

    while True:
        try:
            prompt = input("\n> ").strip()

            if not prompt:
                continue

            # Handle commands
            if prompt.startswith('/'):
                parts = prompt.split()
                command = parts[0].lower()

                if command in ['/quit', '/exit']:
                    print("\nGoodbye!")
                    break

                elif command == '/settings':
                    print("\nCurrent settings:")
                    print(f"  Temperature: {temperature}")
                    print(f"  Top-k: {top_k}")
                    print(f"  Max length: {max_length}")

                elif command == '/temp' and len(parts) > 1:
                    try:
                        temperature = float(parts[1])
                        print(f"✓ Temperature set to {temperature}")
                    except ValueError:
                        print("✗ Invalid temperature value")

                elif command == '/topk' and len(parts) > 1:
                    try:
                        top_k = int(parts[1])
                        print(f"✓ Top-k set to {top_k}")
                    except ValueError:
                        print("✗ Invalid top-k value")

                elif command == '/length' and len(parts) > 1:
                    try:
                        max_length = int(parts[1])
                        print(f"✓ Max length set to {max_length}")
                    except ValueError:
                        print("✗ Invalid length value")

                else:
                    print("✗ Unknown command")

                continue

            # Generate text
            print("\nGenerating...")
            try:
                generated = generate_text(
                    model, tokenizer, prompt,
                    max_length=max_length,
                    temperature=temperature,
                    top_k=top_k,
                    device=device
                )

                print("\n" + "-" * 70)
                print(generated)
                print("-" * 70)

            except Exception as e:
                print(f"\n✗ Generation error: {e}")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break

        except EOFError:
            print("\n\nGoodbye!")
            break


def main():
    """Main generation function."""
    parser = argparse.ArgumentParser(
        description="Generate text from trained transformer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python scripts/generate.py --checkpoint checkpoints/best_model.pt

  # Generate from prompt
  python scripts/generate.py --checkpoint checkpoints/best_model.pt \\
      --prompt "Once upon a time"

  # Focused generation (more predictable)
  python scripts/generate.py --checkpoint checkpoints/best_model.pt \\
      --prompt "The cat" --temperature 0.7 --top_k 40

  # Creative generation (more diverse)
  python scripts/generate.py --checkpoint checkpoints/best_model.pt \\
      --prompt "In a magical forest" --temperature 1.2 --top_k 100

Temperature Guide:
  0.5-0.7:  Focused, predictable (good for factual text)
  0.8-1.0:  Balanced (default)
  1.1-1.5:  Creative, diverse (good for stories)
  1.5+:     Very creative but may be incoherent

Top-k Guide:
  10-30:  Focused (less diversity)
  40-60:  Balanced (default: 50)
  70-100: Diverse (more creative)
        """
    )

    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--prompt', type=str, default=None,
                       help='Text prompt (if not provided, enters interactive mode)')
    parser.add_argument('--max_length', type=int, default=200,
                       help='Maximum generation length (default: 200)')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Sampling temperature (default: 1.0)')
    parser.add_argument('--top_k', type=int, default=50,
                       help='Top-k sampling (default: 50)')
    parser.add_argument('--num_samples', type=int, default=1,
                       help='Number of samples to generate (default: 1)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu, default: auto-detect)')
    parser.add_argument('--tokenizer_path', type=str, default='./data/tokenizer',
                       help='Path to tokenizer (default: ./data/tokenizer)')

    args = parser.parse_args()

    # Auto-detect device
    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("=" * 70)
    print("TEXT GENERATION")
    print("=" * 70)
    print(f"\nDevice: {args.device}")
    print(f"Checkpoint: {args.checkpoint}")

    # Check if checkpoint exists
    if not os.path.exists(args.checkpoint):
        print(f"\n✗ Error: Checkpoint not found: {args.checkpoint}")
        return 1

    # Load tokenizer
    print("\nLoading tokenizer...")
    try:
        if os.path.exists(args.tokenizer_path):
            tokenizer = GPT2TokenizerFast.from_pretrained(args.tokenizer_path)
        else:
            print(f"Tokenizer not found at {args.tokenizer_path}, using GPT-2 from HuggingFace...")
            tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

        print(f"✓ Tokenizer loaded (vocab size: {len(tokenizer):,})")
    except Exception as e:
        print(f"\n✗ Error loading tokenizer: {e}")
        return 1

    # Load model
    print("\nLoading model...")
    try:
        # Load checkpoint to get model config
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)

        # Extract model config from checkpoint
        config_dict = checkpoint.get('model_config')
        if config_dict is None:
            # Backwards compatibility: use default config if not saved in checkpoint
            print("⚠ Warning: Checkpoint does not contain model_config, using default configuration")
            print("  This may cause errors if the checkpoint was trained with different architecture")
            model_config = ModelConfig(
                vocab_size=len(tokenizer),
                d_model=512,
                n_layers=6,
                n_heads=8,
                d_ff=2048,
                max_seq_len=1024,
                dropout=0.0  # No dropout for generation
            )
        else:
            # Create config from saved dict
            # Set dropout=0.0 for generation (overrides training dropout)
            config_dict['dropout'] = 0.0
            # Update vocab_size to match tokenizer (in case it changed)
            config_dict['vocab_size'] = len(tokenizer)
            model_config = ModelConfig(**config_dict)
            print(f"✓ Loaded model config: d_model={model_config.d_model}, n_layers={model_config.n_layers}, n_heads={model_config.n_heads}")

        model = GPTModel(model_config)

        # Load checkpoint weights (load_checkpoint now returns config as third element, but we already extracted it)
        step, loss, _ = load_checkpoint(
            args.checkpoint,
            model,
            device=args.device
        )

        print(f"✓ Loaded checkpoint from step {step}")

    except Exception as e:
        print(f"\n✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Generate
    if args.prompt is None:
        # Interactive mode
        interactive_generation(
            model, tokenizer, args.device,
            default_temperature=args.temperature,
            default_top_k=args.top_k,
            default_max_length=args.max_length
        )
    else:
        # Single generation mode
        print(f"\nPrompt: \"{args.prompt}\"")
        print(f"Settings: temperature={args.temperature}, top_k={args.top_k}, max_length={args.max_length}")

        print("\n" + "=" * 70)
        print("GENERATED TEXT")
        print("=" * 70)

        for i in range(args.num_samples):
            if args.num_samples > 1:
                print(f"\n--- Sample {i+1}/{args.num_samples} ---")

            try:
                generated = generate_text(
                    model, tokenizer, args.prompt,
                    max_length=args.max_length,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    device=args.device
                )

                print(f"\n{generated}")

            except Exception as e:
                print(f"\n✗ Generation error: {e}")
                import traceback
                traceback.print_exc()

        print("\n" + "=" * 70)

    return 0


if __name__ == "__main__":
    exit(main())
