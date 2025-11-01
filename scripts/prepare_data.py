"""
Prepare and Tokenize TinyStories Dataset

This script tokenizes the TinyStories dataset using GPT-2's tokenizer
and saves the tokenized data for efficient training.

Process:
    1. Load raw TinyStories dataset
    2. Initialize GPT-2 tokenizer (50,257 vocab)
    3. Tokenize all stories
    4. Save tokenized data as .pt files

Output:
    - data/train_tokens.pt: Tokenized training data
    - data/val_tokens.pt: Tokenized validation data
    - data/tokenizer/: Cached tokenizer

Why GPT-2 Tokenizer:
    - Proven vocabulary (50,257 tokens)
    - BPE encoding handles rare words well
    - Same as used in many LLMs (GPT-2, GPT-3, etc.)
    - Can switch to custom tokenizer later

Usage:
    python scripts/prepare_data.py

References:
    - GPT-2 tokenizer: https://huggingface.co/gpt2
    - BPE: "Neural Machine Translation of Rare Words with Subword Units" (Sennrich et al., 2016)
"""

import os
import argparse
import torch
from datasets import load_dataset
from transformers import GPT2TokenizerFast
from tqdm import tqdm


def tokenize_dataset(
    cache_dir: str = "./data",
    subset: str = "full",
    max_length: int = 1024
):
    """
    Tokenize TinyStories dataset and save to disk.

    Args:
        cache_dir: Directory containing the downloaded dataset
        subset: Which subset to use ('full', '1M', '100K')
        max_length: Maximum sequence length (longer stories are truncated)

    Process:
        1. Load dataset from cache
        2. Load GPT-2 tokenizer
        3. Tokenize all stories
        4. Concatenate all tokens into a single sequence
        5. Save to .pt files

    Returns:
        Dictionary with train and validation token counts
    """
    print("=" * 70)
    print("TOKENIZING TINYSTORIES DATASET")
    print("=" * 70)

    # Load dataset
    print(f"\nLoading dataset from {cache_dir}...")

    dataset_map = {
        'full': 'roneneldan/TinyStories',
        '1M': 'roneneldan/TinyStories-1M',
        '100K': 'roneneldan/TinyStories-100K'
    }

    dataset_name = dataset_map.get(subset, 'roneneldan/TinyStories')

    try:
        dataset = load_dataset(
            dataset_name,
            cache_dir=cache_dir,
            trust_remote_code=False
        )
    except Exception as e:
        print(f"\n✗ Error loading dataset: {e}")
        print("\nPlease run: python scripts/download_data.py first")
        return None

    print(f"✓ Loaded {len(dataset['train']):,} training stories")
    if 'validation' in dataset:
        print(f"✓ Loaded {len(dataset['validation']):,} validation stories")

    # Load tokenizer
    print("\nLoading GPT-2 tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')

    # GPT-2 tokenizer doesn't have a pad token, so we set EOS as pad
    tokenizer.pad_token = tokenizer.eos_token

    print("✓ Tokenizer loaded")
    print(f"  Vocabulary size: {len(tokenizer):,}")
    print(f"  EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")

    # Save tokenizer for later use
    tokenizer_dir = os.path.join(cache_dir, 'tokenizer')
    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save_pretrained(tokenizer_dir)
    print(f"✓ Tokenizer saved to {tokenizer_dir}")

    # Tokenize training data
    print("\n" + "=" * 70)
    print("TOKENIZING TRAINING DATA")
    print("=" * 70)

    train_tokens = _tokenize_split(
        dataset['train'],
        tokenizer,
        max_length,
        split_name='train'
    )

    # Tokenize validation data
    print("\n" + "=" * 70)
    print("TOKENIZING VALIDATION DATA")
    print("=" * 70)

    val_tokens = _tokenize_split(
        dataset['validation'],
        tokenizer,
        max_length,
        split_name='validation'
    ) if 'validation' in dataset else []

    # Save tokenized data
    print("\n" + "=" * 70)
    print("SAVING TOKENIZED DATA")
    print("=" * 70)

    train_path = os.path.join(cache_dir, 'train_tokens.pt')
    val_path = os.path.join(cache_dir, 'val_tokens.pt')

    print(f"\nSaving training tokens to {train_path}...")
    torch.save(torch.tensor(train_tokens, dtype=torch.long), train_path)
    print(f"✓ Saved {len(train_tokens):,} tokens")

    if val_tokens:
        print(f"\nSaving validation tokens to {val_path}...")
        torch.save(torch.tensor(val_tokens, dtype=torch.long), val_path)
        print(f"✓ Saved {len(val_tokens):,} tokens")

    # Print statistics
    print("\n" + "=" * 70)
    print("TOKENIZATION COMPLETE!")
    print("=" * 70)

    print(f"\n✓ Training tokens: {len(train_tokens):,}")
    if val_tokens:
        print(f"✓ Validation tokens: {len(val_tokens):,}")
    print(f"✓ Vocabulary size: {len(tokenizer):,}")

    # Estimate dataset size
    train_size_mb = len(train_tokens) * 2 / (1024 * 1024)  # 2 bytes per int16
    print(f"\n  Training data size: {train_size_mb:.1f} MB")

    print("\nFiles created:")
    print(f"  {train_path}")
    if val_tokens:
        print(f"  {val_path}")
    print(f"  {tokenizer_dir}/")

    print("\nNext step:")
    print("  Run: python scripts/train.py")
    print("  This starts training the model on the tokenized data")

    return {
        'train_tokens': len(train_tokens),
        'val_tokens': len(val_tokens),
        'vocab_size': len(tokenizer)
    }


def _tokenize_split(dataset_split, tokenizer, max_length: int, split_name: str):
    """
    Tokenize a single split of the dataset.

    Args:
        dataset_split: HuggingFace dataset split
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        split_name: Name of split (for progress bar)

    Returns:
        List of token IDs (all stories concatenated)

    Process:
        For each story:
        1. Tokenize the text
        2. Add EOS token at the end
        3. Concatenate all tokens into one long sequence

        The long sequence will be split into training examples
        by the Dataset class during training.
    """
    all_tokens = []

    print(f"\nTokenizing {len(dataset_split):,} stories...")

    # Process in batches for efficiency
    batch_size = 1000

    for i in tqdm(range(0, len(dataset_split), batch_size), desc=f'Tokenizing {split_name}'):
        batch = dataset_split[i:i+batch_size]
        texts = batch['text']

        # Tokenize batch
        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,  # We'll add EOS manually
            return_attention_mask=False
        )

        # Add tokens from this batch
        for ids in encoded['input_ids']:
            all_tokens.extend(ids)
            # Add EOS token between stories
            all_tokens.append(tokenizer.eos_token_id)

    print(f"✓ Tokenized {len(dataset_split):,} stories into {len(all_tokens):,} tokens")

    return all_tokens


def main():
    """Main entry point for data preparation."""
    parser = argparse.ArgumentParser(
        description="Tokenize TinyStories dataset for training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Tokenize full dataset
  python scripts/prepare_data.py

  # Tokenize smaller subset
  python scripts/prepare_data.py --subset 100K

  # Use custom max length
  python scripts/prepare_data.py --max_length 512

Process:
  1. Loads raw TinyStories dataset
  2. Tokenizes using GPT-2 tokenizer (50,257 vocab)
  3. Saves tokenized data to .pt files
  4. Ready for training!
        """
    )

    parser.add_argument(
        '--cache_dir',
        type=str,
        default='./data',
        help='Directory containing downloaded data (default: ./data)'
    )

    parser.add_argument(
        '--subset',
        type=str,
        default='full',
        choices=['full', '1M', '100K'],
        help='Dataset subset to use (default: full)'
    )

    parser.add_argument(
        '--max_length',
        type=int,
        default=1024,
        help='Maximum sequence length for tokenization (default: 1024)'
    )

    args = parser.parse_args()

    # Tokenize dataset
    try:
        result = tokenize_dataset(
            cache_dir=args.cache_dir,
            subset=args.subset,
            max_length=args.max_length
        )

        if result:
            print("\n✓ Success! Data is ready for training.")
            return 0
        else:
            return 1

    except Exception as e:
        print(f"\n✗ Error during tokenization: {e}")
        print("\nTroubleshooting:")
        print("  - Ensure dataset is downloaded (run download_data.py)")
        print("  - Check disk space for tokenized data")
        print("  - Verify tokenizer can be loaded from HuggingFace")
        return 1


if __name__ == "__main__":
    exit(main())
