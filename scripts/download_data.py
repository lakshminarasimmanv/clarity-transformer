"""
Download TinyStories Dataset

This script downloads the TinyStories dataset from Hugging Face and caches it locally.

The TinyStories dataset is a collection of ~2.1M short stories written in simple English,
specifically designed for training small language models.

Dataset Information:
    - Source: Hugging Face (roneneldan/TinyStories)
    - Size: ~2GB compressed
    - Stories: ~2.1M training, ~21K validation
    - Language: Simple English (3-4 year old level)
    - Created by: Microsoft Research

Usage:
    python scripts/download_data.py

Output:
    Downloads and caches the dataset to data/ directory

References:
    - Paper: "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?"
      (Eldan & Li, 2023) https://arxiv.org/abs/2305.07759
    - Dataset: https://huggingface.co/datasets/roneneldan/TinyStories
"""

import os
import argparse
from datasets import load_dataset


def download_tinystories(cache_dir: str = "./data", subset: str = "full"):
    """
    Download TinyStories dataset from Hugging Face.

    Args:
        cache_dir: Directory to cache the downloaded data
        subset: Which subset to download:
                - 'full': Full dataset (~2.1M stories)
                - '1M': 1 million stories (faster download)
                - '100K': 100K stories (for quick experiments)

    Returns:
        Downloaded dataset dictionary with 'train' and 'validation' splits
    """
    print("=" * 70)
    print("DOWNLOADING TINYSTORIES DATASET")
    print("=" * 70)

    # Create cache directory
    os.makedirs(cache_dir, exist_ok=True)

    # Select dataset based on subset
    dataset_map = {
        'full': 'roneneldan/TinyStories',
        '1M': 'roneneldan/TinyStories-1M',
        '100K': 'roneneldan/TinyStories-100K'
    }

    if subset not in dataset_map:
        raise ValueError(f"Unknown subset: {subset}. Choose from {list(dataset_map.keys())}")

    dataset_name = dataset_map[subset]

    print(f"\nDataset: {dataset_name}")
    print(f"Cache directory: {cache_dir}")
    print("\nNote: First download may take several minutes (~2GB)")
    print("Subsequent runs will use cached data (much faster)\n")

    # Download dataset
    print("Downloading...")
    dataset = load_dataset(
        dataset_name,
        cache_dir=cache_dir,
        trust_remote_code=False
    )

    # Print dataset information
    print("\n" + "=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)

    print("\nSplits:")
    print(f"  Training stories:   {len(dataset['train']):>10,}")
    if 'validation' in dataset:
        print(f"  Validation stories: {len(dataset['validation']):>10,}")

    # Show example story
    print("\n" + "=" * 70)
    print("EXAMPLE STORY")
    print("=" * 70)

    example = dataset['train'][0]['text']
    # Truncate if too long
    if len(example) > 500:
        example = example[:500] + "\n... (truncated)"

    print(f"\n{example}\n")

    # Show dataset statistics
    print("=" * 70)
    print("DATASET STATISTICS")
    print("=" * 70)

    # Compute average story length (sample first 1000 stories)
    sample_size = min(1000, len(dataset['train']))
    total_chars = sum(len(dataset['train'][i]['text']) for i in range(sample_size))
    avg_chars = total_chars / sample_size

    # Estimate total dataset size
    total_chars_est = avg_chars * len(dataset['train'])
    size_mb = total_chars_est / (1024 * 1024)

    print(f"\nAverage story length: {avg_chars:.0f} characters")
    print(f"Estimated total size: {size_mb:.1f} MB (text only)")

    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE!")
    print("=" * 70)

    print(f"\n✓ Dataset cached to: {cache_dir}")
    print(f"✓ Training stories: {len(dataset['train']):,}")
    if 'validation' in dataset:
        print(f"✓ Validation stories: {len(dataset['validation']):,}")

    print("\nNext steps:")
    print("  1. Run: python scripts/prepare_data.py")
    print("     This tokenizes the dataset for training")
    print("\n  2. Then run: python scripts/train.py")
    print("     This starts training the model")

    return dataset


def main():
    """Main entry point for downloading data."""
    parser = argparse.ArgumentParser(
        description="Download TinyStories dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Download full dataset (~2.1M stories)
  python scripts/download_data.py

  # Download smaller subset for quick experiments
  python scripts/download_data.py --subset 100K

  # Download to custom directory
  python scripts/download_data.py --cache_dir ./my_data

Subsets:
  full:  Full dataset (~2.1M stories, ~2GB)
  1M:    1 million stories (medium size)
  100K:  100K stories (quick experiments)
        """
    )

    parser.add_argument(
        '--cache_dir',
        type=str,
        default='./data',
        help='Directory to cache downloaded data (default: ./data)'
    )

    parser.add_argument(
        '--subset',
        type=str,
        default='full',
        choices=['full', '1M', '100K'],
        help='Dataset subset to download (default: full)'
    )

    args = parser.parse_args()

    # Download dataset
    try:
        _ = download_tinystories(
            cache_dir=args.cache_dir,
            subset=args.subset
        )
        print("\n✓ Success! Dataset is ready for tokenization.")

    except Exception as e:
        print(f"\n✗ Error downloading dataset: {e}")
        print("\nTroubleshooting:")
        print("  - Check internet connection")
        print("  - Ensure enough disk space (~2GB)")
        print("  - Try again (downloads can be resumed)")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
