# Training Scripts for Custom Transformer

Complete training infrastructure for the custom transformer model, built with the same educational philosophy as the model code.

## Overview

This directory contains all scripts needed to train, evaluate, and generate text with your transformer:

- **download_data.py** - Download TinyStories dataset
- **prepare_data.py** - Tokenize dataset for training
- **train.py** - Main training script
- **evaluate.py** - Evaluate model on validation set
- **generate.py** - Generate text from trained model
- **utils/** - Shared utilities (data loading, checkpointing, logging, training loop)

## Quick Start

```bash
# 1. Download dataset (~10 minutes, ~2GB)
python scripts/download_data.py

# 2. Tokenize dataset (~30 minutes)
python scripts/prepare_data.py

# 3. Train model (several hours on GPU)
python scripts/train.py

# 4. Evaluate (few minutes)
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt

# 5. Generate text (interactive)
python scripts/generate.py --checkpoint checkpoints/best_model.pt
```

## Detailed Usage

### 1. Download Data

Downloads the TinyStories dataset from Hugging Face.

```bash
# Download full dataset (~2.1M stories)
python scripts/download_data.py

# Download smaller subset for quick experiments
python scripts/download_data.py --subset 100K

# Download to custom directory
python scripts/download_data.py --cache_dir ./my_data
```

**Output:**
- Dataset cached to `data/` directory
- Can be reused (subsequent runs are fast)

**Subsets:**
- `full`: ~2.1M stories (default, ~2GB)
- `1M`: 1M stories (medium)
- `100K`: 100K stories (quick experiments)

### 2. Prepare Data

Tokenizes the dataset using GPT-2's tokenizer (50,257 vocab).

```bash
# Tokenize full dataset
python scripts/prepare_data.py

# Tokenize subset
python scripts/prepare_data.py --subset 100K

# Custom max length
python scripts/prepare_data.py --max_length 512
```

**Output:**
- `data/train_tokens.pt` - Tokenized training data
- `data/val_tokens.pt` - Tokenized validation data
- `data/tokenizer/` - Cached tokenizer

**Time:** ~30 minutes for full dataset, ~5 minutes for 100K subset

### 3. Train Model

Main training script with full features.

```bash
# Train with defaults (6 layers, 512 dim)
python scripts/train.py

# Train larger model
python scripts/train.py --n_layers 12 --d_model 768 --n_heads 12

# Train smaller model (faster)
python scripts/train.py --n_layers 4 --d_model 256 --n_heads 4

# Resume from checkpoint
python scripts/train.py --resume checkpoints/checkpoint_step_50000.pt

# Custom hyperparameters
python scripts/train.py \
    --batch_size 64 \
    --learning_rate 1e-4 \
    --max_steps 200000
```

**Key Arguments:**

*Model Architecture:*
- `--d_model`: Model dimension (default: 512)
- `--n_layers`: Number of layers (default: 6)
- `--n_heads`: Attention heads (default: 8)
- `--d_ff`: FFN dimension (default: 2048)
- `--max_seq_len`: Context length (default: 1024)

*Training:*
- `--batch_size`: Batch size (default: 32)
- `--learning_rate`: Learning rate (default: 3e-4)
- `--max_steps`: Training steps (default: 100,000)
- `--warmup_steps`: Warmup steps (default: 2000)
- `--gradient_clip`: Gradient clipping (default: 1.0)

*Logging:*
- `--checkpoint_dir`: Where to save checkpoints (default: ./checkpoints)
- `--log_dir`: Tensorboard logs (default: ./runs)
- `--eval_interval`: Validation frequency (default: 1000 steps)
- `--save_interval`: Checkpoint frequency (default: 5000 steps)

**Features:**
- ✓ Mixed precision training (FP16/BF16)
- ✓ Gradient clipping
- ✓ Learning rate warmup + cosine decay
- ✓ Automatic checkpointing
- ✓ Tensorboard logging
- ✓ Validation and best model tracking

**Output:**
- Checkpoints saved to `checkpoints/`
- Logs saved to `runs/`
- Best model: `checkpoints/best_model.pt`

**Monitoring:**
```bash
# View training progress in tensorboard
tensorboard --logdir runs/
# Then open http://localhost:6006
```

**Training Time (RTX 3090):**
- 100K steps: ~12 hours (default config)
- Full convergence: ~24-48 hours

**Hardware Requirements:**
- GPU with 8GB+ VRAM: Default settings
- GPU with 4GB VRAM: Use `--batch_size 16 --d_model 256`
- CPU only: Use `--batch_size 8 --d_model 256` (very slow)

### 4. Evaluate Model

Evaluates model on validation set, computing loss and perplexity.

```bash
# Evaluate best model
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt

# Evaluate specific checkpoint
python scripts/evaluate.py --checkpoint checkpoints/checkpoint_step_50000.pt

# Evaluate on custom data
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --data_path data/test_tokens.pt
```

**Metrics:**
- **Loss**: Cross-entropy loss (lower is better)
- **Perplexity**: exp(loss), measures prediction quality

**Perplexity Interpretation:**
- <10: Excellent
- 10-20: Very good
- 20-50: Good
- 50+: Needs improvement

**Output:**
```
EVALUATION RESULTS
==================
Checkpoint: checkpoints/best_model.pt

Metrics:
  Loss:                2.5432
  Perplexity:          12.72

Performance:
  Batches evaluated:   1,234
  Total tokens:        1,234,567
  Tokens per second:   45,678
  Evaluation time:     27.3 seconds
```

### 5. Generate Text

Generate text from trained model using various sampling strategies.

```bash
# Interactive mode
python scripts/generate.py --checkpoint checkpoints/best_model.pt

# Generate from prompt
python scripts/generate.py \
    --checkpoint checkpoints/best_model.pt \
    --prompt "Once upon a time"

# Focused generation (more predictable)
python scripts/generate.py \
    --checkpoint checkpoints/best_model.pt \
    --prompt "The cat" \
    --temperature 0.7 \
    --top_k 40

# Creative generation (more diverse)
python scripts/generate.py \
    --checkpoint checkpoints/best_model.pt \
    --prompt "In a magical forest" \
    --temperature 1.2 \
    --top_k 100

# Generate multiple samples
python scripts/generate.py \
    --checkpoint checkpoints/best_model.pt \
    --prompt "The little girl" \
    --num_samples 5
```

**Sampling Parameters:**

*Temperature:*
- 0.5-0.7: Focused, predictable
- 0.8-1.0: Balanced (default: 1.0)
- 1.1-1.5: Creative, diverse
- 1.5+: Very creative (may be incoherent)

*Top-k:*
- 10-30: Focused (less diversity)
- 40-60: Balanced (default: 50)
- 70-100: Diverse (more creative)

**Interactive Mode:**
```
> Once upon a time
[Generated text...]

> /temp 0.8
✓ Temperature set to 0.8

> The cat went to
[Generated text...]

> /settings
Current settings:
  Temperature: 0.8
  Top-k: 50
  Max length: 200

> /quit
```

## Project Structure

```
scripts/
├── README.md                  # This file
├── download_data.py           # Download TinyStories dataset
├── prepare_data.py            # Tokenize dataset
├── train.py                   # Main training script
├── evaluate.py                # Evaluation script
├── generate.py                # Text generation script
└── utils/                     # Shared utilities
    ├── __init__.py            # Package exports
    ├── checkpoint.py          # Save/load checkpoints
    ├── logging_utils.py       # Logging and metrics
    ├── data.py                # Dataset and DataLoader
    └── trainer.py             # Training loop
```

## Training Workflow

```
┌─────────────────────┐
│  download_data.py   │  Download TinyStories (~10 min)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  prepare_data.py    │  Tokenize dataset (~30 min)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│     train.py        │  Train model (hours/days)
└──────────┬──────────┘
           │
           ├──────────────┐
           │              │
           ▼              ▼
┌─────────────────┐  ┌──────────────┐
│  evaluate.py    │  │ generate.py  │
│  (Metrics)      │  │ (Text gen)   │
└─────────────────┘  └──────────────┘
```

## Configuration Examples

### Quick Experiment (Small Model, Few Steps)
```bash
python scripts/train.py \
    --n_layers 4 \
    --d_model 256 \
    --n_heads 4 \
    --batch_size 32 \
    --max_steps 10000
```

### Default Configuration (Balanced)
```bash
python scripts/train.py \
    --n_layers 6 \
    --d_model 512 \
    --n_heads 8 \
    --batch_size 32 \
    --max_steps 100000
```

### Large Model (Better Performance)
```bash
python scripts/train.py \
    --n_layers 12 \
    --d_model 768 \
    --n_heads 12 \
    --batch_size 32 \
    --max_steps 200000
```

## Troubleshooting

### Out of Memory
- Reduce `--batch_size` (try 16 or 8)
- Reduce `--d_model` (try 256 or 384)
- Reduce `--max_seq_len` (try 512)
- Disable mixed precision: `--no_amp`

### Slow Training
- Ensure GPU is being used (check `Device: cuda`)
- Increase `--batch_size` if you have memory
- Reduce `--num_workers` if CPU is bottleneck
- Use smaller dataset subset for testing

### Poor Generation Quality
- Train for more steps
- Increase model size
- Try different temperature/top-k values
- Check validation perplexity (should be <50)

### Data Not Found
```bash
# Make sure you've run these first:
python scripts/download_data.py
python scripts/prepare_data.py
```

## Educational Notes

All scripts follow the same documentation philosophy as the model code:
- Extensive docstrings with explanations
- Step-by-step comments
- Mathematical formulas where relevant
- References to papers and best practices
- Clear error messages with troubleshooting tips

The training infrastructure is designed to be:
- **Educational**: Learn how training works
- **Production-ready**: Actually train good models
- **Triton-ready**: Easy to swap in custom kernels
- **Flexible**: Easy to modify and experiment

## Next Steps

After training your model:

1. **Optimize with Triton**: Replace components with custom kernels
   - Start with RMSNorm (easiest)
   - Then RoPE, fused GELU, Flash Attention

2. **Experiment**: Try different configurations
   - Model sizes
   - Hyperparameters
   - Datasets

3. **Deploy**: Use your model in applications
   - Text generation
   - Story completion
   - Fine-tuning on custom data

## References

- TinyStories: https://arxiv.org/abs/2305.07759
- GPT-2: https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
- Attention: https://arxiv.org/abs/1706.03762
- AdamW: https://arxiv.org/abs/1711.05101
- Mixed Precision: https://arxiv.org/abs/1710.03740

Happy training! 🚀
