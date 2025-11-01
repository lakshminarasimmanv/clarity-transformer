# Training Guide

Complete guide to training your transformer model on TinyStories dataset.

## Table of Contents

- [Quick Start](#quick-start)
- [Training Pipeline](#training-pipeline)
- [Hyperparameters](#hyperparameters)
- [Monitoring Training](#monitoring-training)
- [Troubleshooting](#troubleshooting)
- [Advanced Topics](#advanced-topics)

---

## Quick Start

### Complete Training Pipeline (3 Steps)

```bash
# 1. Download TinyStories dataset
python scripts/download_data.py

# 2. Tokenize data
python scripts/prepare_data.py

# 3. Train model
python scripts/train.py
```

That's it! The model will train with sensible defaults.

---

## Training Pipeline

### Step 1: Download Dataset

```bash
python scripts/download_data.py [--subset SUBSET] [--cache_dir DIR]
```

**Options:**
- `--subset`: Dataset size (`full`, `1M`, `100K`)
  Default: `full` (~2.1M stories)
- `--cache_dir`: Where to cache the dataset
  Default: `./data/`

**What it does:**
- Downloads TinyStories from HuggingFace
- Caches locally for fast reuse
- Shows dataset statistics

**Output:**
```
Dataset: roneneldan/TinyStories
Training stories:    2,119,719
Validation stories:     21,990

Example story:
Once upon a time, there was a little girl named Lily...
```

### Step 2: Tokenize Data

```bash
python scripts/prepare_data.py [--subset SUBSET] [--max_length LENGTH]
```

**Options:**
- `--subset`: Must match step 1 (`full`, `1M`, `100K`)
- `--max_length`: Max tokens per story (default: 1024)
- `--cache_dir`: Dataset cache directory
- `--output_dir`: Where to save tokenized data

**What it does:**
- Loads dataset from cache
- Tokenizes using GPT-2 tokenizer (50,257 vocab)
- Saves as PyTorch tensors (`train_tokens.pt`, `val_tokens.pt`)
- Saves tokenizer to `data/tokenizer/`

**Output:**
```
Tokenizing train split...
Processed: 2,119,719 stories → 431,245,891 tokens
Saved to: data/train_tokens.pt

Tokenizing validation split...
Processed: 21,990 stories → 4,478,132 tokens
Saved to: data/val_tokens.pt
```

### Step 3: Train Model

```bash
python scripts/train.py [OPTIONS]
```

See [Hyperparameters](#hyperparameters) section for all options.

---

## Hyperparameters

### Model Architecture

```bash
python scripts/train.py \
    --vocab_size 50257 \      # GPT-2 tokenizer vocabulary
    --d_model 512 \           # Model dimension
    --n_layers 6 \            # Number of transformer blocks
    --n_heads 8 \             # Attention heads per block
    --d_ff 2048 \             # Feedforward dimension (4x d_model)
    --max_seq_len 1024 \      # Maximum sequence length
    --dropout 0.1             # Dropout probability
```

**Preset Configurations:**

| Config | Command | Parameters | GPU Memory | Training Time |
|--------|---------|------------|------------|---------------|
| Tiny | `--d_model 256 --n_layers 4` | 11M | ~2 GB | ~10 hours |
| Small | `--d_model 512 --n_layers 4` | 32M | ~4 GB | ~18 hours |
| **Default** | *(no args)* | **47M** | **~6 GB** | **~22 hours** |
| Medium | `--d_model 768 --n_layers 12 --n_heads 12` | 117M | ~12 GB | ~36 hours |
| Large | `--d_model 1024 --n_layers 24 --n_heads 16` | 355M | ~24 GB | ~115 hours |

### Training Hyperparameters

```bash
python scripts/train.py \
    --batch_size 32 \          # Batch size per GPU
    --learning_rate 3e-4 \     # Peak learning rate
    --max_steps 100000 \       # Total training steps
    --warmup_steps 2000 \      # LR warmup steps
    --gradient_clip 1.0 \      # Gradient clipping max norm
    --weight_decay 0.01        # AdamW weight decay
```

**Recommended Settings:**

| GPU Memory | Batch Size | Grad Accum | Effective Batch |
|------------|------------|------------|-----------------|
| 8 GB       | 16         | 2          | 32              |
| 12 GB      | 32         | 1          | 32              |
| 16 GB      | 48         | 1          | 48              |
| 24 GB      | 64         | 1          | 64              |

### Checkpoint & Logging

```bash
python scripts/train.py \
    --checkpoint_dir ./checkpoints \  # Where to save checkpoints
    --save_interval 5000 \            # Save every N steps
    --eval_interval 1000 \            # Evaluate every N steps
    --log_dir ./runs                  # Tensorboard logs
```

### Data Loading

```bash
python scripts/train.py \
    --data_dir ./data \           # Tokenized data location
    --num_workers 4 \             # DataLoader workers
    --prefetch_factor 2           # Batches to prefetch
```

---

## Monitoring Training

### Tensorboard

Start tensorboard to monitor training in real-time:

```bash
tensorboard --logdir runs/
```

Visit: `http://localhost:6006`

**Metrics to Watch:**

1. **Training Loss** (`train/loss`)
   - Should decrease smoothly
   - Typical range: 3.0 → 1.5 (after 100K steps)

2. **Validation Loss** (`val/loss`)
   - Should track training loss closely
   - Gap = overfitting (increase regularization)

3. **Perplexity** (`val/perplexity`)
   - exp(loss) - measures prediction confidence
   - Target: < 10 (excellent), < 20 (very good)

4. **Learning Rate** (`train/lr`)
   - Warmup: 0 → 3e-4 (first 2K steps)
   - Decay: 3e-4 → 0 (cosine schedule)

5. **Tokens/Second** (`train/tokens_per_sec`)
   - Throughput metric
   - Higher is better

### Console Output

```
Epoch 1:  12%|██▊                     | 1000/8192 [05:23<38:42,  3.09it/s, loss=2.341, lr=1.50e-04]

Validation: 100%|████████████| 146/146 [00:18<00:00,  7.89it/s, loss=2.156]
✓ Saved best model to ./checkpoints/best_model.pt (loss: 2.1561)
```

**What to look for:**
- `it/s`: Iterations per second (throughput)
- `loss`: Current training loss
- `lr`: Current learning rate

### Checkpoints

Checkpoints are saved to `./checkpoints/`:

```
checkpoints/
├── checkpoint_step_5000.pt
├── checkpoint_step_10000.pt
├── checkpoint_step_15000.pt
└── best_model.pt              # Best validation loss
```

**Checkpoint Contents:**
- Model weights (`model_state_dict`)
- Model configuration (`model_config`)
- Optimizer state (`optimizer_state_dict`)
- Scheduler state (`scheduler_state_dict`)
- Training metadata (`step`, `loss`)

### Resuming Training

```bash
# Training automatically resumes from latest checkpoint
python scripts/train.py --checkpoint_dir ./checkpoints
```

---

## Troubleshooting

### Issue: Loss is NaN

**Symptoms:**
```
loss=nan, lr=3.00e-04
```

**Causes & Solutions:**

1. **Learning rate too high**
   ```bash
   python scripts/train.py --learning_rate 1e-4
   ```

2. **Gradient explosion**
   ```bash
   # Check gradient clipping is enabled
   python scripts/train.py --gradient_clip 1.0
   ```

3. **Bad initialization**
   ```bash
   # Try training smaller model first
   python scripts/train.py --n_layers 4 --d_model 256
   ```

### Issue: Training is Slow

**Symptoms:**
- Low `it/s` (< 2.0)
- High GPU memory but slow

**Solutions:**

1. **Increase batch size**
   ```bash
   python scripts/train.py --batch_size 64  # If GPU memory allows
   ```

2. **Reduce DataLoader workers**
   ```bash
   # Too many workers can bottleneck CPU
   python scripts/train.py --num_workers 2
   ```

3. **Check mixed precision is enabled**
   ```python
   # In code: should be True by default
   use_amp = True and device == 'cuda'
   ```

4. **Profile with PyTorch profiler**
   ```python
   with torch.profiler.profile() as prof:
       # Training loop
   print(prof.key_averages().table())
   ```

### Issue: Out of Memory (OOM)

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**

1. **Reduce batch size**
   ```bash
   python scripts/train.py --batch_size 16
   ```

2. **Reduce model size**
   ```bash
   python scripts/train.py --d_model 256 --n_layers 4
   ```

3. **Reduce sequence length**
   ```bash
   python scripts/prepare_data.py --max_length 512
   python scripts/train.py --max_seq_len 512
   ```

4. **Use gradient accumulation**
   ```python
   # Effective batch size = batch_size * accumulation_steps
   # Memory usage = batch_size only
   accumulation_steps = 4
   ```

### Issue: Poor Validation Loss

**Symptoms:**
- Training loss decreases, validation loss plateaus/increases
- Large gap between train and val loss

**Causes & Solutions:**

1. **Overfitting**
   ```bash
   # Increase dropout
   python scripts/train.py --dropout 0.2

   # Add more weight decay
   python scripts/train.py --weight_decay 0.1
   ```

2. **Need more training**
   ```bash
   # Train longer
   python scripts/train.py --max_steps 200000
   ```

3. **Learning rate too high**
   ```bash
   python scripts/train.py --learning_rate 1e-4
   ```

### Issue: Loss Plateaus Early

**Symptoms:**
- Loss stops decreasing after 10K-20K steps
- Still relatively high (> 2.5)

**Solutions:**

1. **Increase model capacity**
   ```bash
   python scripts/train.py --n_layers 12 --d_model 768
   ```

2. **Check data quality**
   ```python
   # Verify tokenization
   tokens = torch.load('data/train_tokens.pt')
   print(f"Total tokens: {len(tokens):,}")
   print(f"Unique tokens: {len(torch.unique(tokens)):,}")
   ```

3. **Adjust learning rate schedule**
   ```bash
   # More warmup
   python scripts/train.py --warmup_steps 5000
   ```

---

## Advanced Topics

### Learning Rate Schedules

The trainer uses **linear warmup** + **cosine decay**:

```
LR Schedule:

3e-4 ┤         ╭─────────╮
     │        ╱           ╲
     │       ╱             ╲
     │      ╱               ╲___
     │     ╱                    ╲___
     │    ╱                         ╲___
0    └───┴──────────────────────────────┴───
     0   2K                            100K
         warmup         cosine decay
```

**Formula:**
```python
if step < warmup_steps:
    lr = (step / warmup_steps) * max_lr
else:
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    lr = 0.5 * max_lr * (1 + cos(π * progress))
```

### Mixed Precision Training

Automatically uses FP16/BF16 for faster training:

```python
# Forward pass in FP16
with torch.amp.autocast('cuda'):
    logits, loss = model(input_ids, target_ids)

# Backward pass with gradient scaling
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**Benefits:**
- 2-3x faster training
- ~40% less GPU memory
- Minimal quality loss

### Gradient Clipping

Prevents exploding gradients:

```python
# Clip gradients to max norm
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

**Why it matters:**
- Stabilizes training
- Allows higher learning rates
- Essential for transformers

### Weight Decay

AdamW optimizer with decoupled weight decay:

```python
optimizer = AdamW(
    model.parameters(),
    lr=3e-4,
    weight_decay=0.01,  # Regularization
    betas=(0.9, 0.95)    # Standard for transformers
)
```

**Effect:**
- Prevents overfitting
- Encourages smaller weights
- Improves generalization

### Data Efficiency

The TinyStoriesDataset creates overlapping sequences:

```python
# stride controls overlap
# stride = max_seq_len: no overlap
# stride < max_seq_len: overlapping sequences

dataset = TinyStoriesDataset(
    data_path='data/train_tokens.pt',
    max_seq_len=1024,
    stride=512  # 50% overlap
)
```

**Trade-off:**
- More overlap → more training examples → better learning
- More overlap → slower epochs → longer training

---

## Training Best Practices

### 1. Start Small, Scale Up

```bash
# First: Verify everything works
python scripts/train.py --n_layers 4 --d_model 256 --max_steps 1000

# Then: Train full model
python scripts/train.py
```

### 2. Monitor Closely Early

Watch first 1000 steps carefully:
- Loss should decrease from ~10 to ~3
- No NaN or Inf values
- GPU utilization > 90%

### 3. Save Checkpoints Frequently

```bash
# Save every 1K steps during experimentation
python scripts/train.py --save_interval 1000
```

### 4. Use Validation Early and Often

```bash
# Evaluate every 500 steps
python scripts/train.py --eval_interval 500
```

### 5. Document Your Runs

```bash
# Use experiment names
python scripts/train.py --experiment_name "6layer-512d-3e4lr"
```

---

## Next Steps

- [Evaluation Guide](evaluation.md) - Evaluate model quality
- [Triton Optimization](triton-optimization.md) - Speed up inference
- [Development Guide](development.md) - Contribute to the project

---

## References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Original transformer paper
- [GPT-2 Paper](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) - Decoder-only architecture
- [AdamW Paper](https://arxiv.org/abs/1711.05101) - Optimizer with decoupled weight decay
- [Mixed Precision Training](https://arxiv.org/abs/1710.03740) - FP16 training techniques
