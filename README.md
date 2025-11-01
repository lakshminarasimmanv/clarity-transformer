# Custom LLM: Educational Transformer with Triton Optimization

A from-scratch implementation of a GPT-style transformer language model, built with an educational focus and designed for systematic optimization with Triton kernels.

[![Type Safety](https://img.shields.io/badge/mypy-strict-blue)](https://mypy.readthedocs.io/)
[![Code Quality](https://img.shields.io/badge/ruff-passing-green)](https://github.com/astral-sh/ruff)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)

## Project Philosophy

This project takes a **first-principles approach** to building language models:

1. **Educational First**: Every component is extensively documented with explanations of *why*, not just *what*
2. **Performance Path**: Clear roadmap from PyTorch baseline → Triton kernels → optimized inference
3. **Modern Architecture**: Implements best practices from recent LLMs (RoPE, RMSNorm, Pre-norm)
4. **Production Ready**: Fully typed (`mypy --strict`), linted, and tested training infrastructure

## Architecture Highlights

- **Pre-normalization** architecture (more stable training than post-norm)
- **RMSNorm** instead of LayerNorm (simpler, equally effective)
- **Rotary Position Embeddings (RoPE)** for better length generalization
- **Causal self-attention** with efficient masking
- **GELU activation** in feedforward layers

See [docs/architecture.md](docs/architecture.md) for detailed architecture documentation.

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/custom-llm.git
cd custom-llm

# Install dependencies with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### Training Pipeline

```bash
# 1. Download TinyStories dataset (~2.1M short stories)
python scripts/download_data.py

# 2. Tokenize with GPT-2 tokenizer
python scripts/prepare_data.py

# 3. Train the model
python scripts/train.py

# 4. Evaluate perplexity
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt

# 5. Generate stories
python scripts/generate.py --checkpoint checkpoints/best_model.pt
```

### Interactive Generation

```bash
python scripts/generate.py --checkpoint checkpoints/best_model.pt

# Interactive mode commands:
# /temp 0.8      - Set temperature
# /topk 50       - Set top-k sampling
# /settings      - Show current settings
# /quit          - Exit
```

## Model Configurations

### Default (6-layer, 47M parameters)
```bash
python scripts/train.py
```

**Specifications:**
- d_model: 512
- n_layers: 6
- n_heads: 8
- d_ff: 2048
- Params: ~47M

### Small (4-layer, 32M parameters)
```bash
python scripts/train.py --d_model 512 --n_layers 4 --n_heads 8
```

### Medium (12-layer, 117M parameters)
```bash
python scripts/train.py --d_model 768 --n_layers 12 --n_heads 12 --d_ff 3072
```

### Large (24-layer, 355M parameters)
```bash
python scripts/train.py --d_model 1024 --n_layers 24 --n_heads 16 --d_ff 4096
```

## Project Structure

```
custom-llm/
├── model/                      # Core model implementation
│   ├── config.py              # Model configuration
│   ├── embeddings.py          # Token + RoPE embeddings
│   ├── attention.py           # Multi-head attention
│   ├── mlp.py                 # Feedforward network
│   ├── normalization.py       # RMSNorm implementation
│   ├── transformer.py         # Full GPT model
│   └── utils.py               # Helper functions
│
├── scripts/                    # Training infrastructure
│   ├── download_data.py       # Dataset downloader
│   ├── prepare_data.py        # Tokenization pipeline
│   ├── train.py               # Main training script
│   ├── evaluate.py            # Evaluation metrics
│   ├── generate.py            # Text generation
│   └── utils/                 # Training utilities
│       ├── checkpoint.py      # Save/load checkpoints
│       ├── data.py            # Dataset classes
│       ├── logging_utils.py   # Metrics & tensorboard
│       └── trainer.py         # Training loop
│
├── docs/                       # Documentation
│   ├── architecture.md        # Model architecture details
│   ├── training.md            # Training guide
│   ├── triton-optimization.md # Optimization roadmap
│   ├── evaluation.md          # Evaluation guide
│   └── development.md         # Development setup
│
├── data/                       # Dataset cache (created automatically)
├── checkpoints/                # Model checkpoints (created automatically)
├── runs/                       # Tensorboard logs (created automatically)
└── pyproject.toml             # Project dependencies
```

## Educational Features

Every component includes:

- **Detailed docstrings** with mathematical explanations
- **Shape annotations** at every transformation
- **Step-by-step comments** explaining the "why"
- **References to papers** for deeper understanding
- **TRITON TARGET markers** showing optimization opportunities

### Example: Multi-Head Attention

```python
def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Forward pass of multi-head attention.

    Shape transformations:
        x: [B, T, d_model]
        -> (linear projections)
        Q, K, V: [B, T, d_model]
        -> (reshape & transpose)
        Q, K, V: [B, n_heads, T, d_head]
        -> (apply RoPE)
        Q, K: [B, n_heads, T, d_head] (rotated)
        -> (scaled dot-product attention)
        attn_output: [B, n_heads, T, d_head]
        -> (transpose & reshape)
        output: [B, T, d_model]

    TRITON TARGET: Flash Attention optimization
    """
```

## Triton Optimization Roadmap

The model is designed for systematic optimization with Triton kernels:

**Phase 1: Easy Wins** (2-3x speedup)
- RMSNorm kernel (appears 2N+1 times)
- RoPE application (appears N times)

**Phase 2: Medium Complexity** (3-5x speedup)
- Fused GELU activation
- Fused linear + activation layers

**Phase 3: Advanced** (5-10x speedup)
- Flash Attention implementation
- Fused attention blocks

**Phase 4: Full Optimization** (10-20x speedup)
- Full transformer block fusion
- Memory-efficient training

See [docs/triton-optimization.md](docs/triton-optimization.md) for detailed roadmap.

## Training Features

- **Mixed Precision Training** (FP16/BF16) with automatic loss scaling
- **Learning Rate Schedule**: Linear warmup + cosine decay
- **Gradient Clipping** (max norm 1.0)
- **Automatic Checkpointing**: Save best model + regular checkpoints
- **Tensorboard Integration**: Real-time training visualization
- **Resume Training**: Load from checkpoint and continue

### Monitoring Training

```bash
# Start tensorboard
tensorboard --logdir runs/

# View at http://localhost:6006
```

## Performance Benchmarks

Training on TinyStories (full dataset, single GPU):

| Configuration | Parameters | GPU Memory | Tokens/sec | Time to 100K steps |
|--------------|------------|------------|------------|-------------------|
| Small (4L)   | 32M        | ~4 GB      | ~12K       | ~18 hours         |
| Default (6L) | 47M        | ~6 GB      | ~10K       | ~22 hours         |
| Medium (12L) | 117M       | ~12 GB     | ~6K        | ~36 hours         |
| Large (24L)  | 355M       | ~24 GB     | ~2K        | ~115 hours        |

*Benchmarks on NVIDIA RTX 3090 (24GB)*

## Training Tips

### For Best Results:

1. **Start small**: Train the 6-layer model first to validate your setup
2. **Monitor loss curves**: Training loss should decrease smoothly
3. **Check validation**: Perplexity < 10 is excellent for TinyStories
4. **Experiment with hyperparameters**:
   - Learning rate: 3e-4 (default) works well
   - Batch size: Larger is better (if GPU memory allows)
   - Warmup steps: 2000 steps is a good default

### Common Issues:

**Loss explodes (NaN)**
- Reduce learning rate (try 1e-4)
- Check gradient clipping is enabled
- Reduce model size

**Slow training**
- Increase batch size
- Use mixed precision (enabled by default)
- Reduce number of workers if CPU is bottleneck

**Poor generation quality**
- Train longer (100K+ steps)
- Increase model size
- Check validation perplexity (should be < 20)

## Evaluation Metrics

The model is evaluated on:

- **Perplexity**: exp(loss) - measures prediction confidence
  - < 10: Excellent
  - 10-20: Very good
  - 20-50: Good
  - \> 50: Needs more training

- **Generation Quality**: Coherence, grammar, story structure
- **Tokens per Second**: Training throughput

## Contributing

This is an educational project. Contributions that maintain the educational philosophy are welcome:

- Improved documentation and explanations
- Additional visualizations and examples
- Triton kernel implementations
- Performance optimizations
- Bug fixes

See [docs/development.md](docs/development.md) for development setup.

## References

### Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) - Original Transformer
- [Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (Radford et al., 2019) - GPT-2
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (Su et al., 2021) - RoPE
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) (Zhang & Sennrich, 2019) - RMSNorm
- [Flash Attention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022) - Efficient Attention
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971) (Touvron et al., 2023)

### Datasets
- [TinyStories](https://arxiv.org/abs/2305.07759) (Eldan & Li, 2023) - Small language model training dataset

### Tools
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Triton](https://github.com/openai/triton) - GPU programming language
- [HuggingFace Datasets](https://huggingface.co/docs/datasets/) - Dataset library

## License

MIT License - See LICENSE file for details

## Acknowledgments

- The PyTorch team for the excellent deep learning framework
- HuggingFace for the datasets library and tokenizers
- The Triton team for making GPU programming accessible
- The research community for advancing language model architectures

## Contact

For questions or discussions about this project, please open an issue on GitHub.

---

**Built for learning and understanding language models from first principles**
