# Development Guide

Guide for contributors and developers working on this project.

## Table of Contents

- [Development Setup](#development-setup)
- [Code Standards](#code-standards)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

---

## Development Setup

### Prerequisites

- Python 3.13+
- CUDA 11.8+ (for GPU training)
- uv (recommended) or pip

### Installation for Development

```bash
# Clone repository
git clone https://github.com/yourusername/custom-llm.git
cd custom-llm

# Install with dev dependencies
uv sync --dev

# Or with pip
pip install -e ".[dev]"
```

### Development Dependencies

```toml
[project.optional-dependencies]
dev = [
    "mypy>=1.8",           # Type checking
    "ruff>=0.1",           # Linting & formatting
    "pytest>=7.4",         # Testing
    "pytest-cov>=4.1",     # Coverage
    "ipython>=8.18",       # Interactive shell
    "jupyter>=1.0",        # Notebooks
]
```

### IDE Setup

#### VS Code

Recommended extensions:
- Python (Microsoft)
- Pylance (Microsoft)
- Ruff (Astral Software)

Settings (`.vscode/settings.json`):
```json
{
  "python.linting.enabled": true,
  "python.linting.ruffEnabled": true,
  "python.formatting.provider": "none",
  "[python]": {
    "editor.defaultFormatter": "charliermarsh.ruff",
    "editor.formatOnSave": true,
    "editor.codeActionsOnSave": {
      "source.organizeImports": true
    }
  },
  "python.analysis.typeCheckingMode": "strict"
}
```

#### PyCharm

- Enable mypy plugin
- Set ruff as external tool
- Configure on-save formatting

---

## Code Standards

### Type Safety

All code must pass `mypy --strict`:

```bash
# Check types
uv run mypy model/ scripts/

# Expected output
Success: no issues found in 8 source files
```

**Type annotation requirements:**
- All function signatures must have types
- Use `Optional[T]` for nullable types
- Use `Tuple[...]` instead of `tuple`
- Avoid `Any` where possible

**Example:**
```python
# Good
def process_data(
    tokens: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, float]:
    ...

# Bad (no types)
def process_data(tokens, mask=None):
    ...
```

### Linting & Formatting

All code must pass `ruff check`:

```bash
# Check code
uv run ruff check model/ scripts/

# Auto-fix issues
uv run ruff check model/ scripts/ --fix

# Format code
uv run ruff format model/ scripts/
```

**Key rules:**
- Line length: 100 characters
- Imports: sorted and grouped
- No unused variables or imports
- F-strings for formatting

### Documentation Standards

Every public function/class must have:

1. **Docstring with description**
2. **Args section** with types
3. **Returns section** with type
4. **Example usage**
5. **Mathematical explanations** (for model code)

**Template:**
```python
def compute_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """
    Compute scaled dot-product attention.

    Attention allows the model to focus on relevant parts of the input.
    The scaled dot-product is computed as:

        Attention(Q, K, V) = softmax(QK^T / √d_k) V

    Args:
        q: Query tensor [batch, n_heads, seq_len, d_head]
        k: Key tensor [batch, n_heads, seq_len, d_head]
        v: Value tensor [batch, n_heads, seq_len, d_head]
        mask: Optional attention mask [seq_len, seq_len]

    Returns:
        Attention output [batch, n_heads, seq_len, d_head]

    Example:
        >>> q = torch.randn(2, 8, 128, 64)
        >>> k = torch.randn(2, 8, 128, 64)
        >>> v = torch.randn(2, 8, 128, 64)
        >>> output = compute_attention(q, k, v)
        >>> print(output.shape)
        torch.Size([2, 8, 128, 64])

    References:
        - "Attention Is All You Need" (Vaswani et al., 2017)
    """
    # Implementation...
```

### Code Style

**Naming Conventions:**
- Classes: `PascalCase` (e.g., `MultiHeadAttention`)
- Functions: `snake_case` (e.g., `compute_attention`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_SEQ_LEN`)
- Private: `_leading_underscore` (e.g., `_init_weights`)

**Comments:**
- Use `#` for inline comments
- Explain *why*, not *what*
- Add shape comments for tensors

**Example:**
```python
# Good (explains why)
# Use temperature scaling to control randomness
probs = F.softmax(logits / temperature)

# Bad (states obvious)
# Compute softmax
probs = F.softmax(logits)
```

---

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=model --cov=scripts --cov-report=html

# Run specific test
pytest tests/test_attention.py

# Run tests matching pattern
pytest -k "test_forward"
```

### Writing Tests

**Test structure:**
```python
# tests/test_attention.py
import pytest
import torch
from model.attention import MultiHeadAttention

def test_attention_forward_shape():
    """Test that attention output has correct shape."""
    batch_size = 2
    seq_len = 128
    d_model = 512
    n_heads = 8

    attn = MultiHeadAttention(d_model, n_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    output = attn(x)

    assert output.shape == (batch_size, seq_len, d_model)


def test_attention_with_mask():
    """Test that causal masking works correctly."""
    # Create causal mask
    seq_len = 16
    mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)

    attn = MultiHeadAttention(512, 8)
    x = torch.randn(1, seq_len, 512)

    # Should not raise
    output = attn(x, mask=mask)

    # Verify causality: output[i] should not depend on input[j>i]
    # (Test implementation details...)


@pytest.mark.parametrize("batch_size,seq_len", [
    (1, 64),
    (2, 128),
    (4, 256),
])
def test_attention_various_sizes(batch_size, seq_len):
    """Test attention with various input sizes."""
    attn = MultiHeadAttention(512, 8)
    x = torch.randn(batch_size, seq_len, 512)

    output = attn(x)

    assert output.shape == (batch_size, seq_len, 512)
```

### Test Coverage Goals

- Model code: > 90% coverage
- Training scripts: > 80% coverage
- Critical paths: 100% coverage

**Check coverage:**
```bash
pytest --cov=model --cov-report=term-missing
```

---

## Project Structure

```
custom-llm/
├── model/                      # Core model implementation
│   ├── __init__.py            # Package exports
│   ├── config.py              # ModelConfig dataclass
│   ├── embeddings.py          # Token + RoPE embeddings
│   ├── attention.py           # Multi-head attention
│   ├── mlp.py                 # Feedforward network
│   ├── normalization.py       # RMSNorm
│   ├── transformer.py         # Full GPT model
│   └── utils.py               # Helper functions
│
├── scripts/                    # Training infrastructure
│   ├── download_data.py       # Dataset downloader
│   ├── prepare_data.py        # Tokenization
│   ├── train.py               # Training script
│   ├── evaluate.py            # Evaluation
│   ├── generate.py            # Text generation
│   └── utils/                 # Training utilities
│       ├── __init__.py
│       ├── checkpoint.py      # Save/load models
│       ├── data.py            # Dataset classes
│       ├── logging_utils.py   # Metrics & tensorboard
│       └── trainer.py         # Training loop
│
├── docs/                       # Documentation
│   ├── architecture.md        # Model details
│   ├── training.md            # Training guide
│   ├── triton-optimization.md # Optimization roadmap
│   ├── evaluation.md          # Evaluation guide
│   └── development.md         # This file
│
├── tests/                      # Test suite
│   ├── test_attention.py
│   ├── test_embeddings.py
│   ├── test_mlp.py
│   └── ...
│
├── data/                       # Data cache (gitignored)
├── checkpoints/                # Model checkpoints (gitignored)
├── runs/                       # Tensorboard logs (gitignored)
│
├── pyproject.toml             # Project config
├── README.md                  # Main documentation
└── LICENSE                    # MIT License
```

### Adding New Files

**Model components** go in `model/`:
- Follow existing naming patterns
- Include extensive docstrings
- Add to `model/__init__.py` exports

**Training scripts** go in `scripts/`:
- Use argparse for CLI
- Include helpful error messages
- Document in `scripts/README.md`

**Tests** go in `tests/`:
- Mirror the structure of source files
- Name tests `test_*.py`

---

## Contributing

### Contribution Workflow

1. **Fork the repository**
   ```bash
   # Fork on GitHub, then clone
   git clone https://github.com/your-username/custom-llm.git
   cd custom-llm
   ```

2. **Create a branch**
   ```bash
   git checkout -b feature/my-feature
   # or
   git checkout -b fix/bug-description
   ```

3. **Make changes**
   - Follow code standards
   - Add tests
   - Update documentation

4. **Run checks**
   ```bash
   # Type checking
   uv run mypy model/ scripts/

   # Linting
   uv run ruff check model/ scripts/

   # Tests
   pytest
   ```

5. **Commit changes**
   ```bash
   git add .
   git commit -m "Add feature: description"
   ```

   **Commit message format:**
   ```
   <type>: <description>

   [optional body]

   [optional footer]
   ```

   **Types:**
   - `feat`: New feature
   - `fix`: Bug fix
   - `docs`: Documentation
   - `style`: Formatting
   - `refactor`: Code restructuring
   - `test`: Adding tests
   - `chore`: Maintenance

6. **Push and create PR**
   ```bash
   git push origin feature/my-feature
   # Create pull request on GitHub
   ```

### Pull Request Guidelines

**PR should include:**
- Clear description of changes
- Motivation/rationale
- Tests for new features
- Documentation updates
- Type hints and docstrings

**PR checklist:**
- [ ] Tests pass (`pytest`)
- [ ] Type checking passes (`mypy --strict`)
- [ ] Linting passes (`ruff check`)
- [ ] Documentation updated
- [ ] Code follows project style
- [ ] Commit messages are clear

### Areas for Contribution

**High Priority:**
1. **Triton Kernels**
   - RMSNorm implementation
   - RoPE implementation
   - Flash Attention

2. **Training Improvements**
   - Gradient accumulation
   - Mixed-precision improvements
   - Better learning rate schedules

3. **Evaluation Metrics**
   - BLEU score
   - ROUGE score
   - Diversity metrics

**Medium Priority:**
4. **Documentation**
   - More examples
   - Tutorials
   - Architecture diagrams

5. **Testing**
   - Increase coverage
   - Integration tests
   - Performance benchmarks

**Nice to Have:**
6. **Features**
   - Multi-GPU training
   - Model quantization
   - ONNX export

### Getting Help

- **Issues**: Open issue on GitHub
- **Discussions**: Use GitHub Discussions
- **Email**: Contact maintainers

---

## Development Best Practices

### 1. Test-Driven Development

Write tests before implementation:

```python
# 1. Write test (fails)
def test_new_feature():
    result = new_feature(input)
    assert result == expected

# 2. Implement feature (passes)
def new_feature(input):
    return implementation

# 3. Refactor (still passes)
```

### 2. Incremental Changes

- Make small, focused commits
- One feature per PR
- Keep PRs < 500 lines when possible

### 3. Documentation as Code

- Update docs with code changes
- Document design decisions
- Include examples

### 4. Code Review

- Review your own PR first
- Address all comments
- Be open to feedback

### 5. Performance Awareness

- Profile before optimizing
- Benchmark changes
- Document performance impact

---

## Debugging Tips

### Model Debugging

```python
# 1. Check shapes
print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")

# 2. Check for NaN/Inf
assert not torch.isnan(x).any(), "NaN detected"
assert not torch.isinf(x).any(), "Inf detected"

# 3. Verify gradients
print(f"Gradient norm: {x.grad.norm()}")

# 4. Inspect attention weights
attn_weights = model.get_attention_weights()
print(f"Attention pattern:\n{attn_weights[0, 0]}")  # First head
```

### Training Debugging

```python
# Enable anomaly detection
torch.autograd.set_detect_anomaly(True)

# Check gradient flow
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad_norm={param.grad.norm():.4f}")

# Visualize with tensorboard
writer.add_histogram('weights/attention', model.attention.weight)
writer.add_scalar('grad_norm/attention', grad_norm)
```

---

## Release Process

1. **Version Bump**
   ```bash
   # Update pyproject.toml
   version = "0.2.0"
   ```

2. **Update Changelog**
   ```markdown
   ## [0.2.0] - 2024-11-01
   ### Added
   - Feature X
   ### Fixed
   - Bug Y
   ```

3. **Tag Release**
   ```bash
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin v0.2.0
   ```

4. **Create GitHub Release**
   - Attach trained models
   - Include release notes
   - Add checksum for downloads

---

## Resources

### Learning Resources
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Transformers from Scratch](https://peterbloem.nl/blog/transformers)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

### Related Projects
- [nanoGPT](https://github.com/karpathy/nanoGPT) - Minimal GPT implementation
- [minGPT](https://github.com/karpathy/minGPT) - Educational GPT
- [Unsloth](https://github.com/unslothai/unsloth) - Fast LLaMA

### Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [GPT-2](https://d4mucfpksywv.cloudfront.net/better-language-models/)
- [Flash Attention](https://arxiv.org/abs/2205.14135)

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Happy coding! 🚀**
