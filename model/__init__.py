"""
Custom Transformer Model Package

This package implements a minimal GPT-style transformer from first principles,
designed for educational purposes and as a foundation for Triton kernel optimization.

Main Components:
    - ModelConfig: Configuration for model hyperparameters
    - GPTModel: Complete transformer language model
    - TransformerBlock: Single transformer layer
    - MultiHeadAttention: Multi-head self-attention mechanism
    - MLP: Feedforward network
    - RMSNorm: Root Mean Square normalization
    - TokenEmbedding: Token embedding layer
    - RotaryPositionalEmbedding: RoPE positional encoding

Usage:
    >>> from model import ModelConfig, GPTModel
    >>> config = ModelConfig(vocab_size=10000, d_model=512, n_layers=6)
    >>> model = GPTModel(config)
    >>> print(f"Model has {model.get_num_params():,} parameters")

Design Philosophy:
    - Educational: Extensive documentation and comments
    - Modular: Each component is independent and replaceable
    - Triton-ready: Marked optimization targets throughout
    - Modern: Uses best practices (Pre-norm, RMSNorm, RoPE)

Triton Optimization Roadmap:
    Priority 1: RMSNorm (easiest, frequent use)
    Priority 2: RoPE application (pointwise operations)
    Priority 3: Fused GELU in MLP (memory fusion)
    Priority 4: Flash Attention (most impactful, most complex)
"""

# Core model components
from .config import ModelConfig
from .transformer import GPTModel, TransformerBlock

# Attention and MLP
from .attention import MultiHeadAttention
from .mlp import MLP, SwiGLU

# Normalization
from .normalization import RMSNorm, LayerNorm

# Embeddings
from .embeddings import TokenEmbedding, RotaryPositionalEmbedding, apply_rotary_emb

# Utilities
from .utils import (
    create_causal_mask,
    verify_shapes,
    count_parameters,
    print_model_summary,
    get_activation_function
)

# Define public API
__all__ = [
    # Core
    'ModelConfig',
    'GPTModel',
    'TransformerBlock',

    # Layers
    'MultiHeadAttention',
    'MLP',
    'SwiGLU',
    'RMSNorm',
    'LayerNorm',

    # Embeddings
    'TokenEmbedding',
    'RotaryPositionalEmbedding',
    'apply_rotary_emb',

    # Utilities
    'create_causal_mask',
    'verify_shapes',
    'count_parameters',
    'print_model_summary',
    'get_activation_function',
]

# Package metadata
__version__ = '0.1.0'
__author__ = 'Custom LLM Project'
__description__ = 'Minimal transformer implementation for learning and Triton optimization'
