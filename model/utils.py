"""
Utility Functions for Transformer Model

This module contains helper functions used throughout the transformer implementation,
including attention mask creation and shape verification utilities.

These utilities are pure functions that don't maintain state, making them
easy to understand, test, and potentially optimize with Triton later.
"""

from typing import Callable, Optional, Tuple, Any, Dict

import torch
import torch.nn.functional as F


def create_causal_mask(seq_len: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Create a causal attention mask for autoregressive language modeling.

    In autoregressive models (like GPT), each position can only attend to
    previous positions, not future positions. This prevents information leakage
    from future tokens during training.

    The mask is a lower triangular matrix where:
        - 0.0 means "can attend" (positions we want to keep)
        - -inf means "cannot attend" (positions we want to mask out)

    When added to attention scores before softmax, -inf ensures those
    positions get zero probability after softmax.

    Args:
        seq_len: Length of the sequence
        device: Device to create the mask on (CPU or CUDA)

    Returns:
        Causal mask of shape [seq_len, seq_len]
        Upper triangle filled with -inf, lower triangle (including diagonal) with 0

    Mathematical form:
        mask[i, j] = 0    if i >= j  (can attend to current and past)
        mask[i, j] = -inf if i < j   (cannot attend to future)

    Example:
        >>> mask = create_causal_mask(4)
        >>> print(mask)
        tensor([[  0., -inf, -inf, -inf],
                [  0.,   0., -inf, -inf],
                [  0.,   0.,   0., -inf],
                [  0.,   0.,   0.,   0.]])

        Position 0 can only attend to itself (first row: [0, -inf, -inf, -inf])
        Position 3 can attend to all positions (last row: [0, 0, 0, 0])

    Visual representation:
        Q positions (rows) attend to K positions (columns)

            K: 0  1  2  3
        Q: 0  [✓  ✗  ✗  ✗]   Position 0 sees only token 0
           1  [✓  ✓  ✗  ✗]   Position 1 sees tokens 0,1
           2  [✓  ✓  ✓  ✗]   Position 2 sees tokens 0,1,2
           3  [✓  ✓  ✓  ✓]   Position 3 sees tokens 0,1,2,3

    Usage in attention:
        >>> scores = torch.randn(batch_size, n_heads, seq_len, seq_len)
        >>> mask = create_causal_mask(seq_len, device=scores.device)
        >>> masked_scores = scores + mask  # Broadcasting mask to batch and heads
        >>> attn_weights = F.softmax(masked_scores, dim=-1)

    Note:
        This mask is typically created once and cached for efficiency.
        In a real implementation, you'd want to cache masks for different
        sequence lengths rather than recreating them every forward pass.

    TRITON TARGET:
        This is a simple operation, but mask creation could be fused with
        the attention kernel for better memory efficiency.
    """
    # Create a matrix of ones, then get upper triangle (excluding diagonal)
    # triu(ones, diagonal=1) gives us upper triangle above the main diagonal
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)

    # Convert: 1.0 -> -inf (mask), 0.0 -> 0.0 (keep)
    mask = mask.masked_fill(mask == 1, float('-inf'))

    return mask  # Shape: [seq_len, seq_len]


def verify_shapes(tensor: torch.Tensor, expected_shape: Tuple[int, ...], name: str = "tensor") -> None:
    """
    Verify that a tensor has the expected shape, useful for debugging.

    During development, shape mismatches are a common source of bugs.
    This utility helps catch shape errors early with clear error messages.

    Args:
        tensor: The tensor to check
        expected_shape: Tuple of expected dimensions. Use None for dimensions that can vary.
        name: Name of the tensor for error messages

    Raises:
        AssertionError: If shape doesn't match

    Example:
        >>> x = torch.randn(32, 128, 512)
        >>> verify_shapes(x, (32, 128, 512), "input")  # Passes

        >>> verify_shapes(x, (None, 128, 512), "input")  # Passes (batch can vary)

        >>> verify_shapes(x, (32, 64, 512), "input")  # Raises AssertionError
        AssertionError: input shape mismatch: expected (32, 64, 512), got (32, 128, 512)

    Usage in model:
        >>> def forward(self, x):
        ...     verify_shapes(x, (None, None, self.d_model), "input")
        ...     # Process x...
    """
    if len(tensor.shape) != len(expected_shape):
        raise AssertionError(
            f"{name} has {len(tensor.shape)} dimensions, expected {len(expected_shape)}"
        )

    for i, (actual, expected) in enumerate(zip(tensor.shape, expected_shape)):
        if expected is not None and actual != expected:
            raise AssertionError(
                f"{name} shape mismatch at dimension {i}: "
                f"expected {expected_shape}, got {tensor.shape}"
            )


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count the total number of trainable parameters in a model.

    This is useful for understanding model size and comparing architectures.

    Args:
        model: PyTorch model

    Returns:
        Total number of trainable parameters

    Example:
        >>> model = GPTModel(config)
        >>> num_params = count_parameters(model)
        >>> print(f"Model has {num_params / 1e6:.2f}M parameters")
        Model has 37.42M parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_activation_function(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Get activation function by name.

    Provides a centralized way to select activation functions,
    making it easy to experiment with different activations.

    Args:
        name: Name of activation function ('gelu', 'relu', 'silu', etc.)

    Returns:
        PyTorch activation function

    Example:
        >>> activation = get_activation_function('gelu')
        >>> x = torch.randn(10, 512)
        >>> output = activation(x)

    Note:
        GELU is the standard choice for transformers (used in GPT, BERT).
        SiLU (Swish) is used in some modern architectures like LLaMA.
    """
    activations: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
        'gelu': F.gelu,
        'relu': F.relu,
        'silu': F.silu,  # Also known as Swish
        'tanh': torch.tanh,
    }

    if name not in activations:
        raise ValueError(f"Unknown activation: {name}. Choose from {list(activations.keys())}")

    return activations[name]


def print_model_summary(model: torch.nn.Module, config: Any) -> None:
    """
    Print a detailed summary of the model architecture.

    Args:
        model: The transformer model
        config: Model configuration

    Example:
        >>> model = GPTModel(config)
        >>> print_model_summary(model, config)
    """
    print("=" * 70)
    print("MODEL ARCHITECTURE SUMMARY")
    print("=" * 70)
    print("Model Type: GPT-style Decoder-only Transformer")
    print(f"Parameters: {count_parameters(model):,} ({count_parameters(model)/1e6:.2f}M)")
    print()
    print("Configuration:")
    print(f"  Vocabulary Size:      {config.vocab_size:>8,}")
    print(f"  Model Dimension:      {config.d_model:>8,}")
    print(f"  Number of Layers:     {config.n_layers:>8,}")
    print(f"  Attention Heads:      {config.n_heads:>8,}")
    print(f"  Head Dimension:       {config.d_head:>8,}")
    print(f"  FFN Dimension:        {config.d_ff:>8,}")
    print(f"  Max Sequence Length:  {config.max_seq_len:>8,}")
    print(f"  Dropout:              {config.dropout:>8.1%}")
    print()
    print("Architecture Choices:")
    print("  ✓ Pre-normalization (more stable training)")
    print("  ✓ RMSNorm (simpler than LayerNorm)")
    print("  ✓ Rotary Position Embeddings (better length extrapolation)")
    print("  ✓ GELU activation (standard for transformers)")
    print("  ✓ Causal masking (autoregressive generation)")
    print()
    print("Triton Optimization Targets:")
    print("  🎯 RMSNorm (Priority 1 - easiest)")
    print("  🎯 RoPE application (Priority 2 - pointwise ops)")
    print("  🎯 Fused GELU in MLP (Priority 3 - memory fusion)")
    print("  🎯 Flash Attention (Priority 4 - most impactful)")
    print("=" * 70)
