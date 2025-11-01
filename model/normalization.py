"""
Normalization Layers for Transformer

This module implements RMSNorm (Root Mean Square Normalization), a simpler
and faster alternative to LayerNorm used in modern language models like LLaMA.

RMSNorm is an excellent first target for Triton optimization due to its
simplicity and prevalence in the model (2 per transformer block).

References:
    - "Root Mean Square Layer Normalization" (Zhang & Sennrich, 2019)
      https://arxiv.org/abs/1910.07467
    - Used in: T5, LLaMA, Gopher, Chinchilla
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.

    RMSNorm normalizes the input by its root mean square (RMS), which is
    simpler than LayerNorm because it doesn't subtract the mean (no centering).

    Mathematical Formula:
        RMS(x) = sqrt(mean(x²) + ε)
        output = (x / RMS(x)) * scale

    Where:
        - x: input tensor
        - ε (eps): small constant for numerical stability
        - scale: learnable per-dimension scaling parameter

    Comparison with LayerNorm:
        LayerNorm:  y = (x - mean(x)) / std(x) * γ + β
        RMSNorm:    y = x / RMS(x) * γ

    Advantages over LayerNorm:
        1. Simpler computation (no mean subtraction)
        2. Faster (10-15% speedup in practice)
        3. Similar performance in most tasks
        4. Easier to implement in custom kernels

    Args:
        d_model: Dimension of the model (normalization dimension)
        eps: Small constant for numerical stability (default: 1e-6)

    Shape:
        Input: [batch_size, seq_len, d_model]
        Output: [batch_size, seq_len, d_model]

    Example:
        >>> norm = RMSNorm(d_model=512)
        >>> x = torch.randn(32, 128, 512)  # [batch, seq_len, d_model]
        >>> output = norm(x)
        >>> print(output.shape)
        torch.Size([32, 128, 512])

        >>> # Verify normalization: RMS should be approximately 1.0
        >>> rms = torch.sqrt(torch.mean(output ** 2, dim=-1))
        >>> print(f"RMS after normalization: {rms.mean():.4f}")
        RMS after normalization: 1.0032  # Close to 1.0 (scaled by learnable parameter)

    TRITON TARGET (Priority 1 - Easiest):
        This is an excellent first kernel to implement in Triton because:
        1. Element-wise operations (easy to parallelize)
        2. Simple reduction (RMS calculation)
        3. Appears frequently (2x per transformer block)
        4. Easy to verify correctness

        Triton kernel would:
        - Fuse the RMS computation and normalization into a single kernel
        - Reduce memory bandwidth (no intermediate tensors)
        - Improve performance by 2-3x over naive PyTorch

        Key operations to fuse:
        1. Compute x²
        2. Reduce to mean
        3. Compute rsqrt (reciprocal square root)
        4. Multiply x by rsqrt and scale
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        """
        Initialize RMSNorm layer.

        Args:
            d_model: Dimension to normalize over (last dimension)
            eps: Small epsilon for numerical stability in sqrt
        """
        super().__init__()
        self.eps = eps

        # Learnable scale parameter (often called 'gamma' or 'weight' in literature)
        # Initialized to ones so the layer starts as identity
        # Shape: [d_model]
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMS normalization to the input.

        Algorithm:
            1. Compute variance: mean of squared input along last dimension
            2. Compute RMS: sqrt(variance + eps)
            3. Normalize: divide input by RMS
            4. Scale: multiply by learnable scale parameter

        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]

        Returns:
            Normalized tensor of same shape as input

        Shape transformation:
            x:          [batch, seq_len, d_model]
            variance:   [batch, seq_len, 1]        # After mean over d_model
            rms:        [batch, seq_len, 1]        # After sqrt
            normalized: [batch, seq_len, d_model]  # After division
            output:     [batch, seq_len, d_model]  # After scaling

        Numerical stability:
            - We add eps before sqrt to avoid division by zero
            - Using torch.rsqrt (reciprocal sqrt) is faster than sqrt + division
        """
        # Step 1: Compute mean of squares along the last dimension (d_model)
        # x²: [batch, seq_len, d_model]
        # variance: [batch, seq_len, 1]  (keepdim=True for broadcasting)
        variance = x.pow(2).mean(dim=-1, keepdim=True)

        # Step 2: Compute reciprocal RMS for efficient normalization
        # We use torch.rsqrt (reciprocal square root) which computes 1/sqrt(x)
        # This is more efficient than sqrt followed by division, and is the
        # pattern used in Triton kernels for RMSNorm
        # inv_rms: [batch, seq_len, 1]
        inv_rms = torch.rsqrt(variance + self.eps)

        # Step 3: Normalize by multiplying by reciprocal RMS
        # normalized: [batch, seq_len, d_model]
        # Broadcasting: each position is multiplied by its reciprocal RMS
        normalized = x * inv_rms

        # Step 4: Scale by learnable parameter
        # self.scale: [d_model]
        # Broadcasting: scale is applied element-wise to last dimension
        # output: [batch, seq_len, d_model]
        output = normalized * self.scale

        return output

    def extra_repr(self) -> str:
        """
        Extra representation for print() and str().

        Returns string representation for better debugging output.

        Example:
            >>> norm = RMSNorm(512, eps=1e-6)
            >>> print(norm)
            RMSNorm(d_model=512, eps=1e-06)
        """
        return f"d_model={self.scale.shape[0]}, eps={self.eps}"


class LayerNorm(nn.Module):
    """
    Standard Layer Normalization (included for comparison).

    This is the traditional LayerNorm from "Attention Is All You Need".
    We primarily use RMSNorm in our model, but include this for reference.

    Formula:
        mean = mean(x)
        variance = mean((x - mean)²)
        output = (x - mean) / sqrt(variance + eps) * scale + bias

    Args:
        d_model: Dimension to normalize over
        eps: Small constant for numerical stability

    Note:
        PyTorch's nn.LayerNorm already exists, but we implement it here
        for educational purposes to show the difference from RMSNorm.

    Comparison:
        RMSNorm: 2 operations (mean of squares, scale)
        LayerNorm: 4 operations (mean, subtract, variance, scale+shift)

    TRITON NOTE:
        LayerNorm is also a good Triton target, but RMSNorm is simpler
        and sufficient for most modern models.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply Layer Normalization.

        Args:
            x: Input tensor [batch, seq_len, d_model]

        Returns:
            Normalized tensor of same shape
        """
        # Compute mean and variance along last dimension
        mean = x.mean(dim=-1, keepdim=True)  # [batch, seq_len, 1]
        variance = x.var(dim=-1, keepdim=True, unbiased=False)  # [batch, seq_len, 1]

        # Normalize
        normalized = (x - mean) / torch.sqrt(variance + self.eps)

        # Scale and shift
        output = normalized * self.scale + self.bias

        return output

    def extra_repr(self) -> str:
        return f"d_model={self.scale.shape[0]}, eps={self.eps}"
