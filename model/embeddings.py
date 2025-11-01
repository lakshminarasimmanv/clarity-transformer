"""
Embedding Layers for Transformer

This module implements token embeddings and Rotary Position Embeddings (RoPE).

RoPE is a modern approach to encoding positional information directly into
the attention mechanism, used in models like LLaMA, PaLM, and GPT-NeoX.

References:
    - "RoFormer: Enhanced Transformer with Rotary Position Embedding"
      (Su et al., 2021) https://arxiv.org/abs/2104.09864
    - LLaMA paper (Touvron et al., 2023)
"""

from typing import Tuple

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Token embedding layer that converts token IDs to dense vectors.

    This is a simple learned lookup table that maps each token in the vocabulary
    to a d_model dimensional vector. These embeddings are learned during training.

    Args:
        vocab_size: Size of the vocabulary
        d_model: Dimension of embeddings

    Shape:
        Input: [batch_size, seq_len] (token IDs)
        Output: [batch_size, seq_len, d_model] (embedded vectors)

    Example:
        >>> embed = TokenEmbedding(vocab_size=10000, d_model=512)
        >>> tokens = torch.randint(0, 10000, (32, 128))  # [batch, seq_len]
        >>> embedded = embed(tokens)
        >>> print(embedded.shape)
        torch.Size([32, 128, 512])

    Note:
        In some models (like GPT-2), the token embedding matrix is tied with
        the output projection (language modeling head) to reduce parameters.
        This is called "weight tying" or "tied embeddings".
    """

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        # Embedding lookup table: [vocab_size, d_model]
        # Each row represents the embedding vector for one token
        self.embedding = nn.Embedding(vocab_size, d_model)

        # Note: Weight initialization is handled by GPTModel._init_weights()
        # which applies initialization to all submodules via self.apply()
        # See transformer.py for the initialization strategy

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Look up embeddings for input tokens.

        Args:
            tokens: Token IDs of shape [batch_size, seq_len]

        Returns:
            Embedded vectors of shape [batch_size, seq_len, d_model]
        """
        # Look up embeddings for each token
        # tokens: [batch, seq_len] -> [batch, seq_len, d_model]
        embeddings = self.embedding(tokens)

        # Note on Embedding Scaling:
        # ------------------------
        # The original Transformer paper and GPT-2 scale embeddings by sqrt(d_model).
        # This is ONLY needed when using ADDITIVE positional embeddings:
        #     output = token_embedding + positional_embedding
        #
        # The scaling helps balance the magnitudes of these two summed components,
        # preventing positional embeddings from dominating.
        #
        # However, our model uses RoPE (Rotary Position Embeddings), which applies
        # positional information through ROTATION of Q/K matrices in attention,
        # not by adding to embeddings. Therefore, scaling is NOT needed here.
        #
        # If you switch to learned/sinusoidal positional embeddings, enable scaling:
        #     embeddings = embeddings * math.sqrt(self.d_model)
        #
        # See: "Attention Is All You Need" Section 3.4

        return embeddings  # type: ignore[no-any-return]


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for encoding position information.

    Instead of adding positional embeddings to token embeddings, RoPE encodes
    position by rotating the query and key vectors in attention. This has
    several advantages:
        1. Relative position encoding (models relative distances naturally)
        2. Better length extrapolation (works on longer sequences than trained on)
        3. No extra parameters (position info comes from rotation angles)

    Mathematical Intuition:
        RoPE applies a rotation to pairs of dimensions in Q and K based on position.
        For position m and dimension pair (2i, 2i+1):

        [q_2i    ]     [cos(mθ_i)  -sin(mθ_i)] [q_2i    ]
        [q_2i+1  ]  =  [sin(mθ_i)   cos(mθ_i)] [q_2i+1  ]

        Where θ_i = 10000^(-2i/d) is the frequency for dimension pair i.

    Why it works:
        When computing attention scores Q·K^T, the rotation creates a dot product
        that depends on the relative position difference (m - n) between tokens,
        giving the model awareness of token distances.

    Args:
        d_head: Dimension per attention head (must be even)
        max_seq_len: Maximum sequence length to precompute
        base: Base for computing frequencies (default: 10000)

    Shape:
        Input:  [batch, seq_len, n_heads, d_head]
        Output: [batch, seq_len, n_heads, d_head]

    Example:
        >>> rope = RotaryPositionalEmbedding(d_head=64, max_seq_len=1024)
        >>> q = torch.randn(32, 128, 8, 64)  # [batch, seq, heads, d_head]
        >>> q_rotated = rope(q, offset=0)
        >>> print(q_rotated.shape)
        torch.Size([32, 128, 8, 64])

    TRITON TARGET (Priority 2):
        RoPE application is an excellent Triton target because:
        1. Element-wise operations (rotation is applied independently per position)
        2. Simple trigonometric operations (sin/cos)
        3. Called for both Q and K in every attention layer
        4. Memory-bound (benefits from kernel fusion)

        Triton kernel would:
        - Fuse rotation computation and application
        - Eliminate intermediate tensors
        - Improve memory bandwidth utilization

    References:
        - Original paper: https://arxiv.org/abs/2104.09864
        - Used in: LLaMA, PaLM, GPT-NeoX, CodeGen
    """

    def __init__(self, d_head: int, max_seq_len: int = 2048, base: float = 10000.0):
        """
        Initialize RoPE with precomputed frequency tensors.

        Args:
            d_head: Dimension per attention head (must be even for rotation pairs)
            max_seq_len: Maximum sequence length for precomputation
            base: Base for frequency calculation (10000 in original paper)
        """
        super().__init__()
        assert d_head % 2 == 0, "d_head must be even for rotation pairs"

        self.d_head = d_head
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute frequency tensor for efficiency
        # This is done once and reused for all positions
        self._precompute_freqs_cis()

    def _precompute_freqs_cis(self) -> None:
        """
        Precompute complex exponentials for rotations.

        We use complex numbers to represent 2D rotations:
        e^(iθ) = cos(θ) + i*sin(θ)

        This allows us to represent rotation as complex multiplication,
        which is more elegant and efficient than matrix multiplication.

        Computation:
        1. Calculate frequencies θ_i for each dimension pair
        2. Calculate angles mθ_i for each position m
        3. Convert to complex exponentials e^(i*mθ_i) = cos(mθ_i) + i*sin(mθ_i)
        """
        # Step 1: Compute frequency for each dimension pair
        # θ_i = base^(-2i/d_head) for i = 0, 1, ..., d_head/2 - 1
        # Shape: [d_head // 2]
        dim_indices = torch.arange(0, self.d_head // 2).float()
        freqs = 1.0 / (self.base ** (2.0 * dim_indices / self.d_head))

        # Step 2: Compute position indices
        # m = 0, 1, 2, ..., max_seq_len - 1
        # Shape: [max_seq_len]
        positions = torch.arange(self.max_seq_len).float()

        # Step 3: Compute angles mθ_i for all positions and dimensions
        # Outer product: [max_seq_len, 1] x [1, d_head//2] -> [max_seq_len, d_head//2]
        angles = torch.outer(positions, freqs)

        # Step 4: Convert to complex exponentials
        # e^(i*θ) = cos(θ) + i*sin(θ)
        # Shape: [max_seq_len, d_head//2] (complex numbers)
        freqs_cis = torch.polar(torch.ones_like(angles), angles)

        # Register as buffer (not a parameter, but part of model state)
        # This ensures it moves with the model to GPU/CPU
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """
        Apply rotary position embedding to input tensor.

        Args:
            x: Input tensor of shape [batch, seq_len, n_heads, d_head]
            offset: Position offset (useful for cached key-value in inference)

        Returns:
            Rotated tensor of same shape

        Algorithm:
            1. Reshape x into complex numbers (pair adjacent dimensions)
            2. Get rotation angles for positions [offset : offset + seq_len]
            3. Multiply by complex exponentials (apply rotation)
            4. Reshape back to real numbers

        Shape transformations:
            x:              [batch, seq_len, n_heads, d_head]
            x_complex:      [batch, seq_len, n_heads, d_head//2] (complex)
            freqs:          [seq_len, d_head//2] (complex)
            rotated:        [batch, seq_len, n_heads, d_head//2] (complex)
            output:         [batch, seq_len, n_heads, d_head] (real)
        """
        batch_size, seq_len, n_heads, d_head = x.shape

        # Ensure we have precomputed frequencies for this sequence length
        assert seq_len + offset <= self.max_seq_len, (
            f"Sequence length {seq_len} + offset {offset} exceeds max_seq_len {self.max_seq_len}"
        )

        # Step 1: Reshape x into complex numbers
        # View pairs of adjacent dimensions (2i, 2i+1) as complex numbers
        # [batch, seq_len, n_heads, d_head] -> [batch, seq_len, n_heads, d_head//2, 2]
        x_reshaped = x.reshape(batch_size, seq_len, n_heads, d_head // 2, 2)

        # Convert pairs to complex: [real, imag] -> real + i*imag
        # [batch, seq_len, n_heads, d_head//2, 2] -> [batch, seq_len, n_heads, d_head//2]
        x_complex = torch.view_as_complex(x_reshaped)

        # Step 2: Get rotation angles for current positions
        # [seq_len, d_head//2]
        freqs = self.freqs_cis[offset : offset + seq_len]  # type: ignore[index]

        # Step 3: Apply rotation by complex multiplication
        # Broadcasting: [batch, seq_len, n_heads, d_head//2] * [seq_len, d_head//2]
        # The freqs tensor is broadcast over batch and n_heads dimensions
        rotated = x_complex * freqs.unsqueeze(0).unsqueeze(2)

        # Step 4: Convert back to real tensor
        # [batch, seq_len, n_heads, d_head//2] -> [batch, seq_len, n_heads, d_head//2, 2]
        rotated_real = torch.view_as_real(rotated)

        # Reshape back to original shape
        # [batch, seq_len, n_heads, d_head//2, 2] -> [batch, seq_len, n_heads, d_head]
        output = rotated_real.reshape(batch_size, seq_len, n_heads, d_head)

        return output

    def extra_repr(self) -> str:
        """Extra info for print()."""
        return f"d_head={self.d_head}, max_seq_len={self.max_seq_len}, base={self.base}"


def apply_rotary_emb(q: torch.Tensor, k: torch.Tensor, rope: RotaryPositionalEmbedding) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Helper function to apply RoPE to both Q and K tensors.

    This is a convenience function since we need to apply the same
    rotation to both queries and keys in attention.

    Args:
        q: Query tensor [batch, seq_len, n_heads, d_head]
        k: Key tensor [batch, seq_len, n_heads, d_head]
        rope: RotaryPositionalEmbedding instance

    Returns:
        Tuple of (rotated_q, rotated_k) with same shapes

    Example:
        >>> rope = RotaryPositionalEmbedding(d_head=64)
        >>> q = torch.randn(32, 128, 8, 64)
        >>> k = torch.randn(32, 128, 8, 64)
        >>> q_rot, k_rot = apply_rotary_emb(q, k, rope)
    """
    q_rotated = rope(q)
    k_rotated = rope(k)
    return q_rotated, k_rotated
