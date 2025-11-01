"""
Multi-Head Attention for Transformer

This module implements the core attention mechanism from "Attention Is All You Need".
Multi-head attention allows the model to jointly attend to information from different
representation subspaces at different positions.

Attention is the key innovation that makes transformers work - it allows the model
to dynamically focus on relevant parts of the input sequence.

References:
    - "Attention Is All You Need" (Vaswani et al., 2017)
    - "Flash Attention" (Dao et al., 2022) - for future optimization ideas
"""

from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .embeddings import RotaryPositionalEmbedding


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism with Rotary Position Embeddings.

    Attention allows each position in the sequence to attend to (look at) all
    positions in the previous layer and compute a weighted combination of their values.

    Core Idea:
        For each query position, we compute:
        1. How much to attend to each key position (attention scores)
        2. Weighted sum of values based on attention scores

    Mathematical Formula:
        Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_head)) @ V

    Multi-Head Mechanism:
        Instead of one attention function, we run multiple "heads" in parallel,
        each learning to attend to different aspects of the input.

        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) @ W_o
        where head_i = Attention(Q @ W_q^i, K @ W_k^i, V @ W_v^i)

    Why Multiple Heads?
        Different heads can learn to focus on different types of relationships:
        - One head might focus on syntax
        - Another on semantic similarity
        - Another on positional relationships
        This provides richer representations than single-head attention.

    Args:
        d_model: Model dimension (input/output dimension)
        n_heads: Number of attention heads
        dropout: Dropout probability
        max_seq_len: Maximum sequence length for RoPE

    Shape:
        Input:  [batch_size, seq_len, d_model]
        Output: [batch_size, seq_len, d_model]

    Example:
        >>> attn = MultiHeadAttention(d_model=512, n_heads=8, dropout=0.1)
        >>> x = torch.randn(32, 128, 512)  # [batch, seq_len, d_model]
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([32, 128, 512])

    TRITON TARGET (Priority 4 - Most Impactful):
        Flash Attention is a highly optimized attention algorithm that:
        1. Reduces memory usage from O(N²) to O(N)
        2. Speeds up attention by 2-4x
        3. Allows training on much longer sequences

        This is the most impactful optimization but also the most complex.
        Recommended to implement RMSNorm and RoPE kernels first for learning.

        Key optimizations in Flash Attention:
        - Tiling: Process attention in blocks that fit in SRAM
        - Online softmax: Compute softmax incrementally without materializing full matrix
        - Kernel fusion: Fuse attention computation into fewer memory operations

    References:
        - Original paper: https://arxiv.org/abs/2205.14135
        - FlashAttention-2: https://arxiv.org/abs/2307.08691
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1, max_seq_len: int = 2048):
        """
        Initialize Multi-Head Attention.

        Args:
            d_model: Total dimension of the model (must be divisible by n_heads)
            n_heads: Number of parallel attention heads
            dropout: Dropout probability for attention weights and output
            max_seq_len: Maximum sequence length (for RoPE precomputation)
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads  # Dimension per head

        # Linear projections for Q, K, V
        # Each projects from d_model to d_model, then we split across heads
        # Weight shapes: [d_model, d_model]
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        # Output projection after concatenating heads
        # Combines information from all heads back into d_model dimension
        # Weight shape: [d_model, d_model]
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Rotary Position Embeddings
        # Applied to Q and K to encode positional information
        self.rope = RotaryPositionalEmbedding(d_head=self.d_head, max_seq_len=max_seq_len)

        # Dropout for regularization
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Scaling factor for attention scores
        # Dividing by sqrt(d_head) prevents softmax from saturating
        self.scale = 1.0 / math.sqrt(self.d_head)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """
        Initialize projection matrices.

        We use Xavier initialization which is appropriate for linear layers.
        Some models (like GPT-2) use additional scaling for deeper networks.
        """
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.o_proj.weight)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of multi-head attention.

        This is self-attention: Q, K, V all come from the same input x.
        For cross-attention (like in encoder-decoder), you'd pass separate
        tensors for queries vs keys/values.

        Algorithm:
            1. Project input to Q, K, V
            2. Split into multiple heads
            3. Apply RoPE to Q and K
            4. Compute attention scores: Q @ K^T
            5. Scale scores and apply causal mask
            6. Apply softmax to get attention weights
            7. Apply dropout to attention weights
            8. Compute weighted sum of values: weights @ V
            9. Concatenate heads and project with output layer

        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            mask: Optional attention mask [seq_len, seq_len]
                  Values of -inf mask out positions

        Returns:
            Output tensor [batch_size, seq_len, d_model]

        Shape transformations (for clarity):
            x:              [B, T, d_model]           B=batch, T=seq_len
            q, k, v:        [B, T, d_model]           After projection
            q, k, v:        [B, T, n_heads, d_head]   After reshape
            q, k, v:        [B, n_heads, T, d_head]   After transpose (for matmul)
            scores:         [B, n_heads, T, T]        After Q @ K^T
            attn_weights:   [B, n_heads, T, T]        After softmax
            attn_output:    [B, n_heads, T, d_head]   After weights @ V
            attn_output:    [B, T, n_heads, d_head]   After transpose
            attn_output:    [B, T, d_model]           After reshape (concat heads)
            output:         [B, T, d_model]           After output projection
        """
        batch_size, seq_len, d_model = x.shape

        # Step 1: Project to Q, K, V
        # Each projection: [B, T, d_model] -> [B, T, d_model]
        q = self.q_proj(x)  # Queries: "what am I looking for?"
        k = self.k_proj(x)  # Keys: "what do I contain?"
        v = self.v_proj(x)  # Values: "what information do I have?"

        # Step 2: Reshape and split into multiple heads
        # [B, T, d_model] -> [B, T, n_heads, d_head]
        # This splits the d_model dimension into n_heads of size d_head
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head)

        # Step 3: Apply Rotary Position Embeddings to Q and K
        # RoPE encodes positional information through rotation
        # Shape stays: [B, T, n_heads, d_head]
        q = self.rope(q)
        k = self.rope(k)

        # Step 4: Transpose for batch matrix multiplication
        # [B, T, n_heads, d_head] -> [B, n_heads, T, d_head]
        # This puts heads in the batch dimension for parallel computation
        q = q.transpose(1, 2)  # [B, n_heads, T, d_head]
        k = k.transpose(1, 2)  # [B, n_heads, T, d_head]
        v = v.transpose(1, 2)  # [B, n_heads, T, d_head]

        # Step 5: Compute attention scores
        # Q @ K^T gives us similarity between each query and key
        # [B, n_heads, T, d_head] @ [B, n_heads, d_head, T] -> [B, n_heads, T, T]
        # scores[i,j] = how much query i attends to key j
        scores = torch.matmul(q, k.transpose(-2, -1))  # [B, n_heads, T, T]

        # Step 6: Scale scores by sqrt(d_head)
        # This prevents scores from becoming too large (which would make softmax saturate)
        # Larger dimensions -> larger dot products -> need more scaling
        scores = scores * self.scale

        # Step 7: Apply causal mask (if provided)
        # Mask out future positions with -inf so they get 0 probability after softmax
        if mask is not None:
            # mask: [T, T] -> broadcast to [B, n_heads, T, T]
            scores = scores + mask

        # Step 8: Apply softmax to get attention weights
        # Softmax normalizes scores to probabilities (sum to 1)
        # [B, n_heads, T, T] -> [B, n_heads, T, T]
        attn_weights = F.softmax(scores, dim=-1)

        # Step 9: Apply dropout to attention weights
        # Randomly zero out some attention connections for regularization
        attn_weights = self.attn_dropout(attn_weights)

        # Step 10: Compute weighted sum of values
        # Attention weights tell us how much to weight each value
        # [B, n_heads, T, T] @ [B, n_heads, T, d_head] -> [B, n_heads, T, d_head]
        attn_output = torch.matmul(attn_weights, v)

        # Step 11: Transpose back and concatenate heads
        # [B, n_heads, T, d_head] -> [B, T, n_heads, d_head]
        attn_output = attn_output.transpose(1, 2)

        # [B, T, n_heads, d_head] -> [B, T, d_model]
        # This concatenates all heads back into a single d_model dimension
        attn_output = attn_output.contiguous().view(batch_size, seq_len, d_model)

        # Step 12: Apply output projection
        # Combine information from all heads with a learned linear transformation
        # [B, T, d_model] -> [B, T, d_model]
        output = self.o_proj(attn_output)

        # Step 13: Apply dropout to output
        output = self.resid_dropout(output)

        return output  # type: ignore[no-any-return]

    def extra_repr(self) -> str:
        """
        Extra representation for print().

        Example:
            >>> attn = MultiHeadAttention(512, 8)
            >>> print(attn)
            MultiHeadAttention(
              d_model=512, n_heads=8, d_head=64, dropout=0.1
              ...
            )
        """
        return f"d_model={self.d_model}, n_heads={self.n_heads}, d_head={self.d_head}"


def visualize_attention_pattern(attn_weights: torch.Tensor, tokens: Optional[List[str]] = None) -> None:
    """
    Utility function to visualize attention patterns (for debugging/analysis).

    Attention patterns show which tokens the model is focusing on.
    This is useful for understanding what the model has learned.

    Args:
        attn_weights: Attention weights [batch, n_heads, seq_len, seq_len]
        tokens: Optional list of token strings for labeling

    Example:
        >>> import matplotlib.pyplot as plt
        >>> # After forward pass, capture attention weights
        >>> attn_weights = model.get_attention_weights()  # Custom method
        >>> visualize_attention_pattern(attn_weights[0, 0])  # First batch, first head

    Note:
        This requires matplotlib. For production code, you'd want to
        implement proper visualization tools or use libraries like BertViz.
    """
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    # Take first batch, average over heads
    if attn_weights.dim() == 4:
        attn_weights = attn_weights[0].mean(0)  # [seq_len, seq_len]

    # Convert to numpy
    attn_np = attn_weights.detach().cpu().numpy()

    # Create heatmap
    plt.figure(figsize=(10, 10))
    plt.imshow(attn_np, cmap='viridis', aspect='auto')
    plt.colorbar()
    plt.title("Attention Pattern")
    plt.xlabel("Key Position")
    plt.ylabel("Query Position")

    if tokens:
        plt.xticks(range(len(tokens)), tokens, rotation=90)
        plt.yticks(range(len(tokens)), tokens)

    plt.tight_layout()
    plt.show()
