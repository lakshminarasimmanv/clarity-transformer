"""
MLP (Feedforward) Block for Transformer

This module implements the position-wise feedforward network that appears
in each transformer block. It's a simple two-layer MLP with an activation
function in between.

The MLP provides the model's capacity for non-linear transformations,
complementing the attention mechanism which is primarily linear (followed by softmax).

References:
    - "Attention Is All You Need" (Vaswani et al., 2017)
    - GLU Variants paper (Shazeer, 2020) - discusses activation functions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """
    Position-wise Feed-Forward Network (MLP block).

    This is a two-layer feedforward network applied independently to each position.
    The same network is applied to every position, but the positions don't interact
    (unlike attention where positions interact).

    Architecture:
        x -> Linear(d_model -> d_ff) -> GELU -> Dropout -> Linear(d_ff -> d_model) -> Dropout

    Mathematical Formula:
        MLP(x) = Linear_2(Dropout(GELU(Linear_1(x))))

    Where:
        - Linear_1: d_model -> d_ff (expansion)
        - GELU: Gaussian Error Linear Unit activation
        - Linear_2: d_ff -> d_model (compression)
        - d_ff typically = 4 * d_model (standard expansion ratio)

    Why 4x expansion?
        The 4x expansion (d_model -> 4*d_model -> d_model) provides the model
        with a wide intermediate representation, allowing it to learn complex
        non-linear transformations. This is a hyperparameter that can be tuned.

    Args:
        d_model: Input/output dimension
        d_ff: Intermediate (hidden) dimension (typically 4 * d_model)
        dropout: Dropout probability for regularization

    Shape:
        Input:  [batch_size, seq_len, d_model]
        Hidden: [batch_size, seq_len, d_ff]
        Output: [batch_size, seq_len, d_model]

    Example:
        >>> mlp = MLP(d_model=512, d_ff=2048, dropout=0.1)
        >>> x = torch.randn(32, 128, 512)  # [batch, seq_len, d_model]
        >>> output = mlp(x)
        >>> print(output.shape)
        torch.Size([32, 128, 512])

    TRITON TARGET (Priority 3):
        The GELU activation can be fused with the linear layers for better efficiency:
        1. Fused Linear + GELU: Compute matmul and activation in one kernel
        2. Reduces memory traffic (no intermediate tensor storage)
        3. Significant speedup for memory-bound operations

        Triton kernel would:
        - Fuse W@x + bias + GELU(x) into a single kernel
        - Eliminate intermediate activation storage
        - Improve performance by 20-30% on this block
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        Initialize MLP block.

        Args:
            d_model: Model dimension (input and output)
            d_ff: Feedforward intermediate dimension (typically 4 * d_model)
            dropout: Dropout probability for regularization
        """
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff

        # First linear layer: expand from d_model to d_ff
        # Weight shape: [d_ff, d_model]
        # This creates a wider representation for more expressive power
        self.fc1 = nn.Linear(d_model, d_ff)

        # Second linear layer: compress from d_ff back to d_model
        # Weight shape: [d_model, d_ff]
        # This projects back to the original dimension for residual connection
        self.fc2 = nn.Linear(d_ff, d_model)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """
        Initialize weights with appropriate scaling.

        We use Xavier/Glorot initialization which scales weights by 1/sqrt(fan_in).
        This helps maintain stable activations throughout the network.

        For deeper models, additional scaling (like in GPT-2) can be applied
        to account for the residual path accumulation.
        """
        # Xavier uniform initialization for linear layers
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)

        # Initialize biases to zero
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the MLP.

        Algorithm:
            1. Expand: Project from d_model to d_ff
            2. Activate: Apply GELU non-linearity
            3. Dropout: Apply dropout for regularization
            4. Compress: Project from d_ff back to d_model
            5. Dropout: Apply dropout again

        Args:
            x: Input tensor [batch_size, seq_len, d_model]

        Returns:
            Output tensor [batch_size, seq_len, d_model]

        Shape transformations:
            x:              [batch, seq_len, d_model]
            after fc1:      [batch, seq_len, d_ff]      # Expanded
            after gelu:     [batch, seq_len, d_ff]      # Activated
            after fc2:      [batch, seq_len, d_model]   # Compressed back
            after dropout:  [batch, seq_len, d_model]   # Regularized
            output:         [batch, seq_len, d_model]   # Final output

        TRITON OPTIMIZATION OPPORTUNITY:
            The pattern Linear -> GELU -> Linear appears frequently.
            A fused kernel could compute:
            1. Fused matmul + GELU: y = GELU(x @ W1^T + b1)
            2. Fused matmul: out = (y @ W2^T + b2)
            3. Apply dropout after fusion

            This would eliminate intermediate tensor materialization and
            improve memory bandwidth utilization.
        """
        # Step 1: First linear projection (expansion)
        # [batch, seq_len, d_model] -> [batch, seq_len, d_ff]
        x = self.fc1(x)

        # Step 2: Apply GELU activation
        # GELU(x) = x * Φ(x), where Φ is the CDF of standard normal distribution
        # GELU is smoother than ReLU and works better for transformers
        # [batch, seq_len, d_ff] -> [batch, seq_len, d_ff]
        x = F.gelu(x)

        # Step 3: Second linear projection (compression)
        # [batch, seq_len, d_ff] -> [batch, seq_len, d_model]
        x = self.fc2(x)

        # Step 4: Apply dropout for regularization
        # Standard transformer pattern: dropout only after final projection
        # This matches GPT-2, BERT, LLaMA implementations
        # [batch, seq_len, d_model] -> [batch, seq_len, d_model]
        x = self.dropout(x)

        return x

    def extra_repr(self) -> str:
        """
        Extra representation for print() and str().

        Example:
            >>> mlp = MLP(512, 2048, 0.1)
            >>> print(mlp)
            MLP(
              d_model=512, d_ff=2048, expansion=4.0x, dropout=0.1
              (fc1): Linear(in_features=512, out_features=2048, bias=True)
              (fc2): Linear(in_features=2048, out_features=512, bias=True)
              (dropout): Dropout(p=0.1, inplace=False)
            )
        """
        expansion = self.d_ff / self.d_model
        return f"d_model={self.d_model}, d_ff={self.d_ff}, expansion={expansion}x, dropout={self.dropout.p}"


class SwiGLU(nn.Module):
    """
    SwiGLU activation function (alternative to GELU MLP).

    SwiGLU is a gated activation function that has shown better performance
    in some recent models (LLaMA, PaLM). It's more complex than GELU but
    provides better expressiveness.

    Formula:
        SwiGLU(x) = Swish(x * W_gate) ⊙ (x * W_up)
        where Swish(x) = x * sigmoid(x)

    This requires 3 linear projections instead of 2:
        - W_gate: d_model -> d_ff
        - W_up: d_model -> d_ff
        - W_down: d_ff -> d_model

    Args:
        d_model: Model dimension
        d_ff: Feedforward dimension
        dropout: Dropout probability

    Note:
        We include this for reference, but use the simpler GELU MLP in our main model.
        Feel free to experiment with SwiGLU if you want to explore different architectures!

    References:
        - "GLU Variants Improve Transformer" (Shazeer, 2020)
        - Used in: LLaMA, PaLM
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with SwiGLU activation.

        Args:
            x: Input [batch, seq_len, d_model]

        Returns:
            Output [batch, seq_len, d_model]
        """
        # Gate branch: apply swish activation
        gate = F.silu(self.w_gate(x))  # SiLU is same as Swish

        # Up branch: no activation
        up = self.w_up(x)

        # Element-wise multiply (gating)
        hidden = gate * up

        # Dropout
        hidden = self.dropout(hidden)

        # Project back down
        output = self.w_down(hidden)
        output = self.dropout(output)

        return output  # type: ignore[no-any-return]
