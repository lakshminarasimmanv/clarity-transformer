"""
Model Configuration for Custom Transformer

This module defines the hyperparameters and configuration for our transformer model.
All model dimensions and training settings are centralized here for easy experimentation.

References:
    - "Attention Is All You Need" (Vaswani et al., 2017)
    - GPT-2 architecture (Radford et al., 2019)
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """
    Configuration class for the transformer language model.

    This dataclass contains all hyperparameters needed to define the model architecture.
    We use reasonable defaults suitable for training on the TinyStories dataset.

    Attributes:
        vocab_size: Size of the vocabulary (number of unique tokens)
        d_model: Dimension of the model's hidden states (embedding dimension)
        n_layers: Number of transformer blocks to stack
        n_heads: Number of attention heads in multi-head attention
        d_ff: Dimension of the feedforward network (typically 4x d_model)
        max_seq_len: Maximum sequence length the model can handle
        dropout: Dropout probability for regularization

    Design Decisions:
        - d_model=512: Large enough to be expressive, small enough to train quickly
        - n_layers=6: Matches BERT-base depth, good for learning
        - n_heads=8: Standard choice, gives d_head=64 (d_model/n_heads)
        - d_ff=2048: Standard 4x expansion in MLP blocks
        - max_seq_len=1024: Suitable for story-length contexts

    Example:
        >>> config = ModelConfig()
        >>> print(f"Model will have {config.n_layers * config.n_heads} total attention heads")
        Model will have 48 total attention heads

        >>> # Custom configuration
        >>> small_config = ModelConfig(d_model=256, n_layers=4)
    """

    # Vocabulary and embeddings
    vocab_size: int = 10_000      # Number of tokens in vocabulary
    d_model: int = 512             # Model dimension (hidden size)

    # Architecture depth and width
    n_layers: int = 6              # Number of transformer blocks
    n_heads: int = 8               # Number of attention heads per block
    d_ff: int = 2048               # Feedforward intermediate dimension (4x expansion)

    # Sequence length
    max_seq_len: int = 1024        # Maximum context length

    # Regularization
    dropout: float = 0.1           # Dropout probability

    def __post_init__(self) -> None:
        """
        Validate configuration after initialization.

        Ensures that hyperparameters are compatible with each other.
        Most importantly, d_model must be divisible by n_heads so that
        each attention head gets an equal portion of the embedding dimension.

        Raises:
            AssertionError: If d_model is not divisible by n_heads
        """
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}). "
            f"Each head needs dimension d_head = d_model / n_heads = {self.d_model / self.n_heads}"
        )

    @property
    def d_head(self) -> int:
        """
        Compute dimension per attention head.

        In multi-head attention, we split the d_model dimension across n_heads.
        Each head operates on a d_head dimensional subspace.

        Returns:
            Dimension per attention head (d_model / n_heads)

        Example:
            >>> config = ModelConfig(d_model=512, n_heads=8)
            >>> config.d_head
            64
        """
        return self.d_model // self.n_heads

    def get_num_params(self, verbose: bool = False) -> int:
        """
        Estimate the total number of parameters in the model.

        This provides a rough calculation of model size, useful for
        understanding memory requirements and comparing architectures.

        Parameter breakdown:
            - Token embeddings: vocab_size * d_model
            - Per layer:
                - Attention QKV projections: 3 * d_model * d_model
                - Attention output projection: d_model * d_model
                - MLP: 2 * d_model * d_ff (up and down projections)
                - RMSNorm: 2 * d_model (one per sublayer)
            - Final layer: RMSNorm + output head

        Args:
            verbose: If True, print detailed parameter breakdown

        Returns:
            Estimated total number of trainable parameters

        Example:
            >>> config = ModelConfig()
            >>> num_params = config.get_num_params(verbose=True)
            >>> print(f"Model size: {num_params / 1e6:.2f}M parameters")
        """
        # Token embeddings
        embed_params = self.vocab_size * self.d_model

        # Per-layer parameters
        # Attention: QKV (3 * d_model^2) + output projection (d_model^2)
        attn_params = 4 * self.d_model * self.d_model

        # MLP: two linear layers (d_model -> d_ff -> d_model)
        mlp_params = 2 * self.d_model * self.d_ff

        # RMSNorm: one learnable scale parameter per dimension, two per layer
        norm_params = 2 * self.d_model

        # Total per layer
        layer_params = attn_params + mlp_params + norm_params

        # All layers
        total_layer_params = self.n_layers * layer_params

        # Final norm and output head (shares weights with embeddings in some models)
        final_params = self.d_model + self.vocab_size * self.d_model

        total = embed_params + total_layer_params + final_params

        if verbose:
            print("=" * 50)
            print("MODEL PARAMETER BREAKDOWN")
            print("=" * 50)
            print(f"Token Embeddings:        {embed_params:>12,} params")
            print(f"Layers ({self.n_layers}x):")
            print(f"  - Attention:           {attn_params:>12,} params/layer")
            print(f"  - MLP:                 {mlp_params:>12,} params/layer")
            print(f"  - RMSNorm:             {norm_params:>12,} params/layer")
            print(f"  - Per layer total:     {layer_params:>12,} params/layer")
            print(f"  - All layers:          {total_layer_params:>12,} params")
            print(f"Final Norm + Head:       {final_params:>12,} params")
            print("=" * 50)
            print(f"TOTAL:                   {total:>12,} params")
            print(f"                         {total/1e6:>12.2f}M params")
            print("=" * 50)

        return total
