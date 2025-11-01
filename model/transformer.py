"""
Transformer Model Architecture

This module implements the complete GPT-style transformer model by composing
all the components: embeddings, attention, MLP, and normalization.

The architecture follows modern best practices:
- Pre-normalization (more stable training)
- RMSNorm (simpler than LayerNorm)
- RoPE (better positional encoding)
- Causal masking (autoregressive generation)

References:
    - "Attention Is All You Need" (Vaswani et al., 2017)
    - "Language Models are Unsupervised Multitask Learners" (Radford et al., 2019) - GPT-2
    - "LLaMA: Open and Efficient Foundation Language Models" (Touvron et al., 2023)
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .embeddings import TokenEmbedding
from .attention import MultiHeadAttention
from .mlp import MLP
from .normalization import RMSNorm
from .utils import create_causal_mask


class TransformerBlock(nn.Module):
    """
    Single Transformer Block (Layer).

    A transformer block consists of two sub-layers:
    1. Multi-Head Self-Attention
    2. Position-wise Feedforward Network (MLP)

    Each sub-layer has:
    - Pre-normalization (RMSNorm before the sub-layer)
    - Residual connection (add input to output)

    Architecture (Pre-Norm):
        x = x + Attention(RMSNorm(x))
        x = x + MLP(RMSNorm(x))

    Why Pre-Norm?
        Pre-norm (normalize before sub-layer) is more stable than post-norm
        (normalize after sub-layer). It prevents gradient explosion in deep models.

        Pre-norm:  x = x + SubLayer(Norm(x))
        Post-norm: x = Norm(x + SubLayer(x))

        Modern models (GPT-3, LLaMA) use pre-norm for better training dynamics.

    Why Residual Connections?
        Residual connections (skip connections) allow gradients to flow directly
        through the network, enabling training of very deep models (100+ layers).
        They also help preserve information from earlier layers.

    Args:
        config: Model configuration

    Shape:
        Input:  [batch_size, seq_len, d_model]
        Output: [batch_size, seq_len, d_model]

    Example:
        >>> config = ModelConfig(d_model=512, n_heads=8, d_ff=2048)
        >>> block = TransformerBlock(config)
        >>> x = torch.randn(32, 128, 512)
        >>> output = block(x, mask=None)
        >>> print(output.shape)
        torch.Size([32, 128, 512])
    """

    def __init__(self, config: ModelConfig):
        """
        Initialize a transformer block.

        Args:
            config: ModelConfig containing all hyperparameters
        """
        super().__init__()
        self.config = config

        # Layer normalization for attention sub-layer
        self.norm1 = RMSNorm(config.d_model)

        # Multi-head self-attention
        self.attention = MultiHeadAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len
        )

        # Layer normalization for MLP sub-layer
        self.norm2 = RMSNorm(config.d_model)

        # Position-wise feedforward network
        self.mlp = MLP(
            d_model=config.d_model,
            d_ff=config.d_ff,
            dropout=config.dropout
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through the transformer block.

        Applies pre-norm architecture:
        1. Normalize -> Attention -> Residual
        2. Normalize -> MLP -> Residual

        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            mask: Optional attention mask [seq_len, seq_len]

        Returns:
            Output tensor [batch_size, seq_len, d_model]

        Algorithm:
            # Attention sub-layer with residual connection
            normalized = RMSNorm(x)
            attn_output = MultiHeadAttention(normalized, mask)
            x = x + attn_output  # Residual connection

            # MLP sub-layer with residual connection
            normalized = RMSNorm(x)
            mlp_output = MLP(normalized)
            x = x + mlp_output  # Residual connection

        Shape transformations:
            x:           [B, T, d_model]
            norm1(x):    [B, T, d_model]  # Normalized
            attn:        [B, T, d_model]  # After attention
            x + attn:    [B, T, d_model]  # Residual connection
            norm2(x):    [B, T, d_model]  # Normalized again
            mlp:         [B, T, d_model]  # After MLP
            output:      [B, T, d_model]  # Final residual
        """
        # Sub-layer 1: Multi-Head Self-Attention with residual connection
        # Pre-norm: normalize input before attention
        normalized = self.norm1(x)

        # Apply attention
        attn_output = self.attention(normalized, mask=mask)

        # Residual connection: add input to attention output
        # This allows gradients to flow directly through the network
        x = x + attn_output

        # Sub-layer 2: MLP with residual connection
        # Pre-norm: normalize input before MLP
        normalized = self.norm2(x)

        # Apply MLP
        mlp_output = self.mlp(normalized)

        # Residual connection: add input to MLP output
        x = x + mlp_output

        return x


class GPTModel(nn.Module):
    """
    GPT-style Decoder-Only Transformer Language Model.

    This is a complete autoregressive language model that predicts the next
    token given previous tokens. It's decoder-only (no encoder) and uses
    causal masking to prevent looking at future tokens.

    Architecture Overview:
        1. Token Embedding: Convert token IDs to vectors
        2. N Transformer Blocks: Stack of attention + MLP layers
        3. Final Normalization: RMSNorm before output
        4. Language Model Head: Project to vocabulary logits

    Key Properties:
        - Autoregressive: Generates one token at a time, left-to-right
        - Causal: Each position can only attend to previous positions
        - Decoder-only: No separate encoder (unlike original Transformer)

    Args:
        config: Model configuration containing all hyperparameters

    Shape:
        Input (tokens):     [batch_size, seq_len]
        Output (logits):    [batch_size, seq_len, vocab_size]

    Example:
        >>> config = ModelConfig(vocab_size=10000, d_model=512, n_layers=6)
        >>> model = GPTModel(config)
        >>> tokens = torch.randint(0, 10000, (32, 128))  # [batch, seq_len]
        >>> logits = model(tokens)
        >>> print(logits.shape)
        torch.Size([32, 128, 10000])

        >>> # Get next token prediction
        >>> next_token_logits = logits[:, -1, :]  # [batch, vocab_size]
        >>> next_token = torch.argmax(next_token_logits, dim=-1)  # [batch]

    Training:
        During training, we pass the entire sequence and predict next tokens
        for all positions in parallel (teacher forcing). Causal masking ensures
        each position only sees previous tokens.

    Inference:
        During generation, we predict one token at a time and append it to
        the sequence, then predict the next token autoregressively.

    TRITON OPTIMIZATION ROADMAP:
        Start with these in order of difficulty:
        1. RMSNorm (easiest, appears 2*n_layers + 1 times)
        2. RoPE application (appears n_layers times in attention)
        3. Fused GELU in MLP (appears n_layers times)
        4. Flash Attention (most complex but most impactful)

        After implementing custom kernels, you can swap them in by
        replacing the corresponding nn.Module with your Triton version.
    """

    def __init__(self, config: ModelConfig):
        """
        Initialize the GPT model.

        Args:
            config: ModelConfig with all hyperparameters
        """
        super().__init__()
        self.config = config

        # Token embeddings: convert token IDs to dense vectors
        # Shape: [vocab_size, d_model]
        self.token_embedding = TokenEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model
        )

        # Stack of transformer blocks
        # Each block contains attention + MLP with residual connections
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # Final layer normalization before output projection
        self.final_norm = RMSNorm(config.d_model)

        # Language model head: project to vocabulary logits
        # This is a linear layer: [d_model] -> [vocab_size]
        # Weight shape: [vocab_size, d_model]
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Optional: Weight tying (share embeddings with output projection)
        # This reduces parameters and often improves performance
        # Uncomment to enable:
        # self.lm_head.weight = self.token_embedding.embedding.weight

        # Precompute causal mask (cached for efficiency)
        # This mask prevents attention to future positions
        self.register_buffer(
            "causal_mask",
            create_causal_mask(config.max_seq_len),
            persistent=False  # Don't save in state_dict
        )

        # Initialize weights
        self.apply(self._init_weights)

        # Report model size
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Initialized GPT model with {n_params:,} parameters ({n_params/1e6:.2f}M)")

    def _init_weights(self, module: nn.Module) -> None:
        """
        Initialize model weights.

        This is called recursively on all modules via self.apply().
        Different types of layers get different initialization strategies.

        Initialization is crucial for training stability and convergence speed.

        Args:
            module: A PyTorch module (Linear, Embedding, etc.)
        """
        if isinstance(module, nn.Linear):
            # Initialize linear layers with Xavier/Glorot uniform
            # This maintains variance across layers
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            # Initialize embeddings with normal distribution
            # std = 1/sqrt(d_model) is a common choice
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the model.

        Args:
            tokens: Input token IDs [batch_size, seq_len]
            targets: Target token IDs for loss calculation [batch_size, seq_len]
                     If provided, returns (logits, loss). If None, returns (logits, None).

        Returns:
            Tuple of (logits, loss):
                - logits: [batch_size, seq_len, vocab_size]
                - loss: scalar tensor (if targets provided) or None

        Algorithm:
            1. Embed tokens into vectors
            2. Pass through N transformer blocks
            3. Apply final normalization
            4. Project to vocabulary logits
            5. Compute loss (if targets provided)

        Shape transformations:
            tokens:         [B, T]              # Input token IDs
            embedded:       [B, T, d_model]     # After embedding
            hidden:         [B, T, d_model]     # After transformer blocks
            normalized:     [B, T, d_model]     # After final norm
            logits:         [B, T, vocab_size]  # After LM head

        Training example:
            >>> model = GPTModel(config)
            >>> tokens = torch.randint(0, config.vocab_size, (32, 128))
            >>> targets = torch.randint(0, config.vocab_size, (32, 128))
            >>> logits, loss = model(tokens, targets)
            >>> loss.backward()  # Compute gradients

        Inference example:
            >>> model.eval()
            >>> with torch.no_grad():
            ...     tokens = torch.tensor([[1, 2, 3]])  # Starting tokens
            ...     logits, _ = model(tokens)
            ...     next_token = torch.argmax(logits[:, -1, :], dim=-1)
        """
        batch_size, seq_len = tokens.shape

        # Verify sequence length doesn't exceed maximum
        assert seq_len <= self.config.max_seq_len, (
            f"Sequence length {seq_len} exceeds maximum {self.config.max_seq_len}"
        )

        # Step 1: Embed tokens
        # [B, T] -> [B, T, d_model]
        x = self.token_embedding(tokens)

        # Step 2: Get causal mask for this sequence length
        # Extract the appropriate portion of the precomputed mask
        # [max_seq_len, max_seq_len] -> [seq_len, seq_len]
        mask = self.causal_mask[:seq_len, :seq_len]  # type: ignore[index]

        # Step 3: Pass through transformer blocks
        # Each block applies attention + MLP with residual connections
        # Shape stays: [B, T, d_model]
        for block in self.blocks:
            x = block(x, mask=mask)

        # Step 4: Apply final layer normalization
        # [B, T, d_model] -> [B, T, d_model]
        x = self.final_norm(x)

        # Step 5: Project to vocabulary logits
        # [B, T, d_model] -> [B, T, vocab_size]
        logits = self.lm_head(x)

        # Step 6: Compute loss (if targets provided)
        loss = None
        if targets is not None:
            # Reshape for cross entropy loss
            # Logits: [B, T, vocab_size] -> [B*T, vocab_size]
            # Targets: [B, T] -> [B*T]
            logits_flat = logits.view(-1, logits.size(-1))
            targets_flat = targets.view(-1)

            # Compute cross entropy loss
            # This measures how well we predict the target tokens
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: Optional[int] = None) -> torch.Tensor:
        """
        Generate new tokens autoregressively.

        This implements simple greedy/sampling generation. For better quality,
        you'd want to implement beam search, nucleus sampling, etc.

        Args:
            tokens: Starting tokens [batch_size, seq_len]
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature (higher = more random)
                        1.0 = no change, <1.0 = more confident, >1.0 = more random
            top_k: If set, only sample from top k most likely tokens

        Returns:
            Generated tokens [batch_size, seq_len + max_new_tokens]

        Example:
            >>> model.eval()
            >>> prompt = torch.tensor([[1, 2, 3]])  # Starting tokens
            >>> generated = model.generate(prompt, max_new_tokens=50, temperature=0.8)
            >>> print(generated.shape)
            torch.Size([1, 53])  # 3 prompt + 50 generated

        Algorithm:
            For each new token:
            1. Get logits for last position
            2. Apply temperature scaling
            3. Optionally apply top-k filtering
            4. Sample from distribution
            5. Append to sequence
            6. Repeat
        """
        self.eval()  # Set to evaluation mode

        for _ in range(max_new_tokens):
            # If sequence is longer than max_seq_len, use only the last max_seq_len tokens
            # This allows generation of arbitrarily long sequences
            tokens_cond = tokens if tokens.size(1) <= self.config.max_seq_len else tokens[:, -self.config.max_seq_len:]

            # Forward pass to get logits
            logits, _ = self(tokens_cond)

            # Get logits for the last position (next token prediction)
            # [batch, seq_len, vocab_size] -> [batch, vocab_size]
            logits = logits[:, -1, :]

            # Apply temperature scaling
            # Lower temperature -> more confident/deterministic
            # Higher temperature -> more random/creative
            logits = logits / temperature

            # Optional: Top-k filtering
            # Only consider the k most likely tokens
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float('-inf')

            # Convert logits to probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample next token from probability distribution
            next_token = torch.multinomial(probs, num_samples=1)

            # Append next token to sequence
            tokens = torch.cat([tokens, next_token], dim=1)

        return tokens

    def get_num_params(self, non_embedding: bool = False) -> int:
        """
        Get the number of parameters in the model.

        Args:
            non_embedding: If True, exclude embedding parameters

        Returns:
            Number of parameters

        Example:
            >>> model = GPTModel(config)
            >>> total_params = model.get_num_params()
            >>> non_emb_params = model.get_num_params(non_embedding=True)
            >>> print(f"Total: {total_params:,}, Non-embedding: {non_emb_params:,}")
        """
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if non_embedding:
            n_params -= self.token_embedding.embedding.weight.numel()
        return n_params
