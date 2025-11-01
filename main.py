"""
Main Demo Script for Custom Transformer Model

This script demonstrates how to:
1. Create a model with custom configuration
2. Perform a forward pass
3. Generate text autoregressively
4. Inspect model components
5. Understand the shapes and data flow

This is a minimal example for learning purposes. For actual training,
you would need:
- A dataset (like TinyStories)
- A training loop with optimizer
- Gradient accumulation and mixed precision
- Learning rate scheduling
- Checkpointing and evaluation

Run this script to verify your model implementation works correctly!
"""

import torch
import torch.nn.functional as F

from model import ModelConfig, GPTModel, print_model_summary


# ============================================================================
# Helper Functions
# ============================================================================

def create_demo_config(vocab_size=1000, d_model=256, n_layers=4,
                       n_heads=4, d_ff=1024, max_seq_len=128, dropout=0.1):
    """
    Create a standard configuration for demo purposes.

    Uses smaller dimensions than production for faster execution
    and clearer educational demonstration.

    Args:
        vocab_size: Number of unique tokens (default: 1000)
        d_model: Model dimension (default: 256)
        n_layers: Number of transformer blocks (default: 4)
        n_heads: Number of attention heads (default: 4)
        d_ff: Feedforward dimension (default: 1024, 4x expansion)
        max_seq_len: Maximum sequence length (default: 128)
        dropout: Dropout probability (default: 0.1)

    Returns:
        ModelConfig instance for demo

    Example:
        >>> config = create_demo_config()  # Use defaults
        >>> config = create_demo_config(dropout=0.0)  # Override dropout
        >>> config = create_demo_config(n_layers=2, d_model=128)  # Tiny model
    """
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        dropout=dropout
    )


def run_generation_demo(model, prompt, name, description, temperature, top_k):
    """
    Run a single generation demo with specific sampling settings.

    This helper eliminates code duplication when demonstrating different
    generation strategies (greedy, sampling, creative).

    Args:
        model: The GPTModel instance
        prompt: Starting token sequence [batch=1, seq_len]
        name: Name for this generation method (e.g., "1. Greedy generation")
        description: Human-readable description of settings
        temperature: Sampling temperature (lower = more deterministic)
        top_k: Top-k filtering value (None = no filtering)

    Returns:
        Generated token sequence

    Example:
        >>> model = GPTModel(config)
        >>> prompt = torch.randint(0, 1000, (1, 10))
        >>> generated = run_generation_demo(
        ...     model, prompt,
        ...     name="Greedy",
        ...     description="temperature=0.1",
        ...     temperature=0.1,
        ...     top_k=None
        ... )
    """
    print(f"\n{name}: {description}")
    with torch.no_grad():
        generated = model.generate(
            prompt,
            max_new_tokens=20,
            temperature=temperature,
            top_k=top_k
        )
    print(f"   Generated: {generated[0].tolist()}")
    return generated


# ============================================================================
# Demo Functions
# ============================================================================

def demo_forward_pass():
    """
    Demonstrate a simple forward pass through the model.

    This shows:
    - How to create a model
    - How to prepare input
    - How to run forward pass
    - How to interpret output shapes
    """
    print("=" * 70)
    print("DEMO 1: Forward Pass")
    print("=" * 70)

    # Step 1: Create model configuration
    # We use small dimensions for quick testing
    config = create_demo_config()

    print(f"\nModel Configuration:")
    print(f"  Vocabulary Size: {config.vocab_size:,}")
    print(f"  Model Dimension: {config.d_model}")
    print(f"  Layers: {config.n_layers}")
    print(f"  Attention Heads: {config.n_heads}")
    print(f"  Head Dimension: {config.d_head}")
    print(f"  FFN Dimension: {config.d_ff}")
    print(f"  Max Sequence Length: {config.max_seq_len}")

    # Step 2: Create model
    print("\nInitializing model...")
    model = GPTModel(config)

    # Print model summary
    print_model_summary(model, config)

    # Step 3: Create dummy input (random token IDs)
    batch_size = 4
    seq_len = 32
    tokens = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    print(f"\nInput tokens shape: {tokens.shape}")
    print(f"  [batch_size={batch_size}, seq_len={seq_len}]")

    # Step 4: Forward pass
    print("\nRunning forward pass...")
    model.eval()  # Set to evaluation mode (disables dropout)

    with torch.no_grad():  # No gradient computation for inference
        logits, loss = model(tokens)

    print(f"\nOutput logits shape: {logits.shape}")
    print(f"  [batch_size={batch_size}, seq_len={seq_len}, vocab_size={config.vocab_size}]")

    # Step 5: Interpret output
    # Logits are unnormalized log probabilities for each token in vocabulary
    print("\nInterpreting output:")
    print(f"  For each position, we have {config.vocab_size} logits")
    print(f"  Higher logit = model thinks that token is more likely")

    # Get predictions for the last position
    last_position_logits = logits[0, -1, :]  # [vocab_size]
    predicted_token = torch.argmax(last_position_logits)
    print(f"\n  Predicted next token ID: {predicted_token.item()}")

    # Show top 5 predictions
    probs = F.softmax(last_position_logits, dim=-1)
    top_probs, top_indices = torch.topk(probs, k=5)
    print(f"\n  Top 5 predictions:")
    for i, (prob, idx) in enumerate(zip(top_probs, top_indices), 1):
        print(f"    {i}. Token {idx.item()}: {prob.item():.2%}")

    print("\n" + "=" * 70)


def demo_generation():
    """
    Demonstrate autoregressive text generation.

    This shows:
    - How to generate tokens one at a time
    - Temperature and top-k sampling
    - How sequence grows during generation
    """
    print("\nDEMO 2: Autoregressive Generation")
    print("=" * 70)

    # Create a small model for generation demo (no dropout for generation)
    config = create_demo_config(dropout=0.0)

    print("\nInitializing model for generation...")
    model = GPTModel(config)
    model.eval()

    # Starting sequence (prompt)
    prompt = torch.randint(0, config.vocab_size, (1, 10))  # [1, 10]
    print(f"\nPrompt tokens: {prompt[0].tolist()}")
    print(f"Prompt shape: {prompt.shape} [batch=1, seq_len=10]")

    # Generate tokens with different sampling strategies
    print("\nGenerating 20 new tokens with different sampling strategies...")
    print("(This is random since the model is not trained)")

    # Demonstrate three different generation approaches
    run_generation_demo(
        model, prompt,
        name="1. Greedy generation",
        description="temperature=0.1, top_k=None (more deterministic)",
        temperature=0.1,
        top_k=None
    )

    run_generation_demo(
        model, prompt,
        name="2. Sampling with top-k",
        description="temperature=1.0, top_k=50 (balanced randomness)",
        temperature=1.0,
        top_k=50
    )

    run_generation_demo(
        model, prompt,
        name="3. Creative generation",
        description="temperature=1.5, top_k=100 (more random/creative)",
        temperature=1.5,
        top_k=100
    )

    print("\nNote: Outputs are random because the model is untrained.")
    print("After training on TinyStories, it would generate coherent text!")

    print("\n" + "=" * 70)


def demo_component_shapes():
    """
    Demonstrate the shapes flowing through model components.

    This is educational - it shows exactly what happens at each layer.
    """
    print("\nDEMO 3: Component-wise Shape Inspection")
    print("=" * 70)

    # Use a smaller model (2 layers) for clearer demonstration
    config = create_demo_config(n_layers=2)
    model = GPTModel(config)

    # Create small input
    batch_size = 2
    seq_len = 8
    tokens = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    print(f"\nTracing shapes through the model:")
    print(f"Input tokens: {tokens.shape}")

    # Manually trace through components
    with torch.no_grad():
        # 1. Token embedding
        x = model.token_embedding(tokens)
        print(f"\nAfter token embedding: {x.shape}")
        print(f"  [batch={batch_size}, seq_len={seq_len}, d_model={config.d_model}]")

        # 2. First transformer block
        mask = model.causal_mask[:seq_len, :seq_len]
        print(f"\nCausal mask shape: {mask.shape}")
        print(f"  [seq_len={seq_len}, seq_len={seq_len}]")

        # Inside first block
        block = model.blocks[0]

        # Attention sub-layer
        x_norm = block.norm1(x)
        print(f"\nAfter RMSNorm (pre-attention): {x_norm.shape}")

        attn_out = block.attention(x_norm, mask=mask)
        print(f"After attention: {attn_out.shape}")

        x = x + attn_out  # Residual
        print(f"After residual connection: {x.shape}")

        # MLP sub-layer
        x_norm = block.norm2(x)
        print(f"\nAfter RMSNorm (pre-MLP): {x_norm.shape}")

        mlp_out = block.mlp(x_norm)
        print(f"After MLP: {mlp_out.shape}")

        x = x + mlp_out  # Residual
        print(f"After residual connection: {x.shape}")

        # 3. Output projection
        x = model.final_norm(x)
        print(f"\nAfter final RMSNorm: {x.shape}")

        logits = model.lm_head(x)
        print(f"After LM head: {logits.shape}")
        print(f"  [batch={batch_size}, seq_len={seq_len}, vocab_size={config.vocab_size}]")

    print("\n" + "=" * 70)


def demo_training_setup():
    """
    Show what a basic training setup would look like.

    This doesn't actually train, but shows the structure.
    """
    print("\nDEMO 4: Training Setup (Structure Only)")
    print("=" * 70)

    # Create model with standard demo config
    config = create_demo_config()
    model = GPTModel(config)

    print("\nTraining setup:")
    print("\n1. Model:")
    print(f"   Parameters: {model.get_num_params():,}")

    print("\n2. Optimizer:")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    print(f"   Type: AdamW")
    print(f"   Learning rate: 3e-4")
    print(f"   Weight decay: 0.1")

    print("\n3. Example training step:")

    # Dummy batch
    batch_size = 8
    seq_len = 64
    tokens = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    # In real training, targets would be tokens shifted by 1 position
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    print(f"   Batch shape: {tokens.shape}")

    # Training step
    model.train()
    optimizer.zero_grad()

    logits, loss = model(tokens, targets)
    print(f"   Loss: {loss.item():.4f}")

    loss.backward()
    print(f"   ✓ Computed gradients")

    optimizer.step()
    print(f"   ✓ Updated weights")

    print("\n4. What you need for real training:")
    print("   - Dataset: TinyStories or similar")
    print("   - DataLoader: Batch and shuffle data")
    print("   - Training loop: Iterate over epochs")
    print("   - Learning rate schedule: Warmup + decay")
    print("   - Gradient clipping: Prevent exploding gradients")
    print("   - Checkpointing: Save best models")
    print("   - Evaluation: Measure perplexity on validation set")
    print("   - Mixed precision: Use torch.cuda.amp for speed")

    print("\n" + "=" * 70)


def main():
    """Run all demos."""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 12 + "CUSTOM TRANSFORMER MODEL - DEMO" + " " * 24 + "║")
    print("║" + " " * 14 + "Built from First Principles" + " " * 27 + "║")
    print("╚" + "═" * 68 + "╝")
    print("\n")

    print("This demo showcases a minimal GPT-style transformer implementation.")
    print("The model is unoptimized PyTorch - perfect for learning and as a")
    print("foundation for future Triton kernel optimization.")
    print("\n")

    # Run demos
    demo_forward_pass()
    demo_generation()
    demo_component_shapes()
    demo_training_setup()

    print("\n")
    print("=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("\n1. Understanding the Code:")
    print("   - Read through each component in model/")
    print("   - Follow the shape transformations")
    print("   - Understand the mathematical operations")
    print("\n2. Triton Optimization (recommended order):")
    print("   - Start with RMSNorm (model/normalization.py)")
    print("   - Move to RoPE (model/embeddings.py)")
    print("   - Then fused GELU (model/mlp.py)")
    print("   - Finally Flash Attention (model/attention.py)")
    print("\n3. Training the Model:")
    print("   - Download TinyStories dataset")
    print("   - Write a training script")
    print("   - Train for a few epochs")
    print("   - Evaluate generation quality")
    print("\n4. Experimentation:")
    print("   - Try different model sizes")
    print("   - Experiment with hyperparameters")
    print("   - Compare with pre-trained models")
    print("\n" + "=" * 70)
    print("\nDone! Your transformer implementation is ready to use.")
    print("Check the code in model/ for detailed documentation.")
    print("\n")


if __name__ == "__main__":
    main()
