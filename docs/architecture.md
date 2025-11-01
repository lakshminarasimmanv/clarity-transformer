# Model Architecture

This document provides a detailed explanation of the transformer architecture implemented in this project.

## Table of Contents

- [Overview](#overview)
- [Architecture Diagram](#architecture-diagram)
- [Components](#components)
  - [Token Embedding](#token-embedding)
  - [Rotary Position Embeddings (RoPE)](#rotary-position-embeddings-rope)
  - [RMSNorm](#rmsnorm)
  - [Multi-Head Attention](#multi-head-attention)
  - [Feedforward Network (MLP)](#feedforward-network-mlp)
  - [Transformer Block](#transformer-block)
  - [Language Model Head](#language-model-head)
- [Shape Transformations](#shape-transformations)
- [Design Decisions](#design-decisions)
- [Comparison to Other Architectures](#comparison-to-other-architectures)

---

## Overview

This project implements a **decoder-only transformer** architecture similar to GPT-2/GPT-3, but with modern improvements:

- **Pre-normalization** (norm before sub-layer) instead of post-norm
- **RMSNorm** instead of LayerNorm
- **Rotary Position Embeddings (RoPE)** instead of learned/sinusoidal embeddings
- **GELU activation** in feedforward layers
- **Causal masking** for autoregressive generation

### Key Properties

| Property | Value |
|----------|-------|
| Architecture Type | Decoder-Only Transformer |
| Attention Type | Causal Self-Attention |
| Position Encoding | Rotary Position Embeddings (RoPE) |
| Normalization | RMSNorm (Pre-norm) |
| Activation | GELU |
| Vocabulary | Configurable (default: GPT-2 tokenizer, 50257) |

---

## Architecture Diagram

```
Input Token IDs
      ↓
┌─────────────────────┐
│  Token Embedding    │  [B, T] → [B, T, d_model]
└─────────────────────┘
      ↓
┌─────────────────────────────────────────────────────────┐
│  Transformer Block 1                                     │
│  ┌────────────────┐                                     │
│  │   RMSNorm      │                                     │
│  └────────────────┘                                     │
│          ↓                                              │
│  ┌────────────────────────────────────────┐            │
│  │  Multi-Head Attention (with RoPE)      │            │
│  │  • Q, K, V projections                 │            │
│  │  • Apply RoPE to Q, K                  │            │
│  │  • Scaled dot-product attention        │            │
│  │  • Causal masking                      │            │
│  └────────────────────────────────────────┘            │
│          ↓                                              │
│     [Residual Connection]                               │
│          ↓                                              │
│  ┌────────────────┐                                     │
│  │   RMSNorm      │                                     │
│  └────────────────┘                                     │
│          ↓                                              │
│  ┌────────────────────────────────────────┐            │
│  │  Feedforward Network (MLP)             │            │
│  │  • Linear(d_model → d_ff)              │            │
│  │  • GELU activation                     │            │
│  │  • Linear(d_ff → d_model)              │            │
│  └────────────────────────────────────────┘            │
│          ↓                                              │
│     [Residual Connection]                               │
└─────────────────────────────────────────────────────────┘
      ↓
    [... N more transformer blocks ...]
      ↓
┌─────────────────────┐
│  Final RMSNorm      │
└─────────────────────┘
      ↓
┌─────────────────────┐
│  Language Model Head│  [B, T, d_model] → [B, T, vocab_size]
└─────────────────────┘
      ↓
   Logits / Loss
```

---

## Components

### Token Embedding

**File:** `model/embeddings.py` → `TokenEmbedding`

Converts token IDs to dense vectors.

```python
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        self.embedding = nn.Embedding(vocab_size, d_model)
```

**Shape Transformation:**
- Input: `[batch_size, seq_len]` (token IDs)
- Output: `[batch_size, seq_len, d_model]` (dense vectors)

**Key Points:**
- Embedding table: `[vocab_size, d_model]`
- No positional information added here (handled by RoPE)
- Initialized with normal distribution (std=0.02)

**Mathematical Formula:**
```
x_embedded[i] = embedding_table[token_ids[i]]
```

---

### Rotary Position Embeddings (RoPE)

**File:** `model/embeddings.py` → `RotaryPositionalEmbedding`

Encodes position information by rotating key and query vectors.

**Why RoPE?**

Traditional positional embeddings (learned or sinusoidal) are added to token embeddings. RoPE instead **rotates** the query and key vectors in attention, which:

1. Naturally encodes relative positions
2. Extends better to longer sequences than seen during training
3. Works directly in attention mechanism (no need to add embeddings)

**How It Works:**

1. **Precompute rotation angles** for each position:
   ```
   θ_i = base^(-2i/d_head) for i = 0, 1, ..., d_head/2 - 1
   angles[m, i] = m * θ_i  (m = position index)
   ```

2. **Convert to complex exponentials**:
   ```
   freqs_cis[m, i] = e^(i * angles[m, i]) = cos(angles[m, i]) + i*sin(angles[m, i])
   ```

3. **Apply rotation** to Q and K during attention:
   ```
   Q_rotated = Q_complex * freqs_cis
   K_rotated = K_complex * freqs_cis
   ```

**Shape Transformations:**
- Input: `[B, T, n_heads, d_head]`
- Output: `[B, T, n_heads, d_head]` (rotated)

**Key Hyperparameters:**
- `base`: 10000 (default, controls frequency range)
- Applied per attention head independently

**References:**
- [RoFormer paper](https://arxiv.org/abs/2104.09864)
- Used in LLaMA, PaLM, GPT-NeoX

---

### RMSNorm

**File:** `model/normalization.py` → `RMSNorm`

A simpler alternative to LayerNorm that normalizes using only the root mean square.

**Formula:**
```
RMSNorm(x) = (x / RMS(x)) * γ

where:
RMS(x) = √(mean(x²) + ε)
ε = 1e-6 (for numerical stability)
γ = learnable scale parameter
```

**Comparison to LayerNorm:**

| Feature | LayerNorm | RMSNorm |
|---------|-----------|---------|
| Formula | `(x - μ) / σ * γ + β` | `x / RMS(x) * γ` |
| Parameters | γ (scale), β (shift) | γ (scale) only |
| Computation | Mean, variance | RMS only |
| Speed | Slower | ~15-20% faster |
| Quality | Slightly better | Nearly equal |

**Why RMSNorm?**
- Simpler (fewer operations)
- Faster (no mean subtraction)
- Nearly equivalent performance
- Used in modern LLMs (LLaMA, Gopher)

**Shape Transformation:**
- Input: `[..., d_model]`
- Output: `[..., d_model]` (normalized)

---

### Multi-Head Attention

**File:** `model/attention.py` → `MultiHeadAttention`

The core mechanism that allows the model to focus on different parts of the input.

**High-Level Idea:**

Multi-head attention computes multiple attention patterns in parallel, allowing the model to attend to different aspects of the input simultaneously.

**Algorithm:**

```python
def forward(self, x):
    # 1. Project input to Q, K, V
    Q = self.q_proj(x)  # [B, T, d_model]
    K = self.k_proj(x)  # [B, T, d_model]
    V = self.v_proj(x)  # [B, T, d_model]

    # 2. Reshape to separate heads
    Q = Q.view(B, T, n_heads, d_head).transpose(1, 2)  # [B, n_heads, T, d_head]
    K = K.view(B, T, n_heads, d_head).transpose(1, 2)
    V = V.view(B, T, n_heads, d_head).transpose(1, 2)

    # 3. Apply RoPE to Q and K
    Q = rope(Q)  # Rotate query
    K = rope(K)  # Rotate key

    # 4. Compute attention scores
    scores = (Q @ K.transpose(-2, -1)) / √d_head  # [B, n_heads, T, T]

    # 5. Apply causal mask (prevent attending to future)
    scores = scores + mask  # mask[i,j] = 0 if i >= j else -inf

    # 6. Softmax to get attention weights
    attn_weights = softmax(scores, dim=-1)  # [B, n_heads, T, T]

    # 7. Apply dropout
    attn_weights = dropout(attn_weights)

    # 8. Weighted sum of values
    attn_output = attn_weights @ V  # [B, n_heads, T, d_head]

    # 9. Concatenate heads
    attn_output = attn_output.transpose(1, 2).contiguous()
    attn_output = attn_output.view(B, T, d_model)

    # 10. Output projection
    output = self.o_proj(attn_output)
    output = dropout(output)

    return output
```

**Key Components:**

1. **Q, K, V Projections**: Linear layers that transform input into queries, keys, values
2. **Multi-Head Split**: Divide d_model into n_heads × d_head
3. **Scaled Dot-Product**: Attention scores = (Q · K^T) / √d_head
4. **Causal Mask**: Ensures position i can only attend to positions ≤ i
5. **Softmax**: Convert scores to probability distribution
6. **Value Aggregation**: Weighted sum of values based on attention

**Hyperparameters:**
- `n_heads`: Number of attention heads (default: 8)
- `d_head`: Dimension per head = d_model / n_heads (default: 64)
- `dropout`: Dropout probability (default: 0.1)

**Why Causal Mask?**

In autoregressive generation, we generate tokens left-to-right. During training, we must prevent the model from "cheating" by looking at future tokens:

```
Causal Mask:
     t0   t1   t2   t3
t0 [ 0   -inf -inf -inf ]
t1 [ 0    0   -inf -inf ]
t2 [ 0    0    0   -inf ]
t3 [ 0    0    0    0   ]

Token at position i can attend to positions 0...i
```

---

### Feedforward Network (MLP)

**File:** `model/mlp.py` → `MLP`

A two-layer feedforward network with GELU activation.

**Architecture:**
```
Input [d_model]
   ↓
Linear(d_model → d_ff)    # Expansion
   ↓
GELU Activation
   ↓
Dropout
   ↓
Linear(d_ff → d_model)    # Contraction
   ↓
Dropout
   ↓
Output [d_model]
```

**Formula:**
```
MLP(x) = W2 * GELU(W1 * x + b1) + b2
```

**Key Points:**
- **Expansion factor**: d_ff = 4 × d_model (standard in transformers)
- **GELU activation**: Smoother than ReLU, better for transformers
- **Dropout**: Applied after each linear layer

**Why GELU?**

GELU (Gaussian Error Linear Unit) is a smooth approximation to ReLU:

```
GELU(x) ≈ x * Φ(x)

where Φ(x) is the CDF of standard normal distribution
```

Benefits over ReLU:
- Smooth (differentiable everywhere)
- Non-monotonic (small negative values → small negative outputs)
- Better gradient flow
- Standard in GPT/BERT

---

### Transformer Block

**File:** `model/transformer.py` → `TransformerBlock`

Combines attention and MLP with **pre-normalization** and residual connections.

**Pre-Norm Architecture:**
```python
def forward(self, x, mask):
    # Attention sub-layer (pre-norm)
    x = x + self.attention(self.norm1(x), mask)

    # MLP sub-layer (pre-norm)
    x = x + self.mlp(self.norm2(x))

    return x
```

**Why Pre-Norm?**

| Post-Norm (Original Transformer) | Pre-Norm (Modern) |
|----------------------------------|-------------------|
| `x = Norm(x + Sublayer(x))` | `x = x + Sublayer(Norm(x))` |
| Harder to train (gradients) | Easier to train |
| Requires warmup | Less sensitive to LR |
| Used in original paper | Used in GPT-3, LLaMA |

Pre-norm is now standard because:
- More stable training
- Better gradient flow
- Can train deeper models
- Less sensitive to initialization

---

### Language Model Head

**File:** `model/transformer.py` → Final linear layer

Projects hidden states to vocabulary logits.

```python
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
logits = self.lm_head(hidden_states)  # [B, T, d_model] → [B, T, vocab_size]
```

**Loss Computation:**
```python
# Flatten for cross-entropy
logits_flat = logits.view(-1, vocab_size)      # [B*T, vocab_size]
targets_flat = targets.view(-1)                 # [B*T]

# Cross-entropy loss
loss = F.cross_entropy(logits_flat, targets_flat)
```

**Inference:**
```python
# Get next token prediction
next_token_logits = logits[:, -1, :]           # [B, vocab_size]
next_token = torch.argmax(next_token_logits, dim=-1)  # [B]
```

---

## Shape Transformations

Complete shape journey through the model (batch=2, seq_len=128):

```
Token IDs:              [2, 128]
   ↓ Token Embedding
Embeddings:             [2, 128, 512]
   ↓ Transformer Block 1
   ├─ RMSNorm:          [2, 128, 512]
   ├─ Attention:
   │  ├─ Q proj:        [2, 128, 512]
   │  ├─ Reshape:       [2, 8, 128, 64]  (8 heads, 64 dim/head)
   │  ├─ RoPE:          [2, 8, 128, 64]
   │  ├─ Scores:        [2, 8, 128, 128]
   │  ├─ Softmax:       [2, 8, 128, 128]
   │  ├─ Value sum:     [2, 8, 128, 64]
   │  └─ Concat:        [2, 128, 512]
   ├─ Residual:         [2, 128, 512]
   ├─ RMSNorm:          [2, 128, 512]
   ├─ MLP:
   │  ├─ Expand:        [2, 128, 2048]
   │  ├─ GELU:          [2, 128, 2048]
   │  └─ Contract:      [2, 128, 512]
   └─ Residual:         [2, 128, 512]
   ↓ [... more blocks ...]
Final Norm:             [2, 128, 512]
   ↓ LM Head
Logits:                 [2, 128, 50257]
```

---

## Design Decisions

### 1. Pre-Norm vs Post-Norm

**Choice:** Pre-Norm

**Reasoning:**
- More stable training (especially for deep models)
- Better gradient flow
- Standard in modern LLMs (GPT-3, LLaMA, PaLM)
- Allows training without careful LR warmup

### 2. RMSNorm vs LayerNorm

**Choice:** RMSNorm

**Reasoning:**
- Simpler (fewer operations)
- ~15-20% faster
- Nearly identical quality
- Used in LLaMA, Gopher

### 3. RoPE vs Learned/Sinusoidal Embeddings

**Choice:** RoPE

**Reasoning:**
- Better length extrapolation
- Encodes relative positions naturally
- No parameter overhead
- State-of-the-art in modern LLMs

### 4. GELU vs ReLU

**Choice:** GELU

**Reasoning:**
- Smooth activation (better gradients)
- Standard in GPT/BERT
- Empirically better for transformers

### 5. Causal Attention Only

**Choice:** Decoder-only architecture

**Reasoning:**
- Simpler than encoder-decoder
- Sufficient for language modeling
- Same architecture as GPT family
- Easier to scale

---

## Comparison to Other Architectures

### vs Original Transformer (Vaswani et al., 2017)

| Feature | Original | This Implementation |
|---------|----------|---------------------|
| Architecture | Encoder-Decoder | Decoder-Only |
| Normalization | LayerNorm (Post-norm) | RMSNorm (Pre-norm) |
| Position Encoding | Sinusoidal | RoPE |
| Activation | ReLU | GELU |
| Use Case | Translation | Language Modeling |

### vs GPT-2 (Radford et al., 2019)

| Feature | GPT-2 | This Implementation |
|---------|-------|---------------------|
| Architecture | Decoder-Only ✓ | Decoder-Only ✓ |
| Normalization | LayerNorm (Pre-norm) | RMSNorm (Pre-norm) |
| Position Encoding | Learned | RoPE |
| Activation | GELU ✓ | GELU ✓ |

### vs LLaMA (Touvron et al., 2023)

| Feature | LLaMA | This Implementation |
|---------|-------|---------------------|
| Architecture | Decoder-Only ✓ | Decoder-Only ✓ |
| Normalization | RMSNorm (Pre-norm) ✓ | RMSNorm (Pre-norm) ✓ |
| Position Encoding | RoPE ✓ | RoPE ✓ |
| Activation | SwiGLU | GELU |

**Main Difference:** LLaMA uses SwiGLU (a more complex activation), we use GELU for simplicity.

---

## Next Steps

- [Training Guide](training.md) - How to train the model
- [Triton Optimization](triton-optimization.md) - Performance optimization roadmap
- [Evaluation Guide](evaluation.md) - How to evaluate model quality

---

## References

1. Vaswani et al. (2017) - [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Radford et al. (2019) - [Language Models are Unsupervised Multitask Learners](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
3. Su et al. (2021) - [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
4. Zhang & Sennrich (2019) - [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
5. Touvron et al. (2023) - [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
6. Dao et al. (2022) - [Flash Attention](https://arxiv.org/abs/2205.14135)
