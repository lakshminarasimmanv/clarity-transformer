# Triton Optimization Roadmap

A systematic guide to optimizing the transformer model with custom Triton kernels.

## Why Triton?

**Triton** is a programming language for writing GPU kernels that:
- Is easier than CUDA (Python-like syntax)
- Automatically handles memory coalescing and tiling
- Generates optimal PTX code
- Allows fine-grained control over GPU execution

**Goal:** Replace PyTorch operations with custom Triton kernels for 10-20x inference speedup.

---

## Optimization Strategy

We follow a **bottom-up** approach:

1. Start with simple, frequently called operations (RMSNorm)
2. Move to medium complexity (RoPE, fused activations)
3. Tackle complex kernels (Flash Attention)
4. Fuse entire blocks (attention + MLP fusion)

Each phase builds on the previous, maintaining correctness through testing.

---

## Phase 1: RMSNorm Kernel (EASY)

**Target:** `model/normalization.py` → `RMSNorm`

### Why Start Here?

- **Simple operation**: Just RMS + scale
- **High frequency**: Appears 2N+1 times (N = number of layers)
  - Before each attention layer
  - Before each MLP layer
  - After final transformer block
- **Easy to test**: Compare outputs with PyTorch version
- **Moderate speedup**: 15-20% faster than PyTorch

### Current PyTorch Implementation

```python
def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: [batch, seq_len, d_model]

    # Compute RMS
    rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)

    # Normalize and scale
    x_normed = x / rms
    output = x_normed * self.weight

    return output
```

### Triton Implementation

```python
import triton
import triton.language as tl

@triton.jit
def rms_norm_kernel(
    x_ptr,           # Input pointer
    w_ptr,           # Weight pointer
    y_ptr,           # Output pointer
    stride_batch,    # Stride along batch dim
    stride_seq,      # Stride along sequence dim
    d_model: tl.constexpr,  # Model dimension
    eps: tl.constexpr,      # Epsilon for stability
    BLOCK_SIZE: tl.constexpr,  # Block size (tuning parameter)
):
    # Get program ID
    pid = tl.program_id(0)

    # Compute offsets for this thread block
    row_start = pid * d_model
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < d_model

    # Load input row
    x = tl.load(x_ptr + row_start + col_offsets, mask=mask, other=0.0)

    # Compute RMS
    x_squared = x * x
    mean_squared = tl.sum(x_squared, axis=0) / d_model
    rms = tl.sqrt(mean_squared + eps)

    # Normalize
    x_normed = x / rms

    # Load weights and scale
    w = tl.load(w_ptr + col_offsets, mask=mask, other=1.0)
    y = x_normed * w

    # Store output
    tl.store(y_ptr + row_start + col_offsets, y, mask=mask)


def rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    batch, seq_len, d_model = x.shape

    # Flatten batch and sequence dimensions
    x_flat = x.view(-1, d_model)
    y = torch.empty_like(x_flat)

    # Launch kernel
    grid = (batch * seq_len,)  # One block per row
    BLOCK_SIZE = triton.next_power_of_2(d_model)

    rms_norm_kernel[grid](
        x_flat, weight, y,
        x_flat.stride(0), x_flat.stride(1),
        d_model, eps, BLOCK_SIZE
    )

    return y.view(batch, seq_len, d_model)
```

### Testing

```python
import torch
from model.normalization import RMSNorm

# Create test inputs
batch, seq_len, d_model = 2, 128, 512
x = torch.randn(batch, seq_len, d_model, device='cuda')

# PyTorch version
norm_pytorch = RMSNorm(d_model).cuda()
y_pytorch = norm_pytorch(x)

# Triton version
y_triton = rms_norm_triton(x, norm_pytorch.weight)

# Compare
diff = (y_pytorch - y_triton).abs().max()
print(f"Max difference: {diff.item():.2e}")  # Should be < 1e-5

# Benchmark
import triton.testing
@triton.testing.perf_report(...)
def benchmark():
    # Compare PyTorch vs Triton speeds
```

### Expected Speedup

- Latency: 15-20% faster
- Throughput: Minimal (RMSNorm is not bandwidth-bound)

### Integration

Replace in `model/normalization.py`:

```python
class RMSNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton and x.is_cuda:
            return rms_norm_triton(x, self.weight, self.eps)
        else:
            # Fallback to PyTorch
            return self._pytorch_forward(x)
```

---

## Phase 2: RoPE Kernel (MEDIUM)

**Target:** `model/embeddings.py` → `RotaryPositionalEmbedding`

### Why RoPE?

- **Frequency**: Appears N times (once per attention layer)
- **Memory-bound**: Lots of element-wise operations
- **Good speedup**: 2-3x faster
- **Prepares for attention fusion**

### Current PyTorch Implementation

```python
def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
    # x: [batch, seq_len, n_heads, d_head]
    seq_len = x.size(1)

    # Reshape to pairs
    x_reshaped = x.view(*x.shape[:-1], -1, 2)
    x_complex = torch.view_as_complex(x_reshaped)

    # Get rotation angles
    freqs = self.freqs_cis[offset : offset + seq_len]

    # Apply rotation
    x_rotated = x_complex * freqs

    # Convert back to real
    x_out = torch.view_as_real(x_rotated)
    return x_out.flatten(-2)
```

### Triton Implementation

```python
@triton.jit
def rope_kernel(
    q_ptr, k_ptr,                # Q and K pointers
    freqs_cos_ptr, freqs_sin_ptr,  # Precomputed cos/sin
    q_out_ptr, k_out_ptr,        # Output pointers
    batch_size, seq_len, n_heads, d_head,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one sequence element
    pid = tl.program_id(0)

    # Decompose pid into batch, seq, head indices
    head_idx = pid % n_heads
    seq_idx = (pid // n_heads) % seq_len
    batch_idx = pid // (n_heads * seq_len)

    # Load Q and K vectors
    offset = batch_idx * (seq_len * n_heads * d_head) + \\
             seq_idx * (n_heads * d_head) + \\
             head_idx * d_head

    # Process pairs of dimensions
    for i in range(0, d_head, 2):
        # Load real/imaginary parts
        q0 = tl.load(q_ptr + offset + i)
        q1 = tl.load(q_ptr + offset + i + 1)
        k0 = tl.load(k_ptr + offset + i)
        k1 = tl.load(k_ptr + offset + i + 1)

        # Load rotation angle
        freq_idx = seq_idx * (d_head // 2) + (i // 2)
        cos_val = tl.load(freqs_cos_ptr + freq_idx)
        sin_val = tl.load(freqs_sin_ptr + freq_idx)

        # Apply rotation (complex multiplication)
        q0_rot = q0 * cos_val - q1 * sin_val
        q1_rot = q0 * sin_val + q1 * cos_val
        k0_rot = k0 * cos_val - k1 * sin_val
        k1_rot = k0 * sin_val + k1 * cos_val

        # Store results
        tl.store(q_out_ptr + offset + i, q0_rot)
        tl.store(q_out_ptr + offset + i + 1, q1_rot)
        tl.store(k_out_ptr + offset + i, k0_rot)
        tl.store(k_out_ptr + offset + i + 1, k1_rot)
```

### Expected Speedup

- Latency: 2-3x faster
- Critical for long sequences

---

## Phase 3: Fused GELU + Linear (MEDIUM)

**Target:** `model/mlp.py` → MLP forward pass

### Why Fuse?

- **Eliminate intermediate tensors**: GELU output doesn't need to be materialized
- **Reduce memory traffic**: One read/write instead of two
- **Good speedup**: 1.5-2x faster

### Current Implementation

```python
def forward(self, x):
    # Two separate operations
    hidden = self.w_up(x)          # Linear
    hidden = F.gelu(hidden)        # GELU
    # ... rest of MLP
```

### Fused Kernel

```python
@triton.jit
def fused_linear_gelu_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    M, N, K,  # Matrix dimensions
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Matrix multiplication + GELU in one kernel
    # Load input tile
    # Load weight tile
    # Compute matmul
    # Apply GELU inline (no memory write)
    # Store result
    pass  # Implementation details
```

### Expected Speedup

- MLP: 1.5-2x faster
- Full model: 10-15% faster

---

## Phase 4: Flash Attention (HARD)

**Target:** `model/attention.py` → Multi-head attention

### Why Flash Attention?

- **Biggest bottleneck**: Attention is O(T²) in memory
- **Huge speedup**: 3-5x faster, 10x less memory
- **Enables longer sequences**: Train on 4K+ tokens

### Standard Attention Memory Issue

```python
# Current implementation
scores = Q @ K.T  # [B, H, T, T] - HUGE for long sequences!
scores = scores + mask
attn = softmax(scores)
output = attn @ V
```

**Problem:**
- Attention matrix: [batch, heads, T, T]
- For T=2048: 2048² = 4M elements per head
- 8 heads, batch=32: 1 billion elements!

### Flash Attention Solution

**Key Idea:** Never materialize the full attention matrix

1. **Tiling**: Process attention in blocks
2. **Online softmax**: Compute softmax incrementally
3. **Recomputation**: Recompute attention in backward pass

```python
# Pseudocode for Flash Attention
for block_i in range(0, T, BLOCK_SIZE):
    # Load Q block
    Q_block = Q[block_i:block_i+BLOCK_SIZE]

    # Initialize accumulators
    O_block = zeros(...)
    m_block = -inf  # Max for numerically stable softmax
    l_block = 0     # Sum for softmax denominator

    for block_j in range(0, T, BLOCK_SIZE):
        # Load K, V blocks (only what we need)
        K_block = K[block_j:block_j+BLOCK_SIZE]
        V_block = V[block_j:block_j+BLOCK_SIZE]

        # Compute attention scores (small block)
        S_block = Q_block @ K_block.T

        # Apply mask
        S_block = S_block + mask_block

        # Online softmax update
        m_new = max(m_block, max(S_block))
        exp_scores = exp(S_block - m_new)
        l_new = l_block * exp(m_block - m_new) + sum(exp_scores)

        # Update output
        O_block = O_block * (l_block / l_new) * exp(m_block - m_new) + \\
                  (exp_scores / l_new) @ V_block

        # Update running stats
        m_block, l_block = m_new, l_new

    # Store output block
    O[block_i:block_i+BLOCK_SIZE] = O_block
```

### Implementation Complexity

Flash Attention is complex! Recommended approach:

1. **Start with OpenAI's reference**: https://github.com/openai/triton/tree/main/python/tutorials
2. **Use Triton tutorial**: Flash Attention v2 tutorial
3. **Adapt to this codebase**: Match shapes and interfaces

### Expected Speedup

- **Speed**: 3-5x faster for long sequences
- **Memory**: 10x reduction (enables 4K+ context)
- **Quality**: Mathematically equivalent to standard attention

---

## Phase 5: Fused Transformer Block (ADVANCED)

**Target:** Entire transformer block

### Fusion Opportunities

```python
# Current: Many kernel launches
x = x + attention(norm1(x))    # 3 kernels
x = x + mlp(norm2(x))          # 4 kernels
# Total: 7 kernel launches per block

# Fused: Single kernel
x = fused_transformer_block(x)  # 1 kernel
```

### Benefits

- **Eliminate intermediate writes**: Keep data in registers
- **Reduce kernel launch overhead**
- **Better cache utilization**

### Expected Speedup

- Per block: 2-3x faster
- Full model: 2x faster (cumulative with other optimizations)

---

## Benchmarking Framework

### Correctness Testing

```python
def test_kernel_correctness(triton_fn, pytorch_fn, inputs):
    """Ensure Triton kernel matches PyTorch output."""

    # Run both versions
    y_pytorch = pytorch_fn(*inputs)
    y_triton = triton_fn(*inputs)

    # Compare
    max_diff = (y_pytorch - y_triton).abs().max()
    rel_diff = max_diff / y_pytorch.abs().max()

    assert rel_diff < 1e-4, f"Outputs differ by {rel_diff:.2e}"
    print(f"✓ Correctness test passed (max diff: {max_diff:.2e})")
```

### Performance Benchmarking

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['seq_len'],
        x_vals=[128, 256, 512, 1024, 2048],
        xlabel='Sequence Length',
        ylabel='Latency (ms)',
        line_names=['PyTorch', 'Triton'],
        plot_name='RMSNorm Performance',
    )
)
def benchmark_rmsnorm(seq_len, provider):
    # ... benchmark code
```

---

## Optimization Checklist

### Phase 1: RMSNorm ✓
- [ ] Implement Triton kernel
- [ ] Test correctness (< 1e-5 error)
- [ ] Benchmark performance
- [ ] Integrate into model
- [ ] **Expected**: 15-20% faster

### Phase 2: RoPE
- [ ] Implement Triton kernel
- [ ] Test correctness
- [ ] Benchmark performance
- [ ] Integrate into model
- [ ] **Expected**: 2-3x faster

### Phase 3: Fused GELU + Linear
- [ ] Implement fused kernel
- [ ] Test correctness
- [ ] Benchmark performance
- [ ] Integrate into MLP
- [ ] **Expected**: 1.5-2x faster MLP

### Phase 4: Flash Attention
- [ ] Study Flash Attention v2 paper
- [ ] Implement forward pass
- [ ] Implement backward pass
- [ ] Test correctness thoroughly
- [ ] Benchmark memory and speed
- [ ] Integrate into attention
- [ ] **Expected**: 3-5x faster, 10x less memory

### Phase 5: Full Fusion
- [ ] Design fused block interface
- [ ] Implement fused attention + MLP
- [ ] Test correctness
- [ ] Benchmark end-to-end
- [ ] **Expected**: 10-20x faster inference

---

## Resources

### Learning Triton
- [Triton Documentation](https://triton-lang.org/)
- [Triton Tutorials](https://github.com/openai/triton/tree/main/python/tutorials)
- [Flash Attention Tutorial](https://github.com/openai/triton/blob/main/python/tutorials/06-fused-attention.py)

### Papers
- [Flash Attention](https://arxiv.org/abs/2205.14135) - Dao et al., 2022
- [Flash Attention 2](https://arxiv.org/abs/2307.08691) - Dao, 2023

### Examples
- [Unsloth](https://github.com/unslothai/unsloth) - Fast LLaMA implementation
- [Flash Attention GitHub](https://github.com/Dao-AILab/flash-attention)

---

## Next Steps

Once you've implemented Triton kernels:

1. Profile the full model to find remaining bottlenecks
2. Optimize data loading and preprocessing
3. Implement int8 quantization for inference
4. Add model parallelism for multi-GPU training

Happy optimizing! 🚀
