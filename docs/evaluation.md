# Evaluation & Generation Guide

Complete guide to evaluating model quality and generating text.

## Table of Contents

- [Evaluation Metrics](#evaluation-metrics)
- [Running Evaluation](#running-evaluation)
- [Text Generation](#text-generation)
- [Quality Assessment](#quality-assessment)
- [Advanced Techniques](#advanced-techniques)

---

## Evaluation Metrics

### Perplexity

**Definition:** `Perplexity = exp(loss)`

Measures how "surprised" the model is by the validation data. Lower is better.

**Interpretation:**

| Perplexity | Quality | Description |
|------------|---------|-------------|
| < 10 | Excellent | Model is very confident in predictions |
| 10-20 | Very Good | Strong language understanding |
| 20-50 | Good | Reasonable performance |
| 50-100 | Fair | Needs more training |
| \> 100 | Poor | Undertrained or issues |

**For TinyStories Dataset:**
- Well-trained model: 5-15 perplexity
- State-of-the-art small models: < 10 perplexity

### Cross-Entropy Loss

**Definition:** `-log P(target | context)`

The raw training objective. Lower is better.

**Relationship to Perplexity:**
```
Loss = 2.5 → Perplexity = exp(2.5) ≈ 12.2
Loss = 2.0 → Perplexity = exp(2.0) ≈ 7.4
Loss = 1.5 → Perplexity = exp(1.5) ≈ 4.5
```

### Tokens Per Second

Throughput metric during evaluation.

- **Higher is better**
- Depends on: model size, sequence length, hardware
- Typical: 5K-15K tokens/sec on modern GPUs

---

## Running Evaluation

### Basic Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
```

**Output:**
```
Loading checkpoint from checkpoints/best_model.pt...
✓ Loaded checkpoint from step 50000

Evaluating...
100%|████████████████████| 146/146 [00:18<00:00,  7.92it/s]

=== EVALUATION RESULTS ===

Validation Loss:           1.8234
Perplexity:                6.19
Tokens Evaluated:          4,478,132
Evaluation Time:           18.44s
Tokens per Second:         242,957

Perplexity Interpretation: Excellent! (< 10)
```

### Options

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_model.pt \
    --data_dir ./data \              # Location of val_tokens.pt
    --batch_size 64 \                # Larger = faster evaluation
    --device cuda \                   # or 'cpu'
    --max_batches 100                # Evaluate subset (for quick checks)
```

### Evaluating Multiple Checkpoints

```bash
# Evaluate all checkpoints
for ckpt in checkpoints/checkpoint_step_*.pt; do
    echo "Evaluating $ckpt"
    python scripts/evaluate.py --checkpoint $ckpt
done
```

### Plotting Loss Curves

```python
import glob
import torch
import matplotlib.pyplot as plt

# Load all checkpoints
checkpoints = sorted(glob.glob('checkpoints/checkpoint_step_*.pt'))

steps = []
losses = []

for ckpt_path in checkpoints:
    ckpt = torch.load(ckpt_path, map_location='cpu')
    steps.append(ckpt['step'])
    losses.append(ckpt['loss'])

# Plot
plt.plot(steps, losses)
plt.xlabel('Training Steps')
plt.ylabel('Loss')
plt.title('Training Progress')
plt.grid(True)
plt.savefig('training_curve.png')
```

---

## Text Generation

### Interactive Mode

```bash
python scripts/generate.py --checkpoint checkpoints/best_model.pt
```

**Interactive Commands:**

```
> Once upon a time
[Generated text appears here...]

> /temp 0.8
Temperature set to 0.8

> /topk 50
Top-k set to 50

> /settings
Current settings:
  Temperature: 0.8
  Top-k: 50
  Max length: 256

> /quit
```

### Batch Generation

```bash
# Generate from a prompt
python scripts/generate.py \
    --checkpoint checkpoints/best_model.pt \
    --prompt "Once upon a time" \
    --num_samples 5 \
    --temperature 0.8 \
    --top_k 50 \
    --max_length 256
```

**Output:**
```
=== Sample 1 ===
Once upon a time, there was a little girl named Lily. She loved to play
with her toys. One day, she went to the park...

=== Sample 2 ===
Once upon a time, in a small village, there lived a brave knight...

[... 3 more samples ...]
```

### Generation Parameters

#### Temperature

Controls randomness of predictions.

```python
# Temperature scaling
probs = softmax(logits / temperature)
```

**Effects:**

| Temperature | Effect | Use Case |
|-------------|--------|----------|
| 0.1 | Very deterministic | Factual text |
| 0.5 | Slightly random | Coherent stories |
| 0.8 | Balanced | Creative writing |
| 1.0 | Unscaled | Default sampling |
| 1.5+ | Very random | Experimental |

**Example:**
```bash
# Deterministic (repetitive)
python scripts/generate.py ... --temperature 0.1

# Creative (diverse)
python scripts/generate.py ... --temperature 1.0
```

#### Top-k Sampling

Restricts sampling to top k most likely tokens.

```python
# Keep only top-k tokens
top_k_values, top_k_indices = torch.topk(logits, k)
probs = softmax(top_k_values)
next_token = top_k_indices[sample(probs)]
```

**Effects:**

| Top-k | Effect | Use Case |
|-------|--------|----------|
| None | Full vocab | Maximum diversity |
| 50 | Balanced | Good default |
| 10 | Conservative | Safe, coherent |
| 1 | Greedy | Deterministic |

**Example:**
```bash
# Safe, coherent
python scripts/generate.py ... --top_k 10

# Diverse
python scripts/generate.py ... --top_k 100
```

#### Max Length

Maximum tokens to generate.

```bash
# Short stories (128 tokens ≈ 1 paragraph)
python scripts/generate.py ... --max_length 128

# Long stories (512 tokens ≈ 1 page)
python scripts/generate.py ... --max_length 512
```

---

## Quality Assessment

### Automatic Metrics

#### 1. Perplexity (Quantitative)

```bash
python scripts/evaluate.py --checkpoint checkpoints/best_model.pt
```

**Target:** < 15 for TinyStories

#### 2. Generation Diversity

Count unique n-grams in generated text.

```python
from collections import Counter
import nltk

def compute_diversity(texts, n=2):
    """Compute unique n-gram ratio."""
    all_ngrams = []
    for text in texts:
        tokens = nltk.word_tokenize(text)
        ngrams = list(nltk.ngrams(tokens, n))
        all_ngrams.extend(ngrams)

    unique_ratio = len(set(all_ngrams)) / len(all_ngrams)
    return unique_ratio

# Generate 100 samples
texts = generate_samples(model, n=100)
diversity = compute_diversity(texts, n=2)
print(f"Unique bigram ratio: {diversity:.2%}")
```

**Target:** > 80% for good diversity

#### 3. Repetition Rate

```python
def compute_repetition_rate(text, n=4):
    """Count repeated n-grams."""
    tokens = text.split()
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]
    counts = Counter(ngrams)
    repeated = sum(1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)
```

**Target:** < 5% repetition rate

### Manual Assessment

#### Story Quality Checklist

Generate 10-20 samples and assess:

**Structure (0-5 points each)**
- [ ] Has clear beginning
- [ ] Has middle/development
- [ ] Has ending/resolution

**Coherence (0-5 points each)**
- [ ] Consistent characters
- [ ] Logical event sequence
- [ ] No contradictions

**Language Quality (0-5 points each)**
- [ ] Correct grammar
- [ ] Appropriate vocabulary
- [ ] Natural dialogue (if present)

**Total Score:** /45

**Interpretation:**
- 40-45: Excellent
- 30-39: Very good
- 20-29: Good
- < 20: Needs improvement

### Common Issues

#### Issue: Repetitive Text

**Example:**
```
"The cat was happy. The cat was happy. The cat was happy..."
```

**Causes:**
- Insufficient training
- Temperature too low
- Model too small

**Solutions:**
```bash
# Increase temperature
python scripts/generate.py ... --temperature 1.0

# Use top-k sampling
python scripts/generate.py ... --top_k 50

# Train longer
python scripts/train.py --max_steps 200000
```

#### Issue: Incoherent Stories

**Example:**
```
"Once there was a cat. The spaceship flew to Mars. She liked ice cream."
```

**Causes:**
- Undertrained model
- Temperature too high

**Solutions:**
```bash
# Lower temperature
python scripts/generate.py ... --temperature 0.6

# Train more
python scripts/train.py --max_steps 100000
```

#### Issue: Grammar Errors

**Example:**
```
"The cat are happy. They was playing."
```

**Causes:**
- Insufficient training
- Poor tokenization

**Solutions:**
- Train longer
- Check data quality
- Increase model size

---

## Advanced Techniques

### Nucleus (Top-p) Sampling

Sample from smallest set of tokens whose cumulative probability exceeds p.

```python
def top_p_sampling(logits, p=0.9):
    """Nucleus sampling."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above the threshold
    sorted_indices_to_remove = cumulative_probs > p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    # Set logits to -inf for removed tokens
    logits[sorted_indices[sorted_indices_to_remove]] = float('-inf')

    # Sample from remaining
    probs = F.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return next_token
```

### Beam Search

Explore multiple generation paths simultaneously.

```python
def beam_search(model, prompt, beam_width=5, max_length=100):
    """Generate text using beam search."""
    # Start with prompt
    sequences = [(prompt, 0.0)]  # (tokens, score)

    for _ in range(max_length):
        candidates = []

        for seq, score in sequences:
            # Get next token probabilities
            logits = model(seq)
            log_probs = F.log_softmax(logits[-1], dim=-1)

            # Get top-k next tokens
            top_log_probs, top_tokens = log_probs.topk(beam_width)

            for log_prob, token in zip(top_log_probs, top_tokens):
                new_seq = torch.cat([seq, token.unsqueeze(0)])
                new_score = score + log_prob.item()
                candidates.append((new_seq, new_score))

        # Keep top beam_width sequences
        sequences = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]

    return sequences[0][0]  # Best sequence
```

### Constrained Generation

Generate text that satisfies constraints (e.g., starts with specific words).

```python
def constrained_generate(model, constraints, max_length=100):
    """Generate text satisfying constraints."""
    # constraints: list of token IDs that must appear

    generated = []
    constraint_idx = 0

    while len(generated) < max_length:
        if constraint_idx < len(constraints):
            # Force next token from constraints
            next_token = constraints[constraint_idx]
            constraint_idx += 1
        else:
            # Normal generation
            logits = model(generated)
            next_token = sample(logits)

        generated.append(next_token)

    return generated
```

---

## Evaluation Best Practices

### 1. Use Validation Set

Always evaluate on held-out validation data, never training data.

### 2. Multiple Metrics

Don't rely on perplexity alone. Check:
- Perplexity (quantitative)
- Generation quality (qualitative)
- Diversity (automatic)

### 3. Compare to Baselines

Train a simple baseline (e.g., 2-layer model) for comparison.

### 4. Regular Evaluation

Evaluate every 1K-5K steps during training to catch issues early.

### 5. Manual Inspection

Regularly read generated samples to catch quality issues metrics might miss.

---

## Next Steps

- [Training Guide](training.md) - Improve model quality
- [Triton Optimization](triton-optimization.md) - Speed up inference
- [Development Guide](development.md) - Contribute improvements

---

## References

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) - Nucleus sampling paper
- [BLEU: a Method for Automatic Evaluation](https://aclanthology.org/P02-1040/) - Classic metric
- [BERTScore](https://arxiv.org/abs/1904.09675) - Modern semantic similarity metric
