# 1.3 Advanced Chain Models

## Learning Objectives
- Understand attention mechanisms in sequence modeling
- Learn how to use full context efficiently
- Explore beam search and conditional entropy

## Theory

### Beyond the Markov Assumption

Simple models use P(word | previous_word), but real language has long-range dependencies:

- "The cat **that I saw yesterday** is sleeping" 
- "**The cat**" and "**is sleeping**" are related, but separated by many words!

### Full Context Models

Advanced models use the complete chain rule:
P(w₁, w₂, ..., wₙ) = P(w₁) × P(w₂|w₁) × P(w₃|w₁,w₂) × ... × P(wₙ|w₁,...,wₙ₋₁)

Each word can depend on **all** previous words, not just the last one.

### The Attention Mechanism

**Problem**: How do we efficiently use all previous context?
**Solution**: Attention - learn which previous words are most relevant!

```
For predicting "sleeping":
- Pay attention to "cat" (subject)
- Ignore "that I saw yesterday" (less relevant)
- Focus on recent context for grammar
```

## Hands-On Code

**File**: `../chain/advanced_chain_factorization.py`

### Key Innovations

```python
class AdvancedChainModel:
    def attention(self, query, keys, values):
        # Compute how much to focus on each previous word
        scores = [dot_product(query, key) for key in keys]
        weights = softmax(scores)  # Attention weights
        return weighted_sum(values, weights)
```

### What Makes It Advanced?

1. **Full context**: Each prediction uses all previous words
2. **Attention weights**: Learn which words matter most
3. **Position encoding**: Understand word order and distance
4. **Beam search**: Find high-probability sequences systematically

## Experiments to Try

### Experiment 1: Attention Visualization
```python
sequence, attention_history = model.generate_with_attention(length=7)
```
**Look for**: Which positions attend to which previous words?

### Experiment 2: Context Length Effects
```python
contexts = [[], [1], [1,5], [1,5,3], [1,5,3,8]]
for context in contexts:
    entropy = model.conditional_entropy(context)
```
**Question**: How does longer context reduce uncertainty?

### Experiment 3: Beam Search vs Sampling
```python
# Compare different generation methods
sampled = model.generate_with_attention(length=6)
beams = model.beam_search(beam_size=3, max_length=6)
```
**Question**: How do the sequences differ in quality and diversity?

## Understanding Attention Weights

When you run the code, you'll see attention patterns:

```
Position 3 (token 7): [0.15, 0.60, 0.25]
```

This means when predicting token 7 at position 3:
- 15% attention to position 0
- 60% attention to position 1 (most important!)
- 25% attention to position 2

### What Good Attention Looks Like

- **Recency bias**: Recent words often get high attention
- **Semantic focus**: Related words get attention even if distant
- **Task-specific patterns**: Different positions show different attention strategies

## Key Concepts

### Conditional Entropy
H(X_next | context) measures uncertainty about the next word:
- **High entropy**: Many possible next words (uncertain)
- **Low entropy**: Few likely next words (confident)

### Beam Search
Instead of sampling randomly, beam search:
1. Keeps track of top-k most likely sequences
2. Extends each sequence with top-k next words
3. Prunes to keep only the best overall sequences

## Advanced Questions

### Computational Complexity
- **Simple model**: O(1) per token (just look at previous word)
- **Advanced model**: O(n) per token (attention over all previous words)
- **Trade-off**: Better quality vs. more computation

### Attention Patterns
- Why might attention weights be **sparse** (focused on few words)?
- When would you expect **uniform** attention (all words equally important)?
- How do attention patterns change with sequence length?

## Practical Exercises

### Exercise 1: Attention Analysis
1. Generate sequences and examine attention weights
2. Find examples where distant words get high attention
3. Identify patterns in how attention changes by position

### Exercise 2: Context Experiments
1. Compare predictions with different context lengths
2. Find cases where longer context dramatically changes predictions
3. Measure how conditional entropy changes with context

### Exercise 3: Generation Quality
1. Compare beam search vs. sampling
2. Try different beam sizes - what's the trade-off?
3. Generate sequences with different temperature settings

## 🔍 Real-World Connections

This advanced chain model captures the essence of:
- **GPT models**: Autoregressive generation with attention
- **Transformer decoders**: Self-attention over previous tokens
- **Modern LLMs**: Sophisticated context modeling

## What's Next?

You now understand how autoregressive models work! But they generate one token at a time, which can be slow. In [Module 2: Speculative Decoding](../02-speculative-decoding/01-basic-spec-decoding.md), we'll learn techniques to speed up generation while maintaining quality.

---
**Key Takeaway**: Advanced chain models use attention to efficiently leverage full context, enabling much richer and more coherent text generation than simple Markov models!