# 1.2 Simple Chain Factorization

## Learning Objectives
- Implement basic autoregressive text generation
- Understand bigram models and Markov assumptions
- See the trade-off between simplicity and expressiveness

## Theory

### The Markov Assumption

Real text generation using full context P(word | all_previous_words) is computationally expensive. A common simplification is the **Markov assumption**:

**"The next word only depends on the previous word"**

This gives us: P(w₁, w₂, w₃, w₄) = P(w₁) × P(w₂|w₁) × P(w₃|w₂) × P(w₄|w₃)

### Bigram Model

This creates a **bigram model** where we only need to learn:
- P(first_word) - how to start sequences
- P(word_i | word_{i-1}) - transitions between word pairs

Much simpler than full context, but loses long-range dependencies!

## Code Walkthrough: SimpleChainModel

Let's examine `../chain/simple_chain_factorization.py` in detail:

### Class Initialization

```python
class SimpleChainModel:
    def __init__(self, vocab_size=10):
        self.vocab_size = vocab_size
        
        # P(x1) - initial distribution
        self.initial_probs = [1.0 / vocab_size] * vocab_size
        
        # P(xi | xi-1) - transition probabilities (simplified)
        self.transition_probs = {}
        for prev_token in range(vocab_size):
            # Random transition probabilities
            probs = [random.random() for _ in range(vocab_size)]
            total = sum(probs)
            self.transition_probs[prev_token] = [p / total for p in probs]
```

**What's happening here:**
1. **Initial probabilities**: Uniform distribution over all tokens for starting sequences
2. **Transition matrix**: For each token, we store probabilities of what can come next
3. **Normalization**: We ensure each row sums to 1.0 (valid probability distribution)

### Computing Sequence Probabilities

```python
def log_probability(self, sequence):
    """Compute log P(x1, x2, ..., xn) using chain rule"""
    if not sequence:
        return 0.0
    
    log_prob = 0.0
    
    # P(x1)
    log_prob += math.log(self.initial_probs[sequence[0]] + 1e-8)
    
    # P(xi | xi-1) for i = 2, ..., n
    for i in range(1, len(sequence)):
        prev_token = sequence[i-1]
        curr_token = sequence[i]
        prob = self.transition_probs[prev_token][curr_token]
        log_prob += math.log(prob + 1e-8)
    
    return log_prob
```

**Step-by-step breakdown:**
1. **Empty sequence check**: Return 0 (log(1) = 0) for empty sequences
2. **First token**: Add log P(first_token) from initial distribution
3. **Subsequent tokens**: For each token, add log P(token | previous_token)
4. **Numerical stability**: Add 1e-8 to prevent log(0) errors

### Generation Process

```python
def generate(self, length=5):
    """Generate sequence using chain factorization"""
    sequence = []
    
    # Sample x1 ~ P(x1)
    first_token = sample(self.initial_probs)
    sequence.append(first_token)
    
    # Sample xi ~ P(xi | xi-1) for i = 2, ..., n
    for _ in range(length - 1):
        prev_token = sequence[-1]
        next_probs = self.transition_probs[prev_token]
        next_token = sample(next_probs)
        sequence.append(next_token)
    
    return sequence
```

**Generation algorithm:**
1. **Start**: Sample first token from initial distribution
2. **Continue**: For each position, sample next token based on previous token
3. **Markov property**: Only the immediately previous token influences the next choice

### Conditional Probability Helper

```python
def conditional_probability(self, token, context):
    """Compute P(token | context)"""
    if not context:
        return self.initial_probs[token]
    else:
        # Use last token as context (bigram)
        prev_token = context[-1]
        return self.transition_probs[prev_token][token]
```

This function shows the Markov assumption in action - even if context has many tokens, we only use the last one.

## Understanding the Output

When you run the code, you'll see:

```python
# Generate sequences
for i in range(3):
    seq = model.generate(length=6)
    prob = model.probability(seq)
    log_prob = model.log_probability(seq)
    print(f"Sequence {i+1}: {seq}")
    print(f"  P(sequence) = {prob:.6f}")
    print(f"  log P(sequence) = {log_prob:.3f}")
```

**Sample output:**
```
Sequence 1: [2, 1, 4, 0, 3, 1]
  P(sequence) = 0.000234
  log P(sequence) = -8.356
```

### Factorization Demonstration

```python
# Show factorization
test_seq = [1, 2, 0, 3]
print(f"P({test_seq}) = P({test_seq[0]}) * P({test_seq[1]}|{test_seq[0]}) * P({test_seq[2]}|{test_seq[1]}) * P({test_seq[3]}|{test_seq[2]})")

p1 = model.initial_probs[test_seq[0]]
p2 = model.conditional_probability(test_seq[1], [test_seq[0]])
p3 = model.conditional_probability(test_seq[2], [test_seq[1]])
p4 = model.conditional_probability(test_seq[3], [test_seq[2]])

print(f"         = {p1:.3f} * {p2:.3f} * {p3:.3f} * {p4:.3f}")
print(f"         = {p1 * p2 * p3 * p4:.6f}")
print(f"Direct computation: {model.probability(test_seq):.6f}")
```

This shows that manual factorization matches the direct computation, verifying our implementation.

## Experiments to Try

### Experiment 1: Vocabulary Size Effects

```python
small_model = SimpleChainModel(vocab_size=5)   # Limited vocabulary
large_model = SimpleChainModel(vocab_size=50)  # Rich vocabulary

# Compare sequence probabilities
for model, name in [(small_model, "Small"), (large_model, "Large")]:
    seq = model.generate(length=5)
    prob = model.probability(seq)
    print(f"{name} vocab: {seq} -> P = {prob:.8f}")
```

**Question**: How does vocabulary size affect sequence probabilities?

### Experiment 2: Sequence Length Analysis

```python
base_seq = [1, 2]
for length in range(2, 7):
    seq = model.generate(length)
    seq[:2] = base_seq  # Fix first two tokens
    prob = model.probability(seq)
    print(f"Length {length}: {seq} -> P = {prob:.6f}")
```

**Observation**: Longer sequences typically have lower probabilities because we're multiplying more terms < 1.

### Experiment 3: Transition Pattern Analysis

```python
# Analyze transition patterns
for prev_token in range(model.vocab_size):
    probs = model.transition_probs[prev_token]
    most_likely = max(range(len(probs)), key=lambda i: probs[i])
    print(f"After token {prev_token}, most likely next: {most_likely} (p={probs[most_likely]:.3f})")
```

## Limitations of Simple Models

### What's Missing?

1. **Long-range dependencies**: "The cat that I saw yesterday ___" - we've forgotten about "cat"!
2. **Rich context**: Only using one previous word loses lots of information
3. **Semantic understanding**: No real meaning, just statistical patterns

### When Are Simple Models Useful?

- **Fast generation**: Very quick to sample from
- **Interpretable**: Easy to understand what's happening
- **Baseline**: Good starting point before adding complexity
- **Memory efficient**: Small memory footprint

## Deep Dive Questions

1. **Probability decay**: Why do sequence probabilities get smaller as length increases?
2. **Transition patterns**: What makes some word transitions more likely than others?
3. **Starting bias**: How does the initial distribution affect generated sequences?
4. **Markov assumption**: When is the assumption that "only the previous word matters" reasonable?

## Practical Exercise

Modify the code to:

1. **Track transition frequencies**:
```python
def analyze_transitions(self):
    for prev in range(self.vocab_size):
        probs = self.transition_probs[prev]
        top_3 = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:3]
        print(f"Token {prev} -> {top_3} with probs {[probs[i]:.3f for i in top_3]}")
```

2. **Generate with specific starting tokens**:
```python
def generate_from_start(self, start_token, length=5):
    sequence = [start_token]
    for _ in range(length - 1):
        prev_token = sequence[-1]
        next_probs = self.transition_probs[prev_token]
        next_token = sample(next_probs)
        sequence.append(next_token)
    return sequence
```

3. **Calculate sequence "surprise"**:
```python
def surprise(self, sequence):
    return -self.log_probability(sequence)  # Negative log probability
```

## What's Next?

Simple chain models are limited by the Markov assumption. In [Advanced Chain Models](./03-advanced-chain-models.md), we'll see how attention mechanisms let us use full context while staying computationally tractable.

---
**Key Takeaway**: Simple chain factorization trades expressiveness for simplicity - perfect for understanding the basics before tackling more complex models!