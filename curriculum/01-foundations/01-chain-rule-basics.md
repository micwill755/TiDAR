# 1.1 Chain Rule & Probability Basics

## Learning Objectives
- Understand the chain rule of probability
- Learn how joint distributions decompose
- See why this matters for text generation

## Theory

### What is the Chain Rule?

The chain rule is a fundamental principle that lets us break down complex probabilities into simpler pieces.

**For any sequence of events A₁, A₂, ..., Aₙ:**

```
P(A₁, A₂, ..., Aₙ) = P(A₁) × P(A₂|A₁) × P(A₃|A₁,A₂) × ... × P(Aₙ|A₁,...,Aₙ₋₁)
```

### Why Does This Matter for Text?

When generating text like "The cat sat on the mat", we need:
- P("The")
- P("cat" | "The") 
- P("sat" | "The cat")
- P("on" | "The cat sat")
- And so on...

Each word depends on all the words that came before it!

## Code Walkthrough: Simple Chain Implementation

Let's examine the code in `../chain/simple_chain_factorization.py` to see how this works:

### Step 1: Basic Probability Functions

```python
def softmax(logits):
    """Raw softmax implementation"""
    if not logits:
        return []
    max_logit = max(logits)
    exp_logits = [math.exp(x - max_logit) for x in logits]
    sum_exp = sum(exp_logits)
    return [x / sum_exp for x in exp_logits]
```

This function converts raw scores (logits) into probabilities. The subtraction of `max_logit` prevents numerical overflow.

```python
def sample(probs):
    """Sample from probability distribution"""
    r = random.random()
    cumsum = 0
    for i, p in enumerate(probs):
        cumsum += p
        if r <= cumsum:
            return i
    return len(probs) - 1
```

This implements inverse transform sampling - we generate a random number and find which probability "bucket" it falls into.

### Step 2: The Chain Model Class

```python
class SimpleChainModel:
    def __init__(self, vocab_size=10):
        self.vocab_size = vocab_size
        
        # P(x1) - initial distribution
        self.initial_probs = [1.0 / vocab_size] * vocab_size
        
        # P(xi | xi-1) - transition probabilities
        self.transition_probs = {}
        for prev_token in range(vocab_size):
            probs = [random.random() for _ in range(vocab_size)]
            total = sum(probs)
            self.transition_probs[prev_token] = [p / total for p in probs]
```

The constructor sets up two key components:
1. **Initial probabilities**: How likely each token is to start a sequence
2. **Transition probabilities**: Given token i, what's the probability of token j next?

### Step 3: Computing Sequence Probabilities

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

This implements the chain rule directly:
- Start with P(first_token)
- For each subsequent token, multiply by P(token | previous_token)
- We use log probabilities to avoid numerical underflow

### Step 4: Generation Process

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

Generation follows the chain rule:
1. Sample the first token from the initial distribution
2. For each subsequent position, sample based on the previous token

## Running the Code

When you run the code, you'll see output like:

```
Sequence 1: [2, 1, 4, 0, 3, 1]
  P(sequence) = 0.000234
  log P(sequence) = -8.356

Factorization for sequence [1, 2, 0, 3]:
P([1, 2, 0, 3]) = P(1) * P(2|1) * P(0|2) * P(3|0)
         = 0.200 * 0.150 * 0.180 * 0.220
         = 0.000594
Direct computation: 0.000594
```

### Understanding the Output

1. **Small probabilities**: Even short sequences have tiny probabilities because we're multiplying many numbers less than 1
2. **Factorization verification**: The step-by-step multiplication matches the direct computation
3. **Context dependency**: P(0|2) is different from P(0|1) - context matters!

## Key Insights

1. **Decomposition**: Any joint probability can be broken into conditional pieces
2. **Context matters**: Each prediction depends on what came before
3. **Generation**: We can create sequences by sampling step-by-step
4. **Numerical stability**: We use log probabilities to avoid underflow

## Experiments to Try

1. **Vocabulary size**: Change `vocab_size` and see how it affects probabilities
2. **Sequence length**: Generate longer sequences and observe probability decay
3. **Transition patterns**: Look for common token transitions in generated sequences

## Next Steps

Once you understand how probabilities chain together, move on to [Simple Chain Factorization](./02-simple-chain-factorization.md) to explore this implementation in more detail.

---
**Key Takeaway**: The chain rule lets us break complex text probabilities into manageable conditional pieces - this is the foundation of all modern text generation!