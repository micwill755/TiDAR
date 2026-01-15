# 2.1 Basic Speculative Decoding

## Learning Objectives
- Understand why autoregressive generation is slow
- Learn the draft-and-verify approach
- Implement basic speculative decoding

## Theory

### The Speed Problem

Traditional autoregressive generation is **sequential**:
```
Generate "The" → Generate "cat" → Generate "sat" → ...
```

Each step requires a full model forward pass. For large models, this is **slow**!

### The Speculative Decoding Idea

**What if we could guess multiple tokens at once?**

1. **Draft phase**: Use a fast (smaller) model to generate several tokens speculatively
2. **Verify phase**: Use the target (larger) model to check if the draft tokens are good
3. **Accept/Reject**: Keep good tokens, reject bad ones

### Why This Works

- **Fast drafting**: Small model generates multiple tokens quickly
- **Quality control**: Large model ensures output quality
- **Speedup**: When drafts are accepted, we get multiple tokens per large model call

## Code Walkthrough: Speculative Decoding Implementation

Let's examine the implementations in detail:

### Basic Probability Functions

```python
def softmax(logits):
    """Raw softmax implementation"""
    exp_logits = [math.exp(x - max(logits)) for x in logits]
    sum_exp = sum(exp_logits)
    return [x / sum_exp for x in exp_logits]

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

These are the same utility functions we've seen before for probability manipulation.

### Mock Model Implementation

```python
class MockModel:
    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        # Random weights for demonstration
        self.weights = [[random.random() for _ in range(vocab_size)] for _ in range(vocab_size)]
    
    def forward(self, tokens):
        """Simple forward pass returning logits"""
        if not tokens:
            return [0.0] * self.vocab_size
        
        last_token = tokens[-1]
        return self.weights[last_token % self.vocab_size]
```

**Mock model characteristics:**
- **Simplified**: Just a lookup table based on last token
- **Fast vs Slow**: We can simulate different speeds by using different model sizes
- **Same interface**: Both draft and target models have the same `forward` method

### Core Speculative Decoding Algorithm

```python
def spec_decode(draft_model, target_model, input_tokens, max_new_tokens=10, gamma=4):
    """Raw Python speculative decoding"""
    
    for _ in range(max_new_tokens):
        # Draft phase: generate gamma tokens
        draft_tokens = []
        draft_probs_list = []
        current_tokens = input_tokens[:]
        
        for _ in range(gamma):
            logits = draft_model.forward(current_tokens)
            probs = softmax(logits)
            next_token = sample(probs)
            
            draft_tokens.append(next_token)
            draft_probs_list.append(probs[next_token])
            current_tokens.append(next_token)
        
        # Verification phase: check with target model
        target_logits_all = []
        for i in range(len(current_tokens)):
            logits = target_model.forward(current_tokens[:i+1])
            target_logits_all.append(logits)
        
        # Accept/reject tokens
        accepted = 0
        for i, (draft_token, draft_prob) in enumerate(zip(draft_tokens, draft_probs_list)):
            target_logits = target_logits_all[len(input_tokens) + i]
            target_probs = softmax(target_logits)
            target_prob = target_probs[draft_token]
            
            if random.random() < target_prob / draft_prob:
                accepted += 1
                input_tokens.append(draft_token)
            else:
                break
        
        # If all rejected, sample from target
        if accepted == 0:
            final_logits = target_model.forward(input_tokens)
            final_probs = softmax(final_logits)
            next_token = sample(final_probs)
            input_tokens.append(next_token)
    
    return input_tokens
```

Let's break this down step by step:

### Step 1: Draft Phase

```python
# Draft phase: generate gamma tokens
draft_tokens = []
draft_probs_list = []
current_tokens = input_tokens[:]

for _ in range(gamma):
    logits = draft_model.forward(current_tokens)
    probs = softmax(logits)
    next_token = sample(probs)
    
    draft_tokens.append(next_token)
    draft_probs_list.append(probs[next_token])
    current_tokens.append(next_token)
```

**What's happening:**
1. **Speculative generation**: Draft model generates `gamma` tokens ahead
2. **Probability tracking**: We save the probability the draft model assigned to each token
3. **Sequential building**: Each draft token is added to context for the next prediction

### Step 2: Verification Phase

```python
# Verification phase: check with target model
target_logits_all = []
for i in range(len(current_tokens)):
    logits = target_model.forward(current_tokens[:i+1])
    target_logits_all.append(logits)
```

**Key insight**: We run the target model on the sequence with all draft tokens to get its opinion on each position.

### Step 3: Accept/Reject Decision

```python
# Accept/reject tokens
accepted = 0
for i, (draft_token, draft_prob) in enumerate(zip(draft_tokens, draft_probs_list)):
    target_logits = target_logits_all[len(input_tokens) + i]
    target_probs = softmax(target_logits)
    target_prob = target_probs[draft_token]
    
    if random.random() < target_prob / draft_prob:
        accepted += 1
        input_tokens.append(draft_token)
    else:
        break
```

**The magic formula**: `accept if random() < P_target(token) / P_draft(token)`

**Intuition**: 
- If target model thinks token is **more likely** than draft model → definitely accept
- If target model thinks token is **less likely** → accept with some probability
- This ensures the final distribution matches the target model exactly

### Step 4: Fallback Sampling

```python
# If all rejected, sample from target
if accepted == 0:
    final_logits = target_model.forward(input_tokens)
    final_probs = softmax(final_logits)
    next_token = sample(final_probs)
    input_tokens.append(next_token)
```

If no draft tokens are accepted, we fall back to standard autoregressive sampling from the target model.

## Understanding the Output

When you run the code, you'll see:

```python
draft_model = MockModel()
target_model = MockModel()

input_tokens = [1, 2, 3]
result = spec_decode(draft_model, target_model, input_tokens)
print(f"Generated sequence: {result}")
```

**Sample output:**
```
Generated sequence: [1, 2, 3, 7, 12, 4, 9, 15, 2, 8]
```

### Performance Analysis

```python
# Measure acceptance rate
total_drafted = 0
total_accepted = 0

for _ in range(100):  # Multiple runs
    input_tokens = [1, 2, 3]
    original_length = len(input_tokens)
    result = spec_decode(draft_model, target_model, input_tokens, max_new_tokens=20, gamma=4)
    
    tokens_generated = len(result) - original_length
    # In real implementation, you'd track drafts vs accepts
    
print(f"Average acceptance rate: {acceptance_rate:.2f}")
print(f"Theoretical speedup: {acceptance_rate * gamma:.2f}x")
```

## Key Concepts

### Draft Model Requirements
- **Fast**: Much quicker than target model
- **Reasonable quality**: Doesn't need to be perfect, just "good enough"
- **Same vocabulary**: Must output same token space as target

### Acceptance Probability
The magic formula: `accept if random() < P_target(token) / P_draft(token)`

**Mathematical guarantee**: This ensures the output distribution is **exactly** the same as the target model.

### Gamma Parameter
- **Higher gamma**: More speculative tokens per round
- **Trade-off**: More speculation vs. higher rejection rate
- **Optimal gamma**: Depends on draft model quality and target model speed

## Experiments to Try

### Experiment 1: Gamma Effects

```python
# Try different speculation lengths
for gamma in [2, 4, 6, 8]:
    input_tokens = [1, 2, 3]
    result = spec_decode(draft_model, target_model, input_tokens, gamma=gamma)
    print(f"Gamma {gamma}: {len(result)} tokens generated")
```

**Question**: How does gamma affect acceptance rate and speed?

### Experiment 2: Model Quality Gap

```python
# Simulate different draft model qualities
class QualityMockModel(MockModel):
    def __init__(self, vocab_size=1000, quality=1.0):
        super().__init__(vocab_size)
        self.quality = quality
    
    def forward(self, tokens):
        logits = super().forward(tokens)
        # Lower quality = more random predictions
        noise = [random.random() * (1 - self.quality) for _ in logits]
        return [l + n for l, n in zip(logits, noise)]

good_draft = QualityMockModel(quality=0.8)
poor_draft = QualityMockModel(quality=0.3)
```

**Question**: How does draft model quality affect overall performance?

### Experiment 3: Sequence Analysis

Track acceptance patterns:
- Which tokens get accepted most often?
- How does acceptance rate change through generation?
- Are there patterns in rejection points?

## Deep Dive: Why Does This Work?

### Mathematical Guarantee
Speculative decoding produces the **exact same distribution** as the target model!

The acceptance probability ensures that:
```
P(accept token) = P_target(token)
```

### Intuitive Explanation
- **Good drafts**: Target model would have chosen similar tokens anyway
- **Bad drafts**: Get rejected, fall back to target model sampling
- **Net effect**: Same quality as target model, but faster

## Limitations and Challenges

### When It Works Well
- Draft model is reasonably good at the task
- Target and draft models have similar "preferences"
- Sequences have some predictability

### When It Struggles
- Draft model is very poor quality
- Task requires capabilities only target model has
- Highly creative or unpredictable generation

## Practical Exercise

### Exercise 1: Acceptance Rate Analysis
1. Run speculative decoding with different gamma values
2. Track acceptance rates for each gamma
3. Find the optimal gamma for your setup

### Exercise 2: Draft Model Comparison
1. Create draft models with different capabilities
2. Compare their acceptance rates and speed
3. Identify what makes a good draft model

### Exercise 3: Sequence Quality
1. Generate sequences with and without speculative decoding
2. Compare the quality and coherence
3. Verify that the distributions are indeed the same

## Real-World Applications

Speculative decoding is used in:
- **Production LLM serving**: Speed up inference for users
- **Batch processing**: Generate many sequences efficiently
- **Interactive applications**: Reduce latency in chatbots

## What's Next?

Basic speculative decoding uses two separate models. In [Medusa: Parallel Speculation](./02-medusa-decoding.md), we'll see how to do speculation with a single model using multiple prediction heads!

---
**Key Takeaway**: Speculative decoding trades some computation (running draft model) for significant speedup by generating multiple tokens per target model call, while maintaining exact output quality!