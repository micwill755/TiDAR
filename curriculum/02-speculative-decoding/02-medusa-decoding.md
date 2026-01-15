# 2.2 Medusa: Parallel Speculation

## 🎯 Learning Objectives
- Understand single-model speculation with multiple heads
- Learn tree-based candidate generation
- Compare Medusa vs. traditional speculative decoding

## 📖 Theory

### The Medusa Innovation

Traditional speculative decoding needs **two models**:
- Draft model (fast but lower quality)
- Target model (slow but high quality)

**Medusa's insight**: What if we add multiple "prediction heads" to one model?

### How Medusa Works

```
Base Model → Hidden States → Multiple Prediction Heads
                          ├── Head 1: predicts token at position t+1
                          ├── Head 2: predicts token at position t+2  
                          ├── Head 3: predicts token at position t+3
                          └── Head 4: predicts token at position t+4
```

### Tree-Based Candidates

Instead of linear sequences, Medusa generates **tree structures**:

```
Current: "The cat"
         ├── "sat" (Head 1)
         │   ├── "on" (Head 2)
         │   │   ├── "the" (Head 3)
         │   │   └── "a" (Head 3)
         │   └── "down" (Head 2)
         └── "ran" (Head 1)
             └── "away" (Head 2)
```

This covers more possibilities than linear speculation!

## 💻 Hands-On Code

**Files**:
- `../spec_decoding/medusa_spec_decode.py` (simple version)
- `../spec_decoding/medusa_implementation.py` (realistic version)
- `../spec_decoding/raw_medusa_decode.py` (pure Python)

### Key Components

```python
class MedusaModel:
    def __init__(self, base_model, num_heads=4):
        self.base_model = base_model
        self.medusa_heads = [PredictionHead() for _ in range(num_heads)]
    
    def forward(self, tokens):
        hidden = self.base_model(tokens)
        base_logits = self.base_model.output(hidden)
        medusa_logits = [head(hidden) for head in self.medusa_heads]
        return base_logits, medusa_logits
```

### Tree Generation Process

1. **Base prediction**: Get top-k tokens from base model
2. **Level 1**: For each base token, get predictions from Head 1
3. **Level 2**: For each Level 1 token, get predictions from Head 2
4. **Continue**: Build tree up to desired depth

## Key Advantages

### Single Model
- **No separate draft model**: Everything in one forward pass
- **Consistent training**: All heads trained together
- **Simpler deployment**: One model to serve

### Parallel Speculation
- **Multiple candidates**: Tree structure covers more possibilities
- **Better coverage**: Higher chance of finding acceptable sequences
- **Flexible depth**: Can adjust tree depth based on needs

### Efficiency
- **Shared computation**: Base model computation reused for all heads
- **Batch verification**: All candidates verified in one target model call

## Experiments to Try

### Experiment 1: Number of Heads
```python
# Try different numbers of prediction heads
model_2_heads = MedusaModel(base_model, num_heads=2)
model_6_heads = MedusaModel(base_model, num_heads=6)
```
**Question**: How do more heads affect acceptance rate and speed?

### Experiment 2: Tree Depth
```python
# Vary how deep the candidate tree goes
shallow_candidates = generate_candidates(logits, max_depth=2)
deep_candidates = generate_candidates(logits, max_depth=4)
```
**Question**: What's the trade-off between tree depth and efficiency?

### Experiment 3: Head Specialization
Analyze what each head learns:
- Do different heads specialize in different types of predictions?
- How do head predictions change with position?
- Which heads are most/least accurate?

## 📊 Understanding Tree Candidates

```python
# Example candidate tree
candidates = [
    [5],           # Base: token 5
    [5, 12],       # Head 1: 5 → 12
    [5, 12, 8],    # Head 2: 5 → 12 → 8
    [5, 12, 3],    # Head 2: 5 → 12 → 3
    [5, 7],        # Head 1: 5 → 7
    [5, 7, 15],    # Head 2: 5 → 7 → 15
]
```

### Verification Process
1. **Sort by length**: Prefer longer sequences (more speedup)
2. **Verify each**: Check if base model would accept the sequence
3. **Accept first valid**: Take the longest acceptable candidate

## Deep Dive: Training Medusa Heads

### Training Objective
Each head learns to predict tokens at its designated future position:
- Head 1: predict token at t+1
- Head 2: predict token at t+2
- etc.

### Training Data
```python
# For sequence [w1, w2, w3, w4, w5]
# When processing w1:
head_1_target = w2  # Next token
head_2_target = w3  # Token after next
head_3_target = w4  # Two tokens ahead
```

### Why This Works
- **Position specialization**: Each head focuses on specific future positions
- **Shared representations**: All heads benefit from base model's understanding
- **Complementary predictions**: Different heads capture different aspects

## Medusa vs. Traditional Spec Decoding

| Aspect | Traditional | Medusa |
|--------|-------------|---------|
| **Models needed** | 2 (draft + target) | 1 (with multiple heads) |
| **Candidate structure** | Linear sequences | Tree structures |
| **Training** | Separate models | Joint training |
| **Memory** | 2 full models | 1 model + lightweight heads |
| **Flexibility** | Different model architectures | Same architecture |

## Practical Exercises

### Exercise 1: Head Analysis
1. Generate sequences and track which heads contribute most
2. Analyze prediction accuracy by head and position
3. Identify patterns in head specialization

### Exercise 2: Tree Optimization
1. Experiment with different tree construction strategies
2. Compare breadth-first vs. depth-first candidate generation
3. Find optimal tree size for your use case

### Exercise 3: Performance Comparison
1. Compare Medusa vs. traditional speculative decoding
2. Measure speedup, memory usage, and quality
3. Identify scenarios where each approach excels

## Real-World Impact

Medusa-style approaches are used in:
- **Production inference**: Major cloud providers use similar techniques
- **Edge deployment**: Single-model approach reduces memory requirements
- **Research**: Foundation for many recent speculation methods

## What's Next?

Now you understand both traditional and Medusa-style speculative decoding! In [Implementation Comparison](./03-implementation-comparison.md), we'll compare all the approaches and see when to use each one.

---
**Key Takeaway**: Medusa eliminates the need for separate draft models by adding multiple prediction heads to a single model, enabling tree-based speculation that can be more efficient and easier to deploy!