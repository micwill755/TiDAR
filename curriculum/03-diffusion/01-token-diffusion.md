# 3.1 Token Diffusion

## Learning Objectives
- Understand non-autoregressive text generation
- Learn how diffusion applies to discrete tokens
- Implement token-level denoising

## Theory

### Beyond Sequential Generation

Traditional text generation is **sequential**:
```
"" → "The" → "The cat" → "The cat sat" → ...
```

**Token diffusion** is **parallel**:
```
"[MASK] [MASK] [MASK] [MASK]" → "The cat sat down"
```

All tokens are generated simultaneously!

### The Diffusion Process

**Forward process** (add noise):
```
"The cat sat" → "The [MASK] sat" → "[MASK] [MASK] sat" → "[MASK] [MASK] [MASK]"
```

**Reverse process** (denoise):
```
"[MASK] [MASK] [MASK]" → "[MASK] cat [MASK]" → "The cat [MASK]" → "The cat sat"
```

### Why This Works

- **Parallel generation**: All positions updated simultaneously
- **Iterative refinement**: Multiple denoising steps improve quality
- **Flexible order**: Can unmask tokens in any order

## Code Walkthrough: Token Diffusion Implementation

Let's examine `../diffusion/token_diffusion.py` in detail:

### Noise Addition Function

```python
def add_noise(tokens, noise_level, vocab_size, mask_token_id):
    """Add noise to tokens by randomly masking them"""
    noisy_tokens = []
    for token in tokens:
        if random.random() < noise_level:
            noisy_tokens.append(mask_token_id)
        else:
            noisy_tokens.append(token)
    return noisy_tokens
```

**What's happening:**
1. **Random masking**: Each token has `noise_level` probability of being masked
2. **Discrete noise**: Unlike continuous diffusion, we use discrete masks as "noise"
3. **Preservation**: Tokens not masked remain unchanged

### The Token Diffusion Model

```python
class TokenDiffusionModel:
    def __init__(self, vocab_size=1000, hidden_size=128):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.mask_token_id = vocab_size - 1
        
        # Simple embedding and output layers
        self.embeddings = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(vocab_size)]
        self.output_weights = [[random.random() - 0.5 for _ in range(vocab_size)] for _ in range(hidden_size)]
```

**Architecture components:**
1. **Mask token**: Special token representing "unknown" or "noisy" positions
2. **Embeddings**: Convert tokens to dense vectors
3. **Output projection**: Convert hidden states back to vocabulary probabilities

### Forward Pass with Timestep

```python
def forward(self, noisy_tokens, timestep):
    """Predict original tokens from noisy input"""
    # Simple context: average embeddings
    if not noisy_tokens:
        hidden = [0.0] * self.hidden_size
    else:
        hidden = [0.0] * self.hidden_size
        for token in noisy_tokens:
            token_emb = self.embeddings[token % self.vocab_size]
            for i in range(self.hidden_size):
                hidden[i] += token_emb[i]
        
        # Average
        for i in range(self.hidden_size):
            hidden[i] /= len(noisy_tokens)
    
    # Add timestep embedding (simplified)
    timestep_factor = math.sin(timestep * 0.1)
    for i in range(self.hidden_size):
        hidden[i] += timestep_factor * 0.1
    
    # Output logits for each position
    logits_per_pos = []
    for pos in range(len(noisy_tokens)):
        pos_logits = []
        for vocab_idx in range(self.vocab_size):
            logit = sum(h * w for h, w in zip(hidden, self.output_weights[vocab_idx]))
            pos_logits.append(logit)
        logits_per_pos.append(pos_logits)
    
    return logits_per_pos
```

**Key aspects:**
1. **Context encoding**: Average all token embeddings to get sequence representation
2. **Timestep conditioning**: Add timestep information to guide denoising
3. **Position-wise prediction**: Generate logits for each position independently

### Generation Process

```python
def token_diffusion_sample(model, length, num_steps=10):
    """Generate tokens using diffusion process"""
    # Start with all masked tokens
    tokens = [model.mask_token_id] * length
    
    for step in range(num_steps):
        timestep = (num_steps - step) / num_steps
        
        # Predict original tokens
        logits_per_pos = model.forward(tokens, timestep)
        
        # Sample new tokens for masked positions
        for pos in range(length):
            if tokens[pos] == model.mask_token_id:
                probs = softmax(logits_per_pos[pos])
                # Gradually reduce randomness
                temperature = timestep
                if temperature > 0:
                    probs = softmax([x / temperature for x in logits_per_pos[pos]])
                
                new_token = sample(probs)
                
                # Only unmask with some probability
                if random.random() < 1.0 - timestep * 0.5:
                    tokens[pos] = new_token
    
    return tokens
```

**Generation algorithm:**
1. **Initialize**: Start with all positions masked
2. **Iterative denoising**: For each timestep, predict and potentially unmask tokens
3. **Temperature scheduling**: Reduce randomness as we approach final result
4. **Gradual unmasking**: Don't unmask everything at once - gradual revelation

### Training Simulation

```python
def token_diffusion_train_step(model, clean_tokens):
    """Simulate one training step"""
    # Add random noise
    noise_level = random.random() * 0.8
    noisy_tokens = add_noise(clean_tokens, noise_level, model.vocab_size, model.mask_token_id)
    
    # Predict original tokens
    timestep = noise_level
    predicted_logits = model.forward(noisy_tokens, timestep)
    
    # Calculate loss (simplified)
    loss = 0.0
    for pos, (clean_token, pred_logits) in enumerate(zip(clean_tokens, predicted_logits)):
        if noisy_tokens[pos] == model.mask_token_id:
            probs = softmax(pred_logits)
            if clean_token < len(probs):
                loss -= math.log(probs[clean_token] + 1e-8)
    
    return loss / len(clean_tokens)
```

**Training process:**
1. **Add noise**: Randomly mask some tokens from clean sequence
2. **Predict**: Model tries to predict original tokens at masked positions
3. **Loss calculation**: Cross-entropy loss only on masked positions
4. **Timestep conditioning**: Noise level becomes the timestep

## Understanding the Output

When you run the code, you'll see:

```python
# Generate sequence
generated = token_diffusion_sample(model, length=8, num_steps=15)
print(f"Generated tokens: {generated}")

# Training example
clean_sequence = [10, 25, 30, 45, 60, 75]
loss = token_diffusion_train_step(model, clean_sequence)
print(f"Training loss: {loss:.3f}")
```

### Denoising Process Visualization

```python
# Show denoising process
tokens = [model.mask_token_id] * 6
for step in range(5):
    timestep = (5 - step) / 5
    logits_per_pos = model.forward(tokens, timestep)
    
    # Update some positions
    for pos in range(len(tokens)):
        if tokens[pos] == model.mask_token_id and random.random() < 0.3:
            probs = softmax(logits_per_pos[pos])
            tokens[pos] = sample(probs)
    
    print(f"Step {step}: {tokens}")
```

**Sample output:**
```
Step 0: [99, 99, 99, 99, 99, 99]  # All masked
Step 1: [99, 25, 99, 99, 99, 99]  # One token unmasked
Step 2: [10, 25, 99, 45, 99, 99]  # More tokens revealed
Step 3: [10, 25, 30, 45, 99, 75]  # Nearly complete
Step 4: [10, 25, 30, 45, 60, 75]  # Final result
```

## Key Concepts

### Noise Schedule
Controls how much masking happens at each timestep:
- **High noise** (early): Most tokens masked
- **Low noise** (late): Few tokens masked
- **Gradual transition**: Smooth denoising process

### Denoising Model
Learns to predict original tokens from noisy (partially masked) sequences:
```
Input:  "The [MASK] sat on [MASK]"
Output: Predictions for each position
        Position 0: P("The") = 0.9, P("A") = 0.1, ...
        Position 1: P("cat") = 0.7, P("dog") = 0.2, ...
        Position 2: P("sat") = 0.95, ...
```

### Unmasking Strategy
- **Random**: Unmask positions randomly
- **Confidence-based**: Unmask high-confidence predictions first
- **Scheduled**: Follow a predetermined unmasking pattern

## Experiments to Try

### Experiment 1: Denoising Steps

```python
# Try different numbers of denoising steps
quick_result = token_diffusion_sample(model, length=8, num_steps=5)
careful_result = token_diffusion_sample(model, length=8, num_steps=20)

print(f"Quick (5 steps): {quick_result}")
print(f"Careful (20 steps): {careful_result}")
```

**Question**: How do more denoising steps affect quality?

### Experiment 2: Noise Schedules

```python
# Compare different noise patterns
def linear_schedule(step, total_steps):
    return step / total_steps

def cosine_schedule(step, total_steps):
    return 0.5 * (1 + math.cos(math.pi * step / total_steps))

# Test both schedules
for schedule_name, schedule_fn in [("Linear", linear_schedule), ("Cosine", cosine_schedule)]:
    tokens = [model.mask_token_id] * 6
    for step in range(10):
        noise_level = schedule_fn(step, 10)
        # Apply denoising with this noise level
        # ... (implementation details)
    print(f"{schedule_name} schedule result: {tokens}")
```

### Experiment 3: Unmasking Analysis

Track the denoising process:
- Which tokens get unmasked first?
- Are there patterns in the unmasking order?
- How does context affect unmasking decisions?

## Advantages of Token Diffusion

### Parallel Generation
- **Speed**: All tokens generated simultaneously
- **Efficiency**: Better GPU utilization than sequential generation

### Flexible Generation
- **Any order**: Can generate tokens in any sequence
- **Partial completion**: Can fill in missing parts of sequences
- **Controllable**: Can guide generation by fixing certain tokens

### Quality
- **Iterative refinement**: Multiple passes improve coherence
- **Global context**: Each token sees the entire sequence context

## Challenges and Limitations

### Discrete Nature
- **No gradual change**: Tokens are discrete, unlike continuous diffusion
- **Masking approximation**: Using masks as "noise" is an approximation

### Training Complexity
- **Multiple timesteps**: Need to train on various noise levels
- **Unmasking decisions**: Learning when/what to unmask is complex

### Computational Cost
- **Multiple steps**: Need several forward passes for generation
- **May be slower**: Despite parallelism, multiple steps can be costly

## Practical Exercises

### Exercise 1: Denoising Analysis
1. Track which tokens get unmasked at each step
2. Analyze the relationship between token confidence and unmasking order
3. Identify patterns in how context influences predictions

### Exercise 2: Noise Schedule Optimization
1. Implement different noise schedules (linear, cosine, exponential)
2. Compare their effects on generation quality
3. Find the optimal schedule for your use case

### Exercise 3: Partial Generation
1. Start with partially filled sequences (some tokens given)
2. Use diffusion to fill in the missing parts
3. Compare with autoregressive completion

## Real-World Applications

Token diffusion is used for:
- **Text infilling**: Fill in missing parts of documents
- **Controlled generation**: Generate text with specific constraints
- **Parallel decoding**: Speed up inference in some scenarios

## What's Next?

Token diffusion works on individual tokens. In [Block Diffusion](./02-block-diffusion.md), we'll see how to apply diffusion to blocks of tokens for better coherence and efficiency!

---
**Key Takeaway**: Token diffusion enables parallel text generation through iterative denoising, offering flexibility and potential speed advantages over sequential autoregressive methods!