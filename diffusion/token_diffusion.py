import random
import math

def add_noise(tokens, noise_level, vocab_size, mask_token_id):
    """Add noise to tokens by randomly masking them"""
    noisy_tokens = []
    for token in tokens:
        if random.random() < noise_level:
            noisy_tokens.append(mask_token_id)
        else:
            noisy_tokens.append(token)
    return noisy_tokens

def softmax(logits):
    """Raw softmax implementation"""
    if not logits:
        return []
    max_logit = max(logits)
    exp_logits = [math.exp(x - max_logit) for x in logits]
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

class TokenDiffusionModel:
    def __init__(self, vocab_size=1000, hidden_size=128):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.mask_token_id = vocab_size - 1
        
        # Simple embedding and output layers
        self.embeddings = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(vocab_size)]
        self.output_weights = [[random.random() - 0.5 for _ in range(vocab_size)] for _ in range(hidden_size)]
    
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

# Example usage
if __name__ == "__main__":
    model = TokenDiffusionModel(vocab_size=100)
    
    # Generate sequence
    print("Token Diffusion Generation:")
    generated = token_diffusion_sample(model, length=8, num_steps=15)
    print(f"Generated tokens: {generated}")
    
    # Training example
    clean_sequence = [10, 25, 30, 45, 60, 75]
    loss = token_diffusion_train_step(model, clean_sequence)
    print(f"\nTraining loss: {loss:.3f}")
    
    # Show denoising process
    print("\nDenoising process:")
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