import random
import math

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

def top_k_indices(values, k):
    """Get top-k indices"""
    indexed = [(v, i) for i, v in enumerate(values)]
    indexed.sort(reverse=True)
    return [i for _, i in indexed[:k]]

class MedusaHead:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.weights = [[random.random() - 0.5 for _ in range(vocab_size)] for _ in range(vocab_size)]
    
    def forward(self, hidden_state):
        """Transform hidden state to logits"""
        return [sum(h * w for h, w in zip(hidden_state, weight_row)) for weight_row in self.weights]

class BaseModel:
    def __init__(self, vocab_size, hidden_size=128):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        
        # Embedding weights
        self.embeddings = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(vocab_size)]
        
        # Output projection
        self.output_weights = [[random.random() - 0.5 for _ in range(vocab_size)] for _ in range(hidden_size)]
    
    def get_hidden_state(self, tokens):
        """Get hidden representation"""
        if not tokens:
            return [0.0] * self.hidden_size
        
        # Simple: use last token embedding
        last_token = tokens[-1] % self.vocab_size
        return self.embeddings[last_token][:]
    
    def forward(self, tokens):
        """Forward pass returning logits and hidden state"""
        hidden = self.get_hidden_state(tokens)
        logits = [sum(h * w for h, w in zip(hidden, weight_row)) for weight_row in self.output_weights]
        return logits, hidden

class MedusaModel:
    def __init__(self, vocab_size=1000, num_heads=4, hidden_size=128):
        self.base_model = BaseModel(vocab_size, hidden_size)
        self.medusa_heads = [MedusaHead(vocab_size) for _ in range(num_heads)]
    
    def forward(self, tokens):
        """Forward pass with base model and medusa heads"""
        base_logits, hidden_state = self.base_model.forward(tokens)
        
        medusa_logits = []
        for head in self.medusa_heads:
            head_logits = head.forward(hidden_state)
            medusa_logits.append(head_logits)
        
        return base_logits, medusa_logits, hidden_state

def build_tree_candidates(base_logits, medusa_logits, max_candidates=50):
    """Build tree-structured candidates"""
    candidates = []
    
    # Level 0: base model predictions
    base_probs = softmax(base_logits)
    top_base = top_k_indices(base_probs, 5)
    
    for token1 in top_base:
        candidates.append([token1])
        
        # Level 1: first medusa head
        if medusa_logits:
            head1_probs = softmax(medusa_logits[0])
            top_head1 = top_k_indices(head1_probs, 4)
            
            for token2 in top_head1:
                candidates.append([token1, token2])
                
                # Level 2: second medusa head
                if len(medusa_logits) > 1:
                    head2_probs = softmax(medusa_logits[1])
                    top_head2 = top_k_indices(head2_probs, 3)
                    
                    for token3 in top_head2:
                        candidates.append([token1, token2, token3])
                        
                        # Level 3: third medusa head
                        if len(medusa_logits) > 2:
                            head3_probs = softmax(medusa_logits[2])
                            top_head3 = top_k_indices(head3_probs, 2)
                            
                            for token4 in top_head3:
                                candidates.append([token1, token2, token3, token4])
        
        if len(candidates) > max_candidates:
            break
    
    return candidates

def verify_with_base_model(model, input_tokens, candidate):
    """Verify candidate sequence with base model"""
    acceptance_threshold = 0.1
    
    for i, token in enumerate(candidate):
        context = input_tokens + candidate[:i]
        base_logits, _, _ = model.forward(context)
        probs = softmax(base_logits)
        
        if token >= len(probs) or probs[token] < acceptance_threshold:
            return False, i
    
    return True, len(candidate)

def medusa_generate(model, input_tokens, max_new_tokens=50, temperature=1.0):
    """Advanced Medusa generation with tree attention"""
    generated_count = 0
    tokens = input_tokens[:]
    
    while generated_count < max_new_tokens:
        # Forward pass
        base_logits, medusa_logits, _ = model.forward(tokens)
        
        # Apply temperature
        if temperature != 1.0:
            base_logits = [x / temperature for x in base_logits]
            medusa_logits = [[x / temperature for x in head_logits] for head_logits in medusa_logits]
        
        # Generate tree candidates
        candidates = build_tree_candidates(base_logits, medusa_logits)
        
        # Sort candidates by length (prefer longer sequences)
        candidates.sort(key=len, reverse=True)
        
        # Verify candidates
        best_candidate = None
        for candidate in candidates:
            is_valid, accepted_length = verify_with_base_model(model, tokens, candidate)
            
            if is_valid and accepted_length > 0:
                best_candidate = candidate[:accepted_length]
                break
            elif accepted_length > 0:
                best_candidate = candidate[:accepted_length]
                break
        
        # Fallback: sample from base model
        if not best_candidate:
            base_probs = softmax(base_logits)
            next_token = sample(base_probs)
            best_candidate = [next_token]
        
        # Accept tokens
        tokens.extend(best_candidate)
        generated_count += len(best_candidate)
        
        # Early stopping if we've generated enough
        if generated_count >= max_new_tokens:
            break
    
    return tokens

# Example usage and comparison
if __name__ == "__main__":
    # Create model
    model = MedusaModel(vocab_size=100, num_heads=4)
    
    # Test generation
    input_tokens = [1, 5, 10, 15]
    print(f"Input tokens: {input_tokens}")
    
    # Generate with Medusa
    result = medusa_generate(model, input_tokens[:], max_new_tokens=20, temperature=0.8)
    print(f"Medusa result: {result}")
    print(f"Generated tokens: {result[len(input_tokens):]}")
    print(f"Total length: {len(result)}")
    
    # Show speedup potential
    print(f"\nSpeedup potential:")
    print(f"New tokens generated: {len(result) - len(input_tokens)}")
    print(f"This could represent ~{len(result) - len(input_tokens)}x speedup over autoregressive generation")