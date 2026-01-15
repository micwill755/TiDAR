import random
import math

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

def top_k(probs, k):
    """Get top-k indices"""
    indexed_probs = [(p, i) for i, p in enumerate(probs)]
    indexed_probs.sort(reverse=True)
    return [i for _, i in indexed_probs[:k]]

class MedusaModel:
    def __init__(self, vocab_size=1000, num_heads=4):
        self.vocab_size = vocab_size
        self.num_heads = num_heads
        
        # Base model weights
        self.base_weights = [[random.random() for _ in range(vocab_size)] for _ in range(vocab_size)]
        
        # Medusa head weights
        self.head_weights = [
            [[random.random() for _ in range(vocab_size)] for _ in range(vocab_size)]
            for _ in range(num_heads)
        ]
    
    def forward(self, tokens):
        """Forward pass returning base logits and medusa head logits"""
        if not tokens:
            base_logits = [0.0] * self.vocab_size
        else:
            last_token = tokens[-1]
            base_logits = self.base_weights[last_token % self.vocab_size]
        
        # Medusa head predictions
        medusa_logits = []
        for head_weights in self.head_weights:
            if not tokens:
                head_logits = [0.0] * self.vocab_size
            else:
                last_token = tokens[-1]
                head_logits = head_weights[last_token % self.vocab_size]
            medusa_logits.append(head_logits)
        
        return base_logits, medusa_logits

def generate_candidates(base_logits, medusa_logits, top_k_val=5):
    """Generate candidate sequences using tree structure"""
    candidates = []
    
    # Get top-k tokens from base model
    base_probs = softmax(base_logits)
    top_tokens = top_k(base_probs, top_k_val)
    
    for token in top_tokens:
        candidates.append([token])
        
        # Extend with first medusa head
        if medusa_logits:
            head_probs = softmax(medusa_logits[0])
            top_second = top_k(head_probs, 3)
            
            for second_token in top_second:
                candidates.append([token, second_token])
                
                # Extend with second medusa head
                if len(medusa_logits) > 1:
                    head2_probs = softmax(medusa_logits[1])
                    top_third = top_k(head2_probs, 2)
                    
                    for third_token in top_third:
                        candidates.append([token, second_token, third_token])
    
    return candidates

def verify_candidates(model, input_tokens, candidates):
    """Verify candidates and return best accepted sequence"""
    best_candidate = []
    
    for candidate in candidates:
        # Test candidate sequence
        test_tokens = input_tokens + candidate
        accepted = True
        
        # Verify each token in candidate
        for i, token in enumerate(candidate):
            context = input_tokens + candidate[:i]
            base_logits, _ = model.forward(context)
            probs = softmax(base_logits)
            
            # Simple acceptance criterion
            if probs[token] < 0.05:  # Threshold
                accepted = False
                break
        
        if accepted and len(candidate) > len(best_candidate):
            best_candidate = candidate
    
    if best_candidate:
        return best_candidate
    else:
        # Fallback: sample from base model
        base_logits, _ = model.forward(input_tokens)
        probs = softmax(base_logits)
        return [sample(probs)]

def medusa_decode(model, input_tokens, max_new_tokens=10):
    """Main Medusa decoding function"""
    generated = 0
    
    while generated < max_new_tokens:
        # Forward pass
        base_logits, medusa_logits = model.forward(input_tokens)
        
        # Generate candidates
        candidates = generate_candidates(base_logits, medusa_logits)
        
        # Verify and accept
        accepted_tokens = verify_candidates(model, input_tokens, candidates)
        
        # Update sequence
        input_tokens.extend(accepted_tokens)
        generated += len(accepted_tokens)
    
    return input_tokens

# Example usage
if __name__ == "__main__":
    model = MedusaModel(vocab_size=100, num_heads=3)
    input_tokens = [1, 2, 3]
    
    result = medusa_decode(model, input_tokens[:], max_new_tokens=15)
    print(f"Input: {input_tokens}")
    print(f"Generated: {result}")
    print(f"New tokens: {result[len(input_tokens):]}")