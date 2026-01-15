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

class SimpleChainModel:
    """Simple autoregressive model: P(x1, x2, ..., xn) = P(x1) * P(x2|x1) * P(x3|x1,x2) * ..."""
    
    def __init__(self, vocab_size=10):
        self.vocab_size = vocab_size
        
        # P(x1) - initial distribution
        self.initial_probs = [1.0 / vocab_size] * vocab_size
        
        # P(xi | x1, ..., xi-1) - transition probabilities (simplified)
        # For simplicity, use bigram model: P(xi | xi-1)
        self.transition_probs = {}
        for prev_token in range(vocab_size):
            # Random transition probabilities
            probs = [random.random() for _ in range(vocab_size)]
            total = sum(probs)
            self.transition_probs[prev_token] = [p / total for p in probs]
    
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
    
    def probability(self, sequence):
        """Compute P(x1, x2, ..., xn)"""
        return math.exp(self.log_probability(sequence))
    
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
    
    def conditional_probability(self, token, context):
        """Compute P(token | context)"""
        if not context:
            return self.initial_probs[token]
        else:
            # Use last token as context (bigram)
            prev_token = context[-1]
            return self.transition_probs[prev_token][token]

# Example usage
if __name__ == "__main__":
    model = SimpleChainModel(vocab_size=5)
    
    # Generate sequences
    print("Simple Chain Factorization:")
    for i in range(3):
        seq = model.generate(length=6)
        prob = model.probability(seq)
        log_prob = model.log_probability(seq)
        print(f"Sequence {i+1}: {seq}")
        print(f"  P(sequence) = {prob:.6f}")
        print(f"  log P(sequence) = {log_prob:.3f}")
        print()
    
    # Show factorization
    test_seq = [1, 2, 0, 3]
    print(f"Factorization for sequence {test_seq}:")
    print(f"P({test_seq}) = P({test_seq[0]}) * P({test_seq[1]}|{test_seq[0]}) * P({test_seq[2]}|{test_seq[1]}) * P({test_seq[3]}|{test_seq[2]})")
    
    p1 = model.initial_probs[test_seq[0]]
    p2 = model.conditional_probability(test_seq[1], [test_seq[0]])
    p3 = model.conditional_probability(test_seq[2], [test_seq[1]])
    p4 = model.conditional_probability(test_seq[3], [test_seq[2]])
    
    print(f"         = {p1:.3f} * {p2:.3f} * {p3:.3f} * {p4:.3f}")
    print(f"         = {p1 * p2 * p3 * p4:.6f}")
    print(f"Direct computation: {model.probability(test_seq):.6f}")
    
    # Show how probability changes with sequence length
    print(f"\nProbability vs sequence length:")
    base_seq = [1, 2]
    for length in range(2, 7):
        seq = model.generate(length)
        seq[:2] = base_seq  # Fix first two tokens
        prob = model.probability(seq)
        print(f"Length {length}: {seq} -> P = {prob:.6f}")