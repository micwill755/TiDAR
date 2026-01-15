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

def dot_product(a, b):
    """Compute dot product of two vectors"""
    return sum(x * y for x, y in zip(a, b))

class AdvancedChainModel:
    """Advanced autoregressive model with attention and variable context"""
    
    def __init__(self, vocab_size=20, hidden_size=8, max_context=10):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_context = max_context
        
        # Token embeddings
        self.embeddings = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(vocab_size)]
        
        # Attention weights
        self.query_weights = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(hidden_size)]
        self.key_weights = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(hidden_size)]
        self.value_weights = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(hidden_size)]
        
        # Output projection
        self.output_weights = [[random.random() - 0.5 for _ in range(vocab_size)] for _ in range(hidden_size)]
        
        # Position embeddings
        self.position_embeddings = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(max_context)]
    
    def get_embedding(self, token, position=0):
        """Get token embedding with positional encoding"""
        token_emb = self.embeddings[token % self.vocab_size]
        pos_emb = self.position_embeddings[position % self.max_context]
        
        # Add positional encoding
        combined = []
        for i in range(self.hidden_size):
            combined.append(token_emb[i] + pos_emb[i])
        
        return combined
    
    def attention(self, query, keys, values):
        """Compute attention over context"""
        if not keys:
            return [0.0] * self.hidden_size
        
        # Compute attention scores
        scores = []
        for key in keys:
            score = dot_product(query, key)
            scores.append(score)
        
        # Softmax attention weights
        attention_weights = softmax(scores)
        
        # Weighted sum of values
        attended = [0.0] * self.hidden_size
        for weight, value in zip(attention_weights, values):
            for i in range(self.hidden_size):
                attended[i] += weight * value[i]
        
        return attended, attention_weights
    
    def forward(self, context, position):
        """Forward pass to get next token distribution"""
        if not context:
            # Initial distribution (learned)
            logits = [random.random() - 0.5 for _ in range(self.vocab_size)]
            return softmax(logits), []
        
        # Get embeddings for context
        context_embeddings = []
        for i, token in enumerate(context[-self.max_context:]):
            emb = self.get_embedding(token, i)
            context_embeddings.append(emb)
        
        # Compute query for next position
        query_emb = self.get_embedding(0, position)  # Dummy token for position
        query = []
        for i in range(self.hidden_size):
            q_i = sum(query_emb[j] * self.query_weights[j][i] for j in range(self.hidden_size))
            query.append(q_i)
        
        # Compute keys and values
        keys = []
        values = []
        for emb in context_embeddings:
            # Key
            key = []
            for i in range(self.hidden_size):
                k_i = sum(emb[j] * self.key_weights[j][i] for j in range(self.hidden_size))
                key.append(k_i)
            keys.append(key)
            
            # Value
            value = []
            for i in range(self.hidden_size):
                v_i = sum(emb[j] * self.value_weights[j][i] for j in range(self.hidden_size))
                value.append(v_i)
            values.append(value)
        
        # Apply attention
        attended, attention_weights = self.attention(query, keys, values)
        
        # Output projection
        logits = []
        for i in range(self.vocab_size):
            logit = sum(attended[j] * self.output_weights[j][i] for j in range(self.hidden_size))
            logits.append(logit)
        
        probs = softmax(logits)
        return probs, attention_weights
    
    def log_probability(self, sequence):
        """Compute log P(x1, x2, ..., xn) with full context"""
        if not sequence:
            return 0.0
        
        log_prob = 0.0
        
        for i in range(len(sequence)):
            context = sequence[:i]  # All previous tokens
            probs, _ = self.forward(context, i)
            
            token_prob = probs[sequence[i]]
            log_prob += math.log(token_prob + 1e-8)
        
        return log_prob
    
    def generate_with_attention(self, length=8, temperature=1.0):
        """Generate sequence with attention visualization"""
        sequence = []
        attention_history = []
        
        for i in range(length):
            probs, attention_weights = self.forward(sequence, i)
            
            # Apply temperature
            if temperature != 1.0:
                logits = [math.log(p + 1e-8) / temperature for p in probs]
                probs = softmax(logits)
            
            next_token = sample(probs)
            sequence.append(next_token)
            attention_history.append(attention_weights)
        
        return sequence, attention_history
    
    def beam_search(self, beam_size=3, max_length=6):
        """Generate using beam search"""
        # Initialize beams: (sequence, log_prob)
        beams = [([], 0.0)]
        
        for length in range(max_length):
            new_beams = []
            
            for sequence, log_prob in beams:
                probs, _ = self.forward(sequence, length)
                
                # Get top-k tokens
                indexed_probs = [(p, i) for i, p in enumerate(probs)]
                indexed_probs.sort(reverse=True)
                
                for prob, token in indexed_probs[:beam_size]:
                    new_sequence = sequence + [token]
                    new_log_prob = log_prob + math.log(prob + 1e-8)
                    new_beams.append((new_sequence, new_log_prob))
            
            # Keep top beams
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]
        
        return beams
    
    def conditional_entropy(self, context):
        """Compute H(X_next | context)"""
        probs, _ = self.forward(context, len(context))
        entropy = -sum(p * math.log(p + 1e-8) for p in probs if p > 0)
        return entropy

# Example usage
if __name__ == "__main__":
    model = AdvancedChainModel(vocab_size=12, hidden_size=6, max_context=8)
    
    # Generate with attention
    print("Advanced Chain Factorization with Attention:")
    sequence, attention_history = model.generate_with_attention(length=7, temperature=0.8)
    log_prob = model.log_probability(sequence)
    
    print(f"Generated sequence: {sequence}")
    print(f"Log probability: {log_prob:.3f}")
    print(f"Probability: {math.exp(log_prob):.8f}")
    
    # Show attention weights
    print(f"\nAttention weights (how much each position attends to previous tokens):")
    for i, (token, weights) in enumerate(zip(sequence, attention_history)):
        if weights:
            weights_str = [f"{w:.2f}" for w in weights]
            print(f"Position {i} (token {token}): {weights_str}")
        else:
            print(f"Position {i} (token {token}): [initial]")
    
    # Beam search
    print(f"\nBeam search results:")
    beams = model.beam_search(beam_size=3, max_length=5)
    for i, (seq, log_prob) in enumerate(beams):
        print(f"Beam {i+1}: {seq} (log_prob: {log_prob:.3f})")
    
    # Show conditional entropy
    print(f"\nConditional entropy analysis:")
    test_contexts = [
        [],
        [1],
        [1, 5],
        [1, 5, 3],
        [1, 5, 3, 8]
    ]
    
    for context in test_contexts:
        entropy = model.conditional_entropy(context)
        print(f"H(X_next | {context}) = {entropy:.3f}")
    
    # Factorization demonstration
    print(f"\nFactorization for sequence {sequence[:4]}:")
    print("P(x1, x2, x3, x4) = P(x1) * P(x2|x1) * P(x3|x1,x2) * P(x4|x1,x2,x3)")
    
    factors = []
    for i in range(4):
        context = sequence[:i]
        probs, _ = model.forward(context, i)
        factor = probs[sequence[i]]
        factors.append(factor)
        
        if i == 0:
            print(f"P({sequence[i]}) = {factor:.4f}")
        else:
            print(f"P({sequence[i]}|{context}) = {factor:.4f}")
    
    product = 1.0
    for f in factors:
        product *= f
    
    print(f"Product: {product:.8f}")
    print(f"Direct: {math.exp(model.log_probability(sequence[:4])):.8f}")
    
    # Show how context length affects predictions
    print(f"\nEffect of context length on next token prediction:")
    base_context = [2, 7, 1, 4]
    for context_len in range(1, len(base_context) + 1):
        context = base_context[:context_len]
        probs, _ = model.forward(context, context_len)
        top_token = max(range(len(probs)), key=lambda i: probs[i])
        top_prob = probs[top_token]
        entropy = model.conditional_entropy(context)
        
        print(f"Context {context}: top_token={top_token} (p={top_prob:.3f}), H={entropy:.3f}")