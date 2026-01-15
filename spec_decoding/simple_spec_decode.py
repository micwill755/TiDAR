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

# Example usage
if __name__ == "__main__":
    draft_model = MockModel()
    target_model = MockModel()
    
    input_tokens = [1, 2, 3]
    result = spec_decode(draft_model, target_model, input_tokens)
    print(f"Generated sequence: {result}")