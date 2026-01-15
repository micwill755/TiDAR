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

def create_blocks(tokens, block_size):
    """Split tokens into blocks"""
    blocks = []
    for i in range(0, len(tokens), block_size):
        block = tokens[i:i + block_size]
        # Pad if necessary
        while len(block) < block_size:
            block.append(0)  # Padding token
        blocks.append(block)
    return blocks

def flatten_blocks(blocks):
    """Flatten blocks back to token sequence"""
    tokens = []
    for block in blocks:
        tokens.extend(block)
    return tokens

def add_block_noise(blocks, noise_level, vocab_size, mask_block_id):
    """Add noise by masking entire blocks"""
    noisy_blocks = []
    for block in blocks:
        if random.random() < noise_level:
            # Mask entire block
            noisy_blocks.append([mask_block_id] * len(block))
        else:
            noisy_blocks.append(block[:])
    return noisy_blocks

class BlockDiffusionModel:
    def __init__(self, vocab_size=1000, block_size=4, hidden_size=128):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.hidden_size = hidden_size
        self.mask_block_id = vocab_size - 1
        
        # Block-level embeddings
        self.token_embeddings = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(vocab_size)]
        self.block_encoder = [[random.random() - 0.5 for _ in range(hidden_size)] for _ in range(hidden_size)]
        self.block_decoder = [[random.random() - 0.5 for _ in range(vocab_size)] for _ in range(hidden_size)]
    
    def encode_block(self, block):
        """Encode a block to hidden representation"""
        # Average token embeddings in block
        block_hidden = [0.0] * self.hidden_size
        valid_tokens = 0
        
        for token in block:
            if token != self.mask_block_id:
                token_emb = self.token_embeddings[token % self.vocab_size]
                for i in range(self.hidden_size):
                    block_hidden[i] += token_emb[i]
                valid_tokens += 1
        
        if valid_tokens > 0:
            for i in range(self.hidden_size):
                block_hidden[i] /= valid_tokens
        
        # Transform through encoder
        encoded = []
        for i in range(self.hidden_size):
            val = sum(block_hidden[j] * self.block_encoder[j][i] for j in range(self.hidden_size))
            encoded.append(val)
        
        return encoded
    
    def decode_block(self, hidden_state):
        """Decode hidden state to block of tokens"""
        block_logits = []
        
        for pos in range(self.block_size):
            # Position-specific decoding
            pos_hidden = hidden_state[:]
            pos_factor = math.sin(pos * 0.5)
            for i in range(self.hidden_size):
                pos_hidden[i] += pos_factor * 0.1
            
            # Decode to vocab logits
            token_logits = []
            for vocab_idx in range(self.vocab_size):
                logit = sum(pos_hidden[i] * self.block_decoder[i][vocab_idx] for i in range(self.hidden_size))
                token_logits.append(logit)
            
            block_logits.append(token_logits)
        
        return block_logits
    
    def forward(self, noisy_blocks, timestep):
        """Predict original blocks from noisy input"""
        predicted_blocks = []
        
        for block in noisy_blocks:
            # Encode block
            hidden = self.encode_block(block)
            
            # Add timestep information
            timestep_factor = math.cos(timestep * math.pi)
            for i in range(self.hidden_size):
                hidden[i] += timestep_factor * 0.1
            
            # Decode to predictions
            block_logits = self.decode_block(hidden)
            predicted_blocks.append(block_logits)
        
        return predicted_blocks

def block_diffusion_sample(model, num_blocks, num_steps=10):
    """Generate tokens using block diffusion"""
    # Start with all masked blocks
    blocks = [[model.mask_block_id] * model.block_size for _ in range(num_blocks)]
    
    for step in range(num_steps):
        timestep = (num_steps - step) / num_steps
        
        # Predict original blocks
        predicted_blocks = model.forward(blocks, timestep)
        
        # Sample new blocks for masked positions
        for block_idx in range(num_blocks):
            if blocks[block_idx][0] == model.mask_block_id:  # Check if block is masked
                block_logits = predicted_blocks[block_idx]
                
                # Sample each position in block
                new_block = []
                for pos in range(model.block_size):
                    probs = softmax(block_logits[pos])
                    
                    # Apply temperature
                    temperature = max(0.1, timestep)
                    if temperature != 1.0:
                        probs = softmax([x / temperature for x in block_logits[pos]])
                    
                    new_token = sample(probs)
                    new_block.append(new_token)
                
                # Unmask block with probability
                if random.random() < 1.0 - timestep * 0.3:
                    blocks[block_idx] = new_block
    
    return blocks

def block_diffusion_train_step(model, clean_blocks):
    """Simulate training step for block diffusion"""
    # Add block-level noise
    noise_level = random.random() * 0.7
    noisy_blocks = add_block_noise(clean_blocks, noise_level, model.vocab_size, model.mask_block_id)
    
    # Predict original blocks
    timestep = noise_level
    predicted_blocks = model.forward(noisy_blocks, timestep)
    
    # Calculate loss
    total_loss = 0.0
    num_predictions = 0
    
    for block_idx, (clean_block, pred_block, noisy_block) in enumerate(zip(clean_blocks, predicted_blocks, noisy_blocks)):
        if noisy_block[0] == model.mask_block_id:  # Block was masked
            for pos, (clean_token, pred_logits) in enumerate(zip(clean_block, pred_block)):
                probs = softmax(pred_logits)
                if clean_token < len(probs):
                    total_loss -= math.log(probs[clean_token] + 1e-8)
                    num_predictions += 1
    
    return total_loss / max(1, num_predictions)

# Example usage
if __name__ == "__main__":
    model = BlockDiffusionModel(vocab_size=100, block_size=4)
    
    # Generate sequence
    print("Block Diffusion Generation:")
    generated_blocks = block_diffusion_sample(model, num_blocks=3, num_steps=12)
    generated_tokens = flatten_blocks(generated_blocks)
    print(f"Generated blocks: {generated_blocks}")
    print(f"Flattened tokens: {generated_tokens}")
    
    # Training example
    clean_tokens = [10, 25, 30, 45, 60, 75, 80, 90]
    clean_blocks = create_blocks(clean_tokens, model.block_size)
    loss = block_diffusion_train_step(model, clean_blocks)
    print(f"\nTraining loss: {loss:.3f}")
    
    # Show block denoising process
    print("\nBlock denoising process:")
    blocks = [[model.mask_block_id] * model.block_size for _ in range(2)]
    
    for step in range(4):
        timestep = (4 - step) / 4
        predicted = model.forward(blocks, timestep)
        
        # Update some blocks
        for block_idx in range(len(blocks)):
            if blocks[block_idx][0] == model.mask_block_id and random.random() < 0.4:
                new_block = []
                for pos in range(model.block_size):
                    probs = softmax(predicted[block_idx][pos])
                    new_block.append(sample(probs))
                blocks[block_idx] = new_block
        
        print(f"Step {step}: {blocks}")
    
    print(f"\nFinal tokens: {flatten_blocks(blocks)}")