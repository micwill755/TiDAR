import random
import math

def gaussian_noise(mean=0.0, std=1.0):
    """Generate Gaussian noise using Box-Muller transform"""
    u1 = random.random()
    u2 = random.random()
    z0 = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    return mean + std * z0

def add_gaussian_noise(data, noise_scale):
    """Add Gaussian noise to data"""
    return [x + gaussian_noise(0, noise_scale) for x in data]

def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """Linear noise schedule"""
    return [beta_start + (beta_end - beta_start) * t / (timesteps - 1) for t in range(timesteps)]

def compute_alpha_schedule(betas):
    """Compute alpha values from betas"""
    alphas = [1.0 - beta for beta in betas]
    alpha_bars = []
    alpha_bar = 1.0
    for alpha in alphas:
        alpha_bar *= alpha
        alpha_bars.append(alpha_bar)
    return alphas, alpha_bars

class DDPMModel:
    def __init__(self, data_dim=10, timesteps=100):
        self.data_dim = data_dim
        self.timesteps = timesteps
        
        # Noise schedule
        self.betas = linear_beta_schedule(timesteps)
        self.alphas, self.alpha_bars = compute_alpha_schedule(self.betas)
        
        # Simple neural network weights (data_dim + 1 for timestep -> data_dim)
        self.weights = [[random.random() - 0.5 for _ in range(data_dim + 1)] for _ in range(data_dim)]
    
    def forward_process(self, x0, t):
        """Add noise according to schedule at timestep t"""
        alpha_bar_t = self.alpha_bars[t]
        noise = [gaussian_noise() for _ in range(self.data_dim)]
        
        # x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
        xt = []
        for i in range(self.data_dim):
            xt_i = math.sqrt(alpha_bar_t) * x0[i] + math.sqrt(1 - alpha_bar_t) * noise[i]
            xt.append(xt_i)
        
        return xt, noise
    
    def predict_noise(self, xt, t):
        """Predict noise using simple neural network"""
        # Input: xt + timestep embedding
        timestep_emb = math.sin(t * 0.1)
        input_vec = xt + [timestep_emb]
        
        # Simple linear transformation
        predicted_noise = []
        for i in range(self.data_dim):
            noise_i = sum(input_vec[j] * self.weights[i][j] for j in range(len(input_vec)))
            predicted_noise.append(noise_i)
        
        return predicted_noise
    
    def reverse_step(self, xt, t):
        """Single reverse diffusion step"""
        if t == 0:
            return xt
        
        # Predict noise
        predicted_noise = self.predict_noise(xt, t)
        
        # Compute x_{t-1}
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bars[t]
        alpha_bar_t_prev = self.alpha_bars[t-1] if t > 0 else 1.0
        
        # Coefficient for xt
        coeff1 = 1.0 / math.sqrt(alpha_t)
        
        # Coefficient for predicted noise
        coeff2 = (1 - alpha_t) / math.sqrt(1 - alpha_bar_t)
        
        # Posterior variance
        beta_t = self.betas[t]
        posterior_var = beta_t * (1 - alpha_bar_t_prev) / (1 - alpha_bar_t)
        
        # x_{t-1} = coeff1 * (xt - coeff2 * predicted_noise) + sqrt(posterior_var) * z
        xt_prev = []
        for i in range(self.data_dim):
            mean = coeff1 * (xt[i] - coeff2 * predicted_noise[i])
            if t > 1:  # Add noise except for final step
                noise = gaussian_noise(0, math.sqrt(posterior_var))
                xt_prev.append(mean + noise)
            else:
                xt_prev.append(mean)
        
        return xt_prev

def ddpm_sample(model):
    """Generate sample using DDPM"""
    # Start from pure noise
    xt = [gaussian_noise() for _ in range(model.data_dim)]
    
    # Reverse diffusion
    for t in range(model.timesteps - 1, -1, -1):
        xt = model.reverse_step(xt, t)
    
    return xt

def ddpm_train_step(model, x0):
    """Simulate one training step"""
    # Random timestep
    t = random.randint(0, model.timesteps - 1)
    
    # Forward process: add noise
    xt, true_noise = model.forward_process(x0, t)
    
    # Predict noise
    predicted_noise = model.predict_noise(xt, t)
    
    # MSE loss
    loss = sum((pred - true)**2 for pred, true in zip(predicted_noise, true_noise))
    loss /= len(true_noise)
    
    return loss, t

# Example usage
if __name__ == "__main__":
    model = DDPMModel(data_dim=5, timesteps=50)
    
    # Training example
    clean_data = [1.0, 2.0, -1.0, 0.5, -0.5]
    loss, timestep = ddpm_train_step(model, clean_data)
    print(f"Training loss at timestep {timestep}: {loss:.4f}")
    
    # Generation
    print("\nDDPM Generation:")
    generated = ddpm_sample(model)
    print(f"Generated sample: {[round(x, 3) for x in generated]}")
    
    # Show forward process
    print("\nForward process (adding noise):")
    x = clean_data[:]
    for t in [0, 10, 25, 49]:
        xt, _ = model.forward_process(x, t)
        print(f"t={t}: {[round(x, 3) for x in xt]}")
    
    # Show reverse process
    print("\nReverse process (denoising):")
    xt = [gaussian_noise() for _ in range(model.data_dim)]
    print(f"Start: {[round(x, 3) for x in xt]}")
    
    for t in [49, 25, 10, 0]:
        xt = model.reverse_step(xt, t)
        print(f"t={t}: {[round(x, 3) for x in xt]}")