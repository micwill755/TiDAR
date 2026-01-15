import random
import math

def gaussian_noise(mean=0.0, std=1.0):
    """Generate Gaussian noise using Box-Muller transform"""
    u1 = random.random()
    u2 = random.random()
    z0 = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
    return mean + std * z0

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

class Encoder:
    """Compress high-dimensional data to latent space"""
    def __init__(self, input_dim=20, latent_dim=5):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        # Simple linear encoder
        self.weights = [[random.random() - 0.5 for _ in range(input_dim)] for _ in range(latent_dim)]
    
    def encode(self, x):
        """Encode to latent space"""
        latent = []
        for i in range(self.latent_dim):
            z_i = sum(x[j] * self.weights[i][j] for j in range(self.input_dim))
            latent.append(z_i)
        return latent

class Decoder:
    """Reconstruct from latent space to original space"""
    def __init__(self, latent_dim=5, output_dim=20):
        self.latent_dim = latent_dim
        self.output_dim = output_dim
        # Simple linear decoder
        self.weights = [[random.random() - 0.5 for _ in range(latent_dim)] for _ in range(output_dim)]
    
    def decode(self, z):
        """Decode from latent space"""
        output = []
        for i in range(self.output_dim):
            x_i = sum(z[j] * self.weights[i][j] for j in range(self.latent_dim))
            output.append(x_i)
        return output

class LatentDiffusionModel:
    """DDPM operating in latent space"""
    def __init__(self, latent_dim=5, timesteps=50):
        self.latent_dim = latent_dim
        self.timesteps = timesteps
        
        # Noise schedule
        self.betas = linear_beta_schedule(timesteps)
        self.alphas, self.alpha_bars = compute_alpha_schedule(self.betas)
        
        # UNet-like model for latent space (simplified)
        self.weights = [[random.random() - 0.5 for _ in range(latent_dim + 1)] for _ in range(latent_dim)]
    
    def forward_process(self, z0, t):
        """Add noise to latent representation"""
        alpha_bar_t = self.alpha_bars[t]
        noise = [gaussian_noise() for _ in range(self.latent_dim)]
        
        zt = []
        for i in range(self.latent_dim):
            zt_i = math.sqrt(alpha_bar_t) * z0[i] + math.sqrt(1 - alpha_bar_t) * noise[i]
            zt.append(zt_i)
        
        return zt, noise
    
    def predict_noise(self, zt, t):
        """Predict noise in latent space"""
        timestep_emb = math.sin(t * 0.1)
        input_vec = zt + [timestep_emb]
        
        predicted_noise = []
        for i in range(self.latent_dim):
            noise_i = sum(input_vec[j] * self.weights[i][j] for j in range(len(input_vec)))
            predicted_noise.append(noise_i)
        
        return predicted_noise
    
    def reverse_step(self, zt, t):
        """Single reverse step in latent space"""
        if t == 0:
            return zt
        
        predicted_noise = self.predict_noise(zt, t)
        
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bars[t]
        alpha_bar_t_prev = self.alpha_bars[t-1] if t > 0 else 1.0
        
        coeff1 = 1.0 / math.sqrt(alpha_t)
        coeff2 = (1 - alpha_t) / math.sqrt(1 - alpha_bar_t)
        
        beta_t = self.betas[t]
        posterior_var = beta_t * (1 - alpha_bar_t_prev) / (1 - alpha_bar_t)
        
        zt_prev = []
        for i in range(self.latent_dim):
            mean = coeff1 * (zt[i] - coeff2 * predicted_noise[i])
            if t > 1:
                noise = gaussian_noise(0, math.sqrt(posterior_var))
                zt_prev.append(mean + noise)
            else:
                zt_prev.append(mean)
        
        return zt_prev

class LatentDiffusionPipeline:
    """Complete latent diffusion pipeline"""
    def __init__(self, input_dim=20, latent_dim=5, timesteps=50):
        self.encoder = Encoder(input_dim, latent_dim)
        self.decoder = Decoder(latent_dim, input_dim)
        self.diffusion = LatentDiffusionModel(latent_dim, timesteps)
    
    def generate(self):
        """Generate sample using latent diffusion"""
        # Start from noise in latent space
        zt = [gaussian_noise() for _ in range(self.diffusion.latent_dim)]
        
        # Reverse diffusion in latent space
        for t in range(self.diffusion.timesteps - 1, -1, -1):
            zt = self.diffusion.reverse_step(zt, t)
        
        # Decode to original space
        generated = self.decoder.decode(zt)
        return generated
    
    def train_step(self, x0):
        """Training step for latent diffusion"""
        # Encode to latent space
        z0 = self.encoder.encode(x0)
        
        # Random timestep
        t = random.randint(0, self.diffusion.timesteps - 1)
        
        # Forward process in latent space
        zt, true_noise = self.diffusion.forward_process(z0, t)
        
        # Predict noise
        predicted_noise = self.diffusion.predict_noise(zt, t)
        
        # Loss in latent space
        loss = sum((pred - true)**2 for pred, true in zip(predicted_noise, true_noise))
        loss /= len(true_noise)
        
        return loss, t

# Example usage
if __name__ == "__main__":
    # Create pipeline
    pipeline = LatentDiffusionPipeline(input_dim=12, latent_dim=4, timesteps=30)
    
    # Training example
    high_dim_data = [random.random() - 0.5 for _ in range(12)]
    loss, timestep = pipeline.train_step(high_dim_data)
    print(f"Training loss at timestep {timestep}: {loss:.4f}")
    
    # Generation
    print("\nLatent Diffusion Generation:")
    generated = pipeline.generate()
    print(f"Generated sample: {[round(x, 3) for x in generated]}")
    
    # Show compression
    print(f"\nOriginal data dim: {len(high_dim_data)}")
    latent = pipeline.encoder.encode(high_dim_data)
    print(f"Latent dim: {len(latent)}")
    reconstructed = pipeline.decoder.decode(latent)
    print(f"Reconstructed dim: {len(reconstructed)}")
    
    print(f"\nOriginal: {[round(x, 3) for x in high_dim_data[:6]]}...")
    print(f"Latent: {[round(x, 3) for x in latent]}")
    print(f"Reconstructed: {[round(x, 3) for x in reconstructed[:6]]}...")
    
    # Show latent space diffusion
    print(f"\nLatent space diffusion:")
    z0 = pipeline.encoder.encode(high_dim_data)
    print(f"Clean latent: {[round(x, 3) for x in z0]}")
    
    # Add noise at different timesteps
    for t in [5, 15, 29]:
        zt, _ = pipeline.diffusion.forward_process(z0, t)
        print(f"Noisy latent t={t}: {[round(x, 3) for x in zt]}")
    
    print(f"\nComputational advantage:")
    print(f"Diffusion operates on {len(latent)}D latents instead of {len(high_dim_data)}D data")
    print(f"Reduction factor: {len(high_dim_data) / len(latent):.1f}x")