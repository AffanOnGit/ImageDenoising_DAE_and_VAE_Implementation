import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvDAE(nn.Module):
    """
    Convolutional Denoising Autoencoder for 256x256 RGB images.
    """
    def __init__(self, bottleneck_size=512):
        super(ConvDAE, self).__init__()
        
        # Encoder
        # Input: (B, 3, 256, 256)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # (32, 128, 128)
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # (64, 64, 64)
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # (128, 32, 32)
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # (256, 16, 16)
            
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # (512, 8, 8)
        )
        
        self.flatten_dim = 512 * 8 * 8
        self.bottleneck_encode = nn.Linear(self.flatten_dim, bottleneck_size)
        self.bottleneck_decode = nn.Linear(bottleneck_size, self.flatten_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2), # (256, 16, 16)
            nn.ReLU(),
            
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2), # (128, 32, 32)
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2), # (64, 64, 64)
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2), # (32, 128, 128)
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, 3, kernel_size=2, stride=2), # (3, 256, 256)
            nn.Sigmoid() # Images normalized to [0,1]
        )

    def forward(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        
        # Bottleneck passing
        code = self.bottleneck_encode(x)
        code = F.relu(code)  # use relu at bottleneck as well? Usually ok, or just linear. The prompt says "Use ReLU activations everywhere except final Sigmoid", so we'll wrap it.
        x = self.bottleneck_decode(code)
        x = F.relu(x)
        
        x = x.view(x.size(0), 512, 8, 8)
        x = self.decoder(x)
        return x


class VAE(nn.Module):
    """
    Variational Autoencoder for 28x28 Grayscale images (Fashion-MNIST).
    """
    def __init__(self, latent_dim=20):
        super(VAE, self).__init__()
        
        # Encoder architecture
        self.encoder_conv = nn.Sequential(
            # Input: (B, 1, 28, 28)
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1), # (32, 14, 14)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # (64, 7, 7)
            nn.ReLU()
        )
        
        self.flatten_dim = 64 * 7 * 7
        
        # Latent space parameters
        self.fc_mu = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_var = nn.Linear(self.flatten_dim, latent_dim)
        
        # Decoder architecture
        self.decoder_entry = nn.Linear(latent_dim, self.flatten_dim)
        
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), # (32, 14, 14)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1), # (1, 28, 28)
            nn.Sigmoid()
        )

    def encode(self, x):
        x = self.encoder_conv(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_var(x)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return z

    def decode(self, z):
        x = self.decoder_entry(z)
        x = F.relu(x)
        x = x.view(x.size(0), 64, 7, 7)
        x = self.decoder_conv(x)
        return x

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
