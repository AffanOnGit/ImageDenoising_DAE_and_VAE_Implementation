import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

def add_gaussian_noise(img_tensor, sigma):
    """
    Applies Gaussian noise to a PyTorch tensor image.
    img_tensor: Tensor of shape (C, H, W) normalized to [0,1].
    sigma: Noise standard deviation parameter (usually 10, 25, 50).
    """
    noise = torch.normal(0, sigma / 255.0, size=img_tensor.shape)
    noisy_img = img_tensor + noise
    noisy_img = torch.clamp(noisy_img, 0., 1.) # Keep in valid [0, 1] range
    return noisy_img

def add_salt_and_pepper_noise(img_tensor, prob):
    """
    Applies Salt-and-Pepper noise to a PyTorch tensor image.
    img_tensor: Tensor of shape (C, H, W) normalized to [0,1].
    prob: Probability of a pixel being salt or pepper (e.g., 0.05, 0.1, 0.2).
    """
    noisy_img = img_tensor.clone()
    
    # Generate a random mask of the same spatial shape
    rand = torch.rand(img_tensor.shape[1:]) # H, W
    
    # Salt (1)
    salt_mask = rand < (prob / 2.0)
    # Pepper (0)
    pepper_mask = (rand >= (prob / 2.0)) & (rand < prob)
    
    # Apply noise across all channels
    noisy_img[:, salt_mask] = 1.0
    noisy_img[:, pepper_mask] = 0.0
    
    return noisy_img

def calculate_metrics(clean_img, denoised_img):
    """
    Calculates MSE, PSNR, and SSIM between a clean and reconstructed image.
    Both inputs should be torch tensors of shape (C, H, W).
    """
    clean_np = clean_img.detach().cpu().numpy().transpose(1, 2, 0) # Convert to (H, W, C)
    denoised_np = denoised_img.detach().cpu().numpy().transpose(1, 2, 0)
    
    mse = np.mean((clean_np - denoised_np) ** 2)
    # PSNR
    psnr = compute_psnr(clean_np, denoised_np, data_range=1.0)
    
    # SSIM 
    # Determine window size based on image shape to avoid issues with small images
    win_size = min(7, clean_np.shape[0], clean_np.shape[1])
    if win_size % 2 == 0:
        win_size -= 1
        
    ssim = compute_ssim(clean_np, denoised_np, data_range=1.0, channel_axis=2, win_size=win_size)
    
    return mse, psnr, ssim

def vae_loss_function(recon_x, x, mu, logvar):
    """
    Combined loss calculation for VAE: BCE (Reconstruction) + KL Divergence.
    recon_x: reconstructed image
    x: original image
    mu: latent mean
    logvar: latent log variance
    """
    # Using BCE for reconstruction
    recon_loss = torch.nn.functional.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL divergence
    # KL = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss, kl_loss
