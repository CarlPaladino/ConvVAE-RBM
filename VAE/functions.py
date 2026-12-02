import torch
from torch import nn


def sample_latent(mean, log_variance):
    noise = torch.randn_like(mean)
    return mean + torch.exp(0.5 * log_variance) * noise


def reconstruction_loss(original, reconstruction):
    return nn.functional.mse_loss(reconstruction, original)


def kl_loss(mean, log_variance):
    latent_losses = 0.5 * (mean.square() + log_variance.exp() - 1 - log_variance)
    return latent_losses.sum(dim=1).mean()
