import torch
from torch import nn

from VAE import functions
from VAE.decoder import Decoder
from VAE.encoder import Encoder


class VAE(nn.Module):
    def __init__(self, image_shape=(1, 28, 28), filter_counts=(16, 32), latent_size=8, kernel_size=3, stride=2, padding=1):
        super().__init__()
        self.config = {"image_shape": tuple(image_shape), "filter_counts": tuple(filter_counts), "latent_size": latent_size, "kernel_size": kernel_size, "stride": stride, "padding": padding}
        self.encoder = Encoder(**self.config)
        self.decoder = Decoder(**self.config)

    def encode(self, inputs):
        return self.encoder(inputs)

    def decode(self, latent):
        return torch.sigmoid(self.decoder(latent))

    def forward(self, inputs):
        mean, log_variance = self.encode(inputs)
        latent = functions.sample_latent(mean, log_variance)
        reconstruction = self.decode(latent)
        return reconstruction, mean, log_variance

    @torch.no_grad()
    def reconstruct(self, inputs):
        mean, _ = self.encode(inputs)
        return self.decode(mean)

    @torch.no_grad()
    def generate(self, count):
        parameter = next(self.parameters())
        latent = torch.randn(count, self.encoder.latent_size, device=parameter.device, dtype=parameter.dtype)
        return self.decode(latent)

    def train_step(self, inputs, optimizer, beta=1.0):
        self.train()
        optimizer.zero_grad(set_to_none=True)
        reconstruction, mean, log_variance = self(inputs)
        pixel_loss = functions.reconstruction_loss(inputs, reconstruction)
        latent_loss = functions.kl_loss(mean, log_variance)
        loss = inputs[0].numel() * pixel_loss + beta * latent_loss
        loss.backward()
        optimizer.step()
        return loss.detach(), pixel_loss.detach(), latent_loss.detach()
