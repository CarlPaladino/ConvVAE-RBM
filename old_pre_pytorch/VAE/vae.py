import functions
import numpy as np
from decoder import Decoder
from encoder import Encoder


class VAE:
    def __init__(self, image_shape=(1, 28, 28), filter_counts=(16, 32), latent_size=8, rng=None, kernel_size=3, stride=2, padding=1):
        self.rng = np.random.default_rng() if rng is None else rng
        self.encoder = Encoder(image_shape, filter_counts, latent_size, self.rng, kernel_size, stride, padding)
        self.decoder = Decoder(image_shape, filter_counts, latent_size, self.rng, kernel_size, stride, padding)

    def encode(self, inputs):
        return self.encoder.encode(inputs)

    def decode(self, latent):
        return self.decoder.decode(latent)

    def reconstruct(self, inputs):
        mean, _ = self.encode(inputs)
        reconstruction = self.decode(mean)
        return reconstruction

    def generate(self, count):
        latent_vectors = self.rng.normal(0.0, 1.0, (count, self.encoder.latent_size))
        return np.array([self.decode(latent) for latent in latent_vectors])

    def train_step(self, inputs, learning_rate, beta=1.0):
        mean, log_variance = self.encoder.encode(inputs)
        latent, noise = functions.sample_latent(mean, log_variance, self.rng)
        reconstruction = self.decoder.decode(latent)
        pixel_loss = functions.reconstruction_loss(inputs, reconstruction)
        latent_loss = functions.kl_loss(mean, log_variance)

        reconstruction_gradients = functions.reconstruction_loss_backward(inputs, reconstruction)
        latent_gradients = self.decoder.decode_backward(reconstruction_gradients)
        mean_gradients, log_variance_gradients = functions.sample_latent_backward(log_variance, noise, latent_gradients)
        kl_mean_gradients, kl_log_variance_gradients = functions.kl_loss_backward(mean, log_variance)
        self.encoder.encode_backward(mean_gradients + beta * kl_mean_gradients, log_variance_gradients + beta * kl_log_variance_gradients)

        self.encoder.update_encoder(learning_rate)
        self.decoder.update_decoder(learning_rate)

        return pixel_loss + beta * latent_loss, pixel_loss, latent_loss
