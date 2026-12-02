from torch import nn


class Encoder(nn.Module):
    def __init__(self, image_shape, filter_counts, latent_size, kernel_size, stride, padding):
        super().__init__()
        self.image_shape = tuple(image_shape)
        channels, height, width = self.image_shape

        filter_counts = tuple(filter_counts)
        self.latent_size = latent_size

        self.convolutional_layers = nn.ModuleList()

        for filter_count in filter_counts:
            layer = nn.Conv2d(channels, filter_count, kernel_size, stride, padding)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            self.convolutional_layers.append(layer)
            height = (height + 2 * padding - kernel_size) // stride + 1
            width = (width + 2 * padding - kernel_size) // stride + 1
            channels = filter_count

        self.feature_shape = (channels, height, width)
        feature_count = channels * height * width
        self.mean = nn.Linear(feature_count, latent_size)
        self.log_variance = nn.Linear(feature_count, latent_size)
        for layer in (self.mean, self.log_variance):
            nn.init.normal_(layer.weight, std=feature_count**-0.5)
            nn.init.zeros_(layer.bias)

    def forward(self, inputs):
        current = inputs
        for layer in self.convolutional_layers:
            current = nn.functional.relu(layer(current))

        features = current.flatten(start_dim=1)
        return self.mean(features), self.log_variance(features)
