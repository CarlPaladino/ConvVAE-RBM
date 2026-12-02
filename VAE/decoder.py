from torch import nn


class Decoder(nn.Module):
    def __init__(self, image_shape, filter_counts, latent_size, kernel_size, stride, padding):
        super().__init__()
        self.image_shape = tuple(image_shape)
        channels, height, width = self.image_shape
        self.latent_size = latent_size
        feature_shapes = [self.image_shape]

        for filter_count in filter_counts:
            height = (height + 2 * padding - kernel_size) // stride + 1
            width = (width + 2 * padding - kernel_size) // stride + 1
            channels = filter_count
            feature_shapes.append((channels, height, width))

        self.feature_shape = (channels, height, width)
        feature_count = channels * height * width
        self.dense = nn.Linear(latent_size, feature_count)
        nn.init.normal_(self.dense.weight, std=latent_size**-0.5)
        nn.init.zeros_(self.dense.bias)
        self.convolutional_layers = nn.ModuleList()
        self.output_shapes = list(reversed(feature_shapes[:-1]))
        self.upsample_scale = stride

        for output_shape in self.output_shapes:
            filter_count = output_shape[0]
            layer = nn.Conv2d(channels, filter_count, kernel_size, 1, kernel_size // 2)
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
            self.convolutional_layers.append(layer)
            channels = filter_count

    def forward(self, latent):
        current = nn.functional.relu(self.dense(latent)).unflatten(1, self.feature_shape)

        for index, layer in enumerate(self.convolutional_layers):
            current = nn.functional.interpolate(current, scale_factor=self.upsample_scale, mode="nearest")
            current = layer(current)
            output_size = self.output_shapes[index][1:]
            if current.shape[-2:] != output_size:
                current = nn.functional.interpolate(current, size=output_size, mode="nearest")
            if index < len(self.convolutional_layers) - 1:
                current = nn.functional.relu(current)

        return current
