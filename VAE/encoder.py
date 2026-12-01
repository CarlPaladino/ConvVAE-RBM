import functions
from layers import ConvolutionalLayer


class Encoder:
    def __init__(self, image_shape, filter_counts, latent_size, rng, kernel_size, stride, padding):
        self.image_shape = tuple(image_shape)
        channels, height, width = self.image_shape

        filter_counts = tuple(filter_counts)
        self.latent_size = latent_size

        self.convolutional_layers = []

        for filter_count in filter_counts:
            layer = ConvolutionalLayer(channels, filter_count, kernel_size, stride, padding, rng)
            self.convolutional_layers.append(layer)
            height = layer.convolution_output_size(height, kernel_size, stride, padding)
            width = layer.convolution_output_size(width, kernel_size, stride, padding)
            channels = filter_count

        self.feature_shape = (channels, height, width)
        feature_count = channels * height * width
        self.mean_weights, self.mean_biases = functions.initialize_dense(feature_count, latent_size, rng)
        self.log_variance_weights, self.log_variance_biases = functions.initialize_dense(feature_count, latent_size, rng)

        self.features = None
        self.mean_weight_gradients = None
        self.mean_bias_gradients = None
        self.log_variance_weight_gradients = None
        self.log_variance_bias_gradients = None

    def encode(self, inputs):
        if inputs.shape != self.image_shape:
            raise ValueError(f"Expected image shape {self.image_shape}, got {inputs.shape}")
        current = inputs
        for layer in self.convolutional_layers:
            layer.feature_maps = layer.convolve(current)
            current = functions.activate_feature_maps(layer.feature_maps)

        self.features = functions.flatten(current)
        mean = functions.dense(self.features, self.mean_weights, self.mean_biases)
        log_variance = functions.dense(self.features, self.log_variance_weights, self.log_variance_biases)
        return mean, log_variance

    def encode_backward(self, mean_gradients, log_variance_gradients):
        mean_feature_gradients, self.mean_weight_gradients, self.mean_bias_gradients = functions.dense_backward(self.features, self.mean_weights, mean_gradients)
        variance_feature_gradients, self.log_variance_weight_gradients, self.log_variance_bias_gradients = functions.dense_backward(self.features, self.log_variance_weights, log_variance_gradients)
        current_gradients = functions.unflatten(mean_feature_gradients + variance_feature_gradients, *self.feature_shape)

        for layer in reversed(self.convolutional_layers):
            convolution_gradients = functions.activate_feature_maps_backward(layer.feature_maps, current_gradients)
            current_gradients = layer.backward(convolution_gradients)
        return current_gradients

    def update_encoder(self, learning_rate):
        functions.update_parameter(self.mean_weights, self.mean_weight_gradients, learning_rate)
        functions.update_parameter(self.mean_biases, self.mean_bias_gradients, learning_rate)
        functions.update_parameter(self.log_variance_weights, self.log_variance_weight_gradients, learning_rate)
        functions.update_parameter(self.log_variance_biases, self.log_variance_bias_gradients, learning_rate)
        for layer in self.convolutional_layers:
            layer.update(learning_rate)
