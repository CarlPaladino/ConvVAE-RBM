import functions
from layers import ConvolutionalLayer


class Decoder:
    def __init__(self, image_shape, filter_counts, latent_size, rng, kernel_size, stride, padding):
        self.image_shape = tuple(image_shape)
        channels, height, width = self.image_shape

        filter_counts = tuple(filter_counts)
        self.latent_size = latent_size

        feature_shapes = [self.image_shape]

        for filter_count in filter_counts:
            height = ConvolutionalLayer.convolution_output_size(height, kernel_size, stride, padding)
            width = ConvolutionalLayer.convolution_output_size(width, kernel_size, stride, padding)
            channels = filter_count
            feature_shapes.append((channels, height, width))

        self.feature_shape = (channels, height, width)
        feature_count = channels * height * width
        self.weights, self.biases = functions.initialize_dense(latent_size, feature_count, rng)
        self.convolutional_layers = []
        self.output_shapes = []
        self.upsample_scale = stride

        for output_shape in reversed(feature_shapes[:-1]):
            filter_count = output_shape[0]
            layer = ConvolutionalLayer(channels, filter_count, kernel_size, 1, kernel_size // 2, rng)
            self.convolutional_layers.append(layer)
            self.output_shapes.append(output_shape)
            channels = filter_count

        self.latent = None
        self.initial_maps = None
        self.reconstruction = None
        self.weight_gradients = None
        self.bias_gradients = None

    def decode(self, latent):
        if latent.shape != (self.latent_size,):
            raise ValueError(f"Expected latent shape {(self.latent_size,)}, got {latent.shape}")
        self.latent = latent
        values = functions.dense(latent, self.weights, self.biases)
        self.initial_maps = functions.unflatten(values, *self.feature_shape)
        current = functions.activate_feature_maps(self.initial_maps)

        for index, layer in enumerate(self.convolutional_layers):
            enlarged_maps = functions.upsample(current, self.upsample_scale)
            convolution_maps = layer.convolve(enlarged_maps)
            layer.convolution_shape = convolution_maps.shape
            _, height, width = self.output_shapes[index]
            layer.feature_maps = functions.resize_feature_maps(convolution_maps, height, width)
            if index == len(self.convolutional_layers) - 1:
                current = functions.sigmoid(layer.feature_maps)
            else:
                current = functions.activate_feature_maps(layer.feature_maps)

        self.reconstruction = current
        return current

    def decode_backward(self, reconstruction_gradients):
        current_gradients = reconstruction_gradients
        for index in range(len(self.convolutional_layers) - 1, -1, -1):
            layer = self.convolutional_layers[index]
            if index == len(self.convolutional_layers) - 1:
                feature_gradients = functions.sigmoid_backward(self.reconstruction, current_gradients)
            else:
                feature_gradients = functions.activate_feature_maps_backward(layer.feature_maps, current_gradients)
            convolution_gradients = functions.resize_feature_maps_backward(feature_gradients, layer.convolution_shape)
            enlarged_gradients = layer.backward(convolution_gradients)
            current_gradients = functions.upsample_backward(enlarged_gradients, self.upsample_scale)

        initial_gradients = functions.activate_feature_maps_backward(self.initial_maps, current_gradients)
        latent_gradients, self.weight_gradients, self.bias_gradients = functions.dense_backward(self.latent, self.weights, functions.flatten(initial_gradients))
        return latent_gradients

    def update_decoder(self, learning_rate):
        functions.update_parameter(self.weights, self.weight_gradients, learning_rate)
        functions.update_parameter(self.biases, self.bias_gradients, learning_rate)
        for layer in self.convolutional_layers:
            layer.update(learning_rate)
