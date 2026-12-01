import numpy as np


def initialize_dense(input_count, neuron_count, rng):
    weights = rng.normal(0.0, np.sqrt(1.0 / input_count), (input_count, neuron_count))
    return weights, np.zeros(neuron_count)


def dense(inputs, weights, biases):
    return inputs @ weights + biases


def dense_backward(inputs, weights, output_gradients):
    return output_gradients @ weights.T, np.outer(inputs, output_gradients), output_gradients.copy()


def flatten(feature_maps):
    return feature_maps.reshape(-1).copy()


def unflatten(values, channels, height, width):
    return values.reshape(channels, height, width).copy()


def activate_feature_maps(feature_maps):
    return np.maximum(feature_maps, 0)


def activate_feature_maps_backward(inputs, output_gradients):
    return np.where(inputs > 0, output_gradients, 0.0)


def sigmoid(inputs):
    exponential = np.exp(-np.abs(inputs))
    return np.where(inputs >= 0, 1.0 / (1.0 + exponential), exponential / (1.0 + exponential))


def sigmoid_backward(sigmoid_output, output_gradients):
    return output_gradients * sigmoid_output * (1.0 - sigmoid_output)


def upsample(feature_maps, scale=2):
    return np.repeat(np.repeat(feature_maps, scale, axis=1), scale, axis=2)


def upsample_backward(output_gradients, scale=2):
    channels, output_height, output_width = output_gradients.shape
    blocks = output_gradients.reshape(channels, output_height // scale, scale, output_width // scale, scale)
    return np.sum(blocks, axis=(2, 4))


def resize_feature_maps(feature_maps, height, width):
    rows = np.arange(height) * feature_maps.shape[1] // height
    columns = np.arange(width) * feature_maps.shape[2] // width
    return feature_maps[:, rows[:, None], columns[None, :]]


def resize_feature_maps_backward(output_gradients, input_shape):
    channels, height, width = input_shape
    rows = np.arange(output_gradients.shape[1]) * height // output_gradients.shape[1]
    columns = np.arange(output_gradients.shape[2]) * width // output_gradients.shape[2]
    input_gradients = np.zeros(input_shape, dtype=float)
    np.add.at(input_gradients, (np.arange(channels)[:, None, None], rows[None, :, None], columns[None, None, :]), output_gradients)
    return input_gradients


def sample_latent(mean, log_variance, rng):
    noise = rng.normal(0.0, 1.0, size=mean.shape)
    return mean + np.exp(0.5 * log_variance) * noise, noise


def sample_latent_backward(log_variance, noise, latent_gradients):
    return latent_gradients.copy(), latent_gradients * noise * 0.5 * np.exp(0.5 * log_variance)


def reconstruction_loss(original, reconstruction):
    difference = reconstruction - original
    return 0.5 * np.sum(difference * difference)


def reconstruction_loss_backward(original, reconstruction):
    return reconstruction - original


def kl_loss(mean, log_variance):
    return 0.5 * np.sum(mean * mean + np.exp(log_variance) - 1.0 - log_variance)


def kl_loss_backward(mean, log_variance):
    return mean.copy(), 0.5 * (np.exp(log_variance) - 1.0)


def update_parameter(parameter, gradients, learning_rate):
    np.subtract(parameter, learning_rate * gradients, out=parameter)
