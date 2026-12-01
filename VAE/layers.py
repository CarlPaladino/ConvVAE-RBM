import functions
import numpy as np


class ConvolutionalLayer:
    def __init__(self, input_channels, filter_count, kernel_size, stride, padding, rng):
        self.kernels, self.biases = self.initialize_convolution(input_channels, filter_count, kernel_size, rng)
        self.stride = stride
        self.padding = padding
        self.inputs = None
        self.kernel_gradients = None
        self.bias_gradients = None

    @staticmethod
    def convolution_output_size(input_size, kernel_size, stride=1, padding=0):
        output_size = (input_size + 2 * padding - kernel_size) // stride + 1
        return output_size

    @staticmethod
    def initialize_convolution(input_channels, filter_count, kernel_size, rng):
        scale = np.sqrt(2.0 / (input_channels * kernel_size * kernel_size))
        kernels = rng.normal(0.0, scale, (filter_count, input_channels, kernel_size, kernel_size))
        return kernels, np.zeros(filter_count)

    @staticmethod
    def convolve_image(image, kernel, bias=0.0, stride=1, padding=0):
        height, width = image.shape
        kernel_height, kernel_width = kernel.shape
        output_height = ConvolutionalLayer.convolution_output_size(height, kernel_height, stride, padding)
        output_width = ConvolutionalLayer.convolution_output_size(width, kernel_width, stride, padding)
        padded_image = np.pad(image, ((padding, padding), (padding, padding)))
        output = np.zeros((output_height, output_width), dtype=float)

        for kernel_row in range(kernel_height):
            for kernel_column in range(kernel_width):
                pixels = padded_image[kernel_row : kernel_row + output_height * stride : stride, kernel_column : kernel_column + output_width * stride : stride]
                output += pixels * kernel[kernel_row, kernel_column]
        return output + bias

    def convolve(self, inputs):
        self.inputs = inputs
        channels, height, width = inputs.shape
        filter_count, _, kernel_height, kernel_width = self.kernels.shape
        output_height = self.convolution_output_size(height, kernel_height, self.stride, self.padding)
        output_width = self.convolution_output_size(width, kernel_width, self.stride, self.padding)
        output = np.zeros((filter_count, output_height, output_width), dtype=float)

        for filter_index in range(filter_count):
            for channel in range(channels):
                output[filter_index] += self.convolve_image(inputs[channel], self.kernels[filter_index, channel], stride=self.stride, padding=self.padding)
            output[filter_index] += self.biases[filter_index]
        return output

    def backward(self, output_gradients):
        inputs = self.inputs
        padded_inputs = np.pad(inputs, ((0, 0), (self.padding, self.padding), (self.padding, self.padding)))
        padded_gradients = np.zeros_like(padded_inputs, dtype=float)
        kernel_gradients = np.zeros_like(self.kernels)
        output_height, output_width = output_gradients.shape[1:]

        for filter_index in range(self.kernels.shape[0]):
            for channel in range(self.kernels.shape[1]):
                for kernel_row in range(self.kernels.shape[2]):
                    for kernel_column in range(self.kernels.shape[3]):
                        rows = slice(kernel_row, kernel_row + output_height * self.stride, self.stride)
                        columns = slice(kernel_column, kernel_column + output_width * self.stride, self.stride)
                        pixels = padded_inputs[channel, rows, columns]
                        kernel_gradients[filter_index, channel, kernel_row, kernel_column] = np.sum(pixels * output_gradients[filter_index])
                        padded_gradients[channel, rows, columns] += self.kernels[filter_index, channel, kernel_row, kernel_column] * output_gradients[filter_index]

        height, width = inputs.shape[1:]
        input_gradients = padded_gradients[:, self.padding : self.padding + height, self.padding : self.padding + width]
        self.kernel_gradients = kernel_gradients
        self.bias_gradients = np.sum(output_gradients, axis=(1, 2))
        return input_gradients

    def update(self, learning_rate):
        functions.update_parameter(self.kernels, self.kernel_gradients, learning_rate)
        functions.update_parameter(self.biases, self.bias_gradients, learning_rate)
