import numpy as np


# x - shape (B,N) where B is the batch size, N is number of features (794 when calculating visible probabilities, 10 labels + 784 pixels. OR size of hidden layer when calculating hidden probabilities)
def sigmoid(x):
    x = np.asarray(x, dtype=np.float32)
    result = np.empty_like(x)

    # take masks for nonnegative and negative values
    nonnegative_mask = np.greater_equal(x, 0.0)
    negative_mask = np.logical_not(nonnegative_mask)

    # compute sigmoid for nonnegative values
    nonnegative_values = x[nonnegative_mask]
    result[nonnegative_mask] = 1.0 / (1.0 + np.exp(-nonnegative_values))

    # compute sigmoid for negative values
    negative_values = x[negative_mask]
    exp_values = np.exp(negative_values)
    result[negative_mask] = exp_values / (1.0 + exp_values)

    return result


# x - shape (B,N) where B is the batch size, N is size of hidden layer since softplus is only done on hidden inputs
def softplus(x):
    nonnegative_term = np.maximum(0.0, x)
    logarithmic_term = np.log1p(np.exp(-np.abs(x)))

    return nonnegative_term + logarithmic_term


# probabilities - shape (B,N) where B is the batch size, N is number of features
# rng - numpy random generator
def sample_bernoulli(probabilities, rng):
    random_values = rng.uniform(size=probabilities.shape)
    activated_mask = np.less(random_values, probabilities)
    binary_states = activated_mask.astype(np.float32)

    return binary_states


# separate training data into minibatches
def iterate_minibatches(data, batch_size, rng, max_samples=None):
    indices = rng.permutation(len(data))[:max_samples]
    amount_samples = len(indices)

    for start_index in range(0, amount_samples, batch_size):
        end_index = start_index + batch_size
        batch_indices = indices[start_index:end_index]

        yield data[batch_indices]


# normalize data and intialize both train and test sets
def prepare_data():
    train = np.loadtxt("data/raw/emnist-digits-train.csv", delimiter=",", dtype=np.float32)
    test = np.loadtxt("data/raw/emnist-digits-test.csv", delimiter=",", dtype=np.float32)

    # normalize pixel values to [0,1]
    train_pixels = train[:, 1:] / 255.0
    test_pixels = test[:, 1:] / 255.0

    train_pixels = (train_pixels >= 0.5).astype(np.float32)
    test_pixels = (test_pixels >= 0.5).astype(np.float32)

    train_pixels = np.concatenate((np.eye(10, dtype=np.float32)[train[:, 0].astype(int)], train_pixels), axis=1)
    test_pixels = np.concatenate((np.eye(10, dtype=np.float32)[test[:, 0].astype(int)], test_pixels), axis=1)

    return train_pixels, test_pixels
