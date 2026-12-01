import numpy as np

# 784 pixel units (28x28 images), plus 10 one-hot label units.
# 1 bias per visible unit, and hidden unit respectively
# V - (B, 794): 10 one-hot class labels followed by 784 image pixels.
# H - (B, H) where B is the batch size and H is the number of hidden units
# W - (visible units amount, hidden units amount)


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


class RBM:
    def __init__(self, visible_units, hidden_units, rng, class_names, weight_scale=0.01):
        self.class_names = list(class_names)
        self.label_units = len(self.class_names)
        self.pixel_units = visible_units - self.label_units
        self.visible_units = visible_units
        self.hidden_units = hidden_units
        self.rng = rng
        self.visible_bias = np.zeros(visible_units, dtype=np.float32)
        self.hidden_bias = np.zeros(hidden_units, dtype=np.float32)
        self.weights = rng.normal(scale=weight_scale, size=(visible_units, hidden_units)).astype(np.float32)
        self.gibbs_chain = None

    # conditional probabilities P(h | v)
    # V - shape (B, visible units size) where B is batch size
    def hidden_probabilities(self, V):
        return sigmoid(np.dot(V, self.weights) + self.hidden_bias)

    # conditional probabilities P(v | h)
    # H - shape (B, hidden units size) where B is batch size
    def visible_probabilities(self, H):
        visible_logits = np.dot(H, self.weights.T) + self.visible_bias
        visible_probabilities = sigmoid(visible_logits)
        label_logits = visible_logits[:, 0 : self.label_units]

        # label scores difference after subtracting max score
        shifted_label_logits = label_logits - label_logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(shifted_label_logits)
        visible_probabilities[:, 0 : self.label_units] = exp_logits / exp_logits.sum(axis=1, keepdims=True)

        return visible_probabilities

    # binary sampling
    # V - shape (B, visible units size) where B is batch size
    def sample_hidden(self, V):
        probabilities = self.hidden_probabilities(V)

        return sample_bernoulli(probabilities, self.rng)

    # sample visible units given hidden units
    # H - shape (B, hidden units size) where B is batch size
    def sample_visible(self, H):
        visible_probabilities = self.visible_probabilities(H)
        visible_states = sample_bernoulli(visible_probabilities, self.rng)
        label_probabilities = visible_probabilities[:, 0 : self.label_units]
        cumulative_probabilities = np.cumsum(label_probabilities, axis=1)

        # get the selected class based on cumulative probabilities
        amount_samples = H.shape[0]
        random_values = self.rng.random((amount_samples, 1))
        indices = np.greater(random_values, cumulative_probabilities)
        selected_indices = np.sum(indices, axis=1)
        selected_indices = np.minimum(selected_indices, self.label_units - 1)

        # convert selected indices to one-hot encoded labels
        sampled_labels = np.eye(self.label_units, dtype=np.float32)[selected_indices]
        visible_states[:, 0 : self.label_units] = sampled_labels

        return visible_states

    # V - shape (B, visible units size) where B is batch size
    def free_energy(self, V):
        # calculate visible entry's contribution to free energy
        visible_term = np.sum(V * self.visible_bias, axis=1)
        hidden_logits = np.dot(V, self.weights) + self.hidden_bias

        # combine hidden contributions to free energy
        hidden_term = np.sum(softplus(hidden_logits), axis=1)
        return -visible_term - hidden_term

    # perform one Gibbs step from visible layer to hidden layer, and back to visible layer
    # V - shape (B, visible units size) where B is batch size
    def gibbs_step(self, V):
        H = self.sample_hidden(V)
        return self.sample_visible(H)

    # initial_visible - shape (B, visible units size) where B is batch size
    def run_gibbs_chain(self, initial_visible, steps, fixed_labels=None):
        visible_states = initial_visible.copy()

        # set requested labels if set
        if fixed_labels is not None:
            visible_states[:, 0 : self.label_units] = fixed_labels

        # keep iterating gibbs sampling hidden states then visible states
        for step_index in range(steps):
            visible_states = self.gibbs_step(visible_states)

            # enforce fixed labels after each Gibbs step if provided
            if fixed_labels is not None:
                visible_states[:, 0 : self.label_units] = fixed_labels

        return visible_states

    def train_batch(self, V_data, learning_rate, cd_steps):
        batch_size = V_data.shape[0]

        # positive phase: sample binary hidden states for real data
        hidden_states_data = self.sample_hidden(V_data)

        # negative phase: initialize persistent chain
        if self.gibbs_chain is None:
            self.gibbs_chain = V_data.copy()
        # continue from previous negative-phase state
        self.gibbs_chain = self.run_gibbs_chain(self.gibbs_chain, cd_steps)
        model_visible_states = self.gibbs_chain
        model_hidden_probabilities = self.hidden_probabilities(model_visible_states)

        data_free_energy = np.mean(self.free_energy(V_data))
        model_free_energy = np.mean(self.free_energy(model_visible_states))
        loss = data_free_energy - model_free_energy

        # calculate average visible to hidden associations
        gradient_weights = (model_visible_states.T @ model_hidden_probabilities) / len(model_visible_states) - (V_data.T @ hidden_states_data) / batch_size
        gradient_visible_bias = np.mean(model_visible_states, axis=0) - np.mean(V_data, axis=0)
        gradient_hidden_bias = np.mean(model_hidden_probabilities, axis=0) - np.mean(hidden_states_data, axis=0)

        # update parameters using gradients
        self.weights -= learning_rate * gradient_weights
        self.visible_bias -= learning_rate * gradient_visible_bias
        self.hidden_bias -= learning_rate * gradient_hidden_bias

        return {"loss": float(loss), "data_free_energy": float(data_free_energy), "model_free_energy": float(model_free_energy), "batch_size": batch_size}

    # take existing image(s) since V shape is (B, visible_units + label_units) and label and map to hidden probabilities, then reconstruct visible units
    def reconstruct(self, V):
        hidden_probabilities = self.hidden_probabilities(V)
        return self.visible_probabilities(hidden_probabilities)

    # return the noisy input and its one-pass reconstruction probabilities.
    def reconstruct_noisy(self, V, noise_level=0.1, rng=None):
        rng = self.rng if rng is None else rng
        noisy_visible = V.copy()
        noisy_pixels = noisy_visible[:, self.label_units :]
        flipped_pixels = rng.random(noisy_pixels.shape) < noise_level
        noisy_pixels[flipped_pixels] = 1.0 - noisy_pixels[flipped_pixels]
        return noisy_visible, self.reconstruct(noisy_visible)

    # copy the latest training particles to start generation.
    def initial_generation_states(self, number_samples):
        indices = self.rng.choice(len(self.gibbs_chain), size=number_samples, replace=number_samples > len(self.gibbs_chain))
        return self.gibbs_chain[indices].copy()

    def generate(self, number_samples, steps, class_name=None):
        fixed_labels = None

        # if class_name is specified, prepare fixed labels for clamping during Gibbs sampling
        if class_name is not None:
            fixed_labels = np.zeros((number_samples, self.label_units), dtype=np.float32)
            fixed_labels[:, self.class_names.index(class_name)] = 1

        initial_visible = self.initial_generation_states(number_samples)
        visible_states = self.run_gibbs_chain(initial_visible, steps - 1, fixed_labels=fixed_labels)

        return self.visible_probabilities(self.sample_hidden(visible_states))[:, self.label_units :]
