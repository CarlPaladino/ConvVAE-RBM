import torch
from torch import nn


class RBM(nn.Module):
    def __init__(self, visible_units, hidden_units, class_names, weight_scale=0.01):
        super().__init__()

        self.weights = nn.Parameter(torch.randn(visible_units, hidden_units) * weight_scale)
        self.visible_bias = nn.Parameter(torch.zeros(visible_units))
        self.hidden_bias = nn.Parameter(torch.zeros(hidden_units))

        self.class_names = list(class_names)
        self.label_units = len(self.class_names)
        self.pixel_units = visible_units - self.label_units
        self.visible_units = visible_units
        self.hidden_units = hidden_units

        self.register_buffer("gibbs_chain", None)

    # conditional probabilities P(h | v)
    # V - shape (B, visible units size) where B is batch size
    def hidden_probabilities(self, V):
        return torch.sigmoid(V @ self.weights + self.hidden_bias)

    # conditional probabilities P(v | h)
    # H - shape (B, hidden units size) where B is batch size
    def visible_probabilities(self, H):
        logits = H @ self.weights.T + self.visible_bias
        labels = torch.softmax(logits[:, : self.label_units], dim=1)
        pixels = torch.sigmoid(logits[:, self.label_units :])
        return torch.cat([labels, pixels], dim=1)

    # binary sampling
    # V - shape (B, visible units size) where B is batch size
    def sample_hidden(self, V):
        probabilities = self.hidden_probabilities(V)

        return torch.bernoulli(probabilities)

    # sample visible units given hidden units
    # H - shape (B, hidden units size) where B is batch size
    def sample_visible(self, H):
        probabilities = self.visible_probabilities(H)
        label_indices = torch.multinomial(probabilities[:, : self.label_units], num_samples=1).squeeze(1)
        labels = torch.nn.functional.one_hot(label_indices, num_classes=self.label_units).to(dtype=probabilities.dtype)
        pixels = torch.bernoulli(probabilities[:, self.label_units :])
        return torch.cat([labels, pixels], dim=1)

    # V - shape (B, visible units size) where B is batch size
    def free_energy(self, V):
        # calculate visible entry's contribution to free energy
        visible_term = torch.sum(V * self.visible_bias, dim=1)
        hidden_logits = V @ self.weights + self.hidden_bias

        # combine hidden contributions to free energy
        hidden_term = nn.functional.softplus(hidden_logits).sum(dim=1)
        return -visible_term - hidden_term

    # perform one Gibbs step from visible layer to hidden layer, and back to visible layer
    # V - shape (B, visible units size) where B is batch size
    def gibbs_step(self, V):
        H = self.sample_hidden(V)
        return self.sample_visible(H)

    # initial_visible - shape (B, visible units size) where B is batch size
    @torch.no_grad()
    def run_gibbs_chain(self, initial_visible, steps, fixed_labels=None):
        visible_states = initial_visible.clone()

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

    @torch.no_grad()
    def train_batch(self, V_data, learning_rate, cd_steps, return_tensors=False):
        batch_size = V_data.shape[0]

        # positive phase: sample binary hidden states for real data
        hidden_states_data = self.sample_hidden(V_data)

        # negative phase: initialize persistent chain
        if self.gibbs_chain is None:
            self.gibbs_chain = V_data.clone()
        # continue from previous negative-phase state
        self.gibbs_chain = self.run_gibbs_chain(self.gibbs_chain, cd_steps)
        model_visible_states = self.gibbs_chain
        model_hidden_probabilities = self.hidden_probabilities(model_visible_states)

        data_free_energy = torch.mean(self.free_energy(V_data))
        model_free_energy = torch.mean(self.free_energy(model_visible_states))
        loss = data_free_energy - model_free_energy

        # calculate average visible to hidden associations
        gradient_weights = (model_visible_states.T @ model_hidden_probabilities) / len(model_visible_states) - (V_data.T @ hidden_states_data) / batch_size
        gradient_visible_bias = torch.mean(model_visible_states, dim=0) - torch.mean(V_data, dim=0)
        gradient_hidden_bias = torch.mean(model_hidden_probabilities, dim=0) - torch.mean(hidden_states_data, dim=0)

        # update parameters using gradients
        self.weights -= learning_rate * gradient_weights
        self.visible_bias -= learning_rate * gradient_visible_bias
        self.hidden_bias -= learning_rate * gradient_hidden_bias

        metrics = {"loss": loss, "data_free_energy": data_free_energy, "model_free_energy": model_free_energy}
        # Keep metrics on the GPU during training to avoid synchronizing every batch.
        if not return_tensors:
            metrics = {name: value.item() for name, value in metrics.items()}
        return {**metrics, "batch_size": batch_size}

    # take existing image(s) since V shape is (B, visible_units + label_units) and label and map to hidden probabilities, then reconstruct visible units
    def reconstruct(self, V):
        hidden_probabilities = self.hidden_probabilities(V)
        return self.visible_probabilities(hidden_probabilities)

    # return the noisy input and its one-pass reconstruction probabilities.
    @torch.no_grad()
    def reconstruct_noisy(self, V, noise_level=0.1):
        noisy_visible = V.clone()
        noisy_pixels = noisy_visible[:, self.label_units :]
        flipped_pixels = torch.rand_like(noisy_pixels) < noise_level
        noisy_pixels[flipped_pixels] = 1.0 - noisy_pixels[flipped_pixels]
        return noisy_visible, self.reconstruct(noisy_visible)

    # copy the latest training particles to start generation.
    def initial_generation_states(self, number_samples):
        chain_size = len(self.gibbs_chain)
        device = self.gibbs_chain.device

        if number_samples > chain_size:
            indices = torch.randint(chain_size, (number_samples,), device=device)
        else:
            indices = torch.randperm(chain_size, device=device)[:number_samples]

        return self.gibbs_chain[indices].clone()

    @torch.no_grad()
    def generate(self, number_samples, steps, class_name=None):
        fixed_labels = None

        # if class_name is specified, prepare fixed labels for clamping during Gibbs sampling
        if class_name is not None:
            fixed_labels = self.weights.new_zeros((number_samples, self.label_units))
            fixed_labels[:, self.class_names.index(class_name)] = 1

        initial_visible = self.initial_generation_states(number_samples)
        visible_states = self.run_gibbs_chain(initial_visible, steps - 1, fixed_labels=fixed_labels)

        return self.visible_probabilities(self.sample_hidden(visible_states))[:, self.label_units :]
