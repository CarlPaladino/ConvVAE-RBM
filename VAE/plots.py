from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


@torch.no_grad()
def save_reconstructions(path, inputs, encoder, decoder, epoch, sample_count=5):
    sample_count = min(sample_count, len(inputs))
    _, height, width = inputs[0].shape
    parameter = next(encoder.parameters())
    originals = torch.as_tensor(inputs[:sample_count]).to(device=parameter.device, dtype=parameter.dtype)
    means, _ = encoder(originals)
    reconstructions = torch.sigmoid(decoder(means)).cpu()
    originals = originals.cpu()
    scale = 5
    left_margin = 190
    cell_width = width * scale + 20
    cell_height = height * scale + 40
    canvas_width = left_margin + sample_count * cell_width
    canvas_height = 70 + 2 * cell_height

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        file.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_width}" height="{canvas_height}">\n')
        file.write('<rect width="100%" height="100%" fill="white"/>\n')
        file.write(f'<text x="20" y="25" font-family="sans-serif" font-size="18">Epoch {epoch}: training-image reconstructions</text>\n')
        file.write('<text x="20" y="95" font-family="sans-serif" font-size="16">Original</text>\n')
        file.write(f'<text x="20" y="{95 + cell_height}" font-family="sans-serif" font-size="16">Decoded mean</text>\n')

        for sample_index in range(sample_count):
            original = originals[sample_index]
            reconstruction = reconstructions[sample_index]
            left = left_margin + sample_index * cell_width
            file.write(f'<text x="{left}" y="55" font-family="sans-serif" font-size="14">Sample {sample_index + 1}</text>\n')

            images = (original, reconstruction)
            for image_index in range(2):
                image = images[image_index]
                top = 70 + image_index * cell_height

                for row in range(height):
                    for column in range(width):
                        shade = round(float(image[0, row, column]) * 255)
                        x = left + column * scale
                        y = top + row * scale
                        file.write(f'<rect x="{x}" y="{y}" width="{scale}" height="{scale}" fill="rgb({shade},{shade},{shade})"/>\n')

        file.write('</svg>\n')


@torch.no_grad()
def encode_images(inputs, encoder, batch_size=256):
    parameter = next(encoder.parameters())
    means = []
    standard_deviations = []

    for batch in torch.as_tensor(inputs).split(batch_size):
        batch = batch.to(device=parameter.device, dtype=parameter.dtype)
        mean, log_variance = encoder(batch)
        means.append(mean)
        standard_deviations.append(torch.exp(0.5 * log_variance))

    return torch.cat(means).cpu().numpy(), torch.cat(standard_deviations).cpu().numpy()


def project_latents(means, generated_latents, latent_axes=None):
    latent_size = means.shape[1]

    if latent_axes is not None:
        coordinates = np.take(means, latent_axes, axis=1)
        generated_coordinates = np.take(generated_latents, latent_axes, axis=1)
        axis_labels = (f"Latent dimension {latent_axes[0]}", f"Latent dimension {latent_axes[1]}")
        method = "Selected latent dimensions"
    elif latent_size == 1:
        coordinates = np.zeros((len(means), 2))
        generated_coordinates = np.zeros((len(generated_latents), 2))
        for index in range(len(means)):
            coordinates[index, 0] = means[index, 0]
        for index in range(len(generated_latents)):
            generated_coordinates[index, 0] = generated_latents[index, 0]
        axis_labels = ("Latent dimension 0", "Unused axis (one-dimensional model)")
        method = "One-dimensional latent space"
    elif latent_size == 2:
        coordinates = means.copy()
        generated_coordinates = generated_latents.copy()
        axis_labels = ("Latent dimension 0", "Latent dimension 1")
        method = "Two-dimensional latent space"
    else:
        center = np.mean(means, axis=0)
        centered = means - center
        _, singular_values, directions = np.linalg.svd(centered, full_matrices=False)
        basis = np.take(directions, [0, 1], axis=0).T
        coordinates = np.matmul(centered, basis)
        generated_coordinates = np.matmul(generated_latents - center, basis)

        variance = singular_values * singular_values
        total_variance = np.sum(variance)
        percentages = np.zeros(2)
        if total_variance > 0:
            percentages = 100.0 * np.take(variance, [0, 1]) / total_variance
        axis_labels = (f"PC1 ({percentages[0]:.1f}% of encoded-mean variance)", f"PC2 ({percentages[1]:.1f}% of encoded-mean variance)")
        method = f"PCA projection of {latent_size} latent dimensions"

    return coordinates, generated_coordinates, axis_labels, method


def save_figure(figure, output_directory, name):
    figure.savefig(output_directory / f"{name}.svg")


def plot_generated(images, output_directory, title, columns=5):
    rows = (len(images) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2 * rows), squeeze=False)

    for index in range(rows * columns):
        axis = axes[index // columns, index % columns]
        axis.axis("off")
        if index < len(images):
            axis.imshow(images[index, 0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_title(f"Sample {index + 1}", fontsize=10)

    figure.suptitle(f"Random characters: z sampled from N(0, I)\n{title}")
    figure.tight_layout()
    save_figure(figure, output_directory, "generated_characters")
    return figure


def plot_latent_space(means, labels, generated_latents, output_directory, title, latent_axes=None):
    coordinates, generated_coordinates, axis_labels, method = project_latents(means, generated_latents, latent_axes)
    class_labels, class_indices = np.unique(labels, return_inverse=True)
    figure, axis = plt.subplots(figsize=(10, 8))
    points = axis.scatter(np.take(coordinates, 0, axis=1), np.take(coordinates, 1, axis=1), c=class_indices, cmap=plt.get_cmap("turbo", len(class_labels)), vmin=-0.5, vmax=len(class_labels) - 0.5, s=20, alpha=0.75, label="Encoded image means")
    colorbar = figure.colorbar(points, ax=axis, ticks=np.arange(len(class_labels)))
    colorbar.set_label("Class label")
    colorbar.set_ticklabels(class_labels)

    axis.scatter(np.take(generated_coordinates, 0, axis=1), np.take(generated_coordinates, 1, axis=1), marker="x", c="black", s=55, label="Random latent samples (generated grid)")
    for index in range(len(generated_coordinates)):
        axis.annotate(str(index + 1), (generated_coordinates[index, 0], generated_coordinates[index, 1]), xytext=(4, 4), textcoords="offset points", fontsize=7)

    axis.set_xlabel(axis_labels[0])
    axis.set_ylabel(axis_labels[1])
    axis.set_title(f"{method}\n{title}")
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    figure.tight_layout()
    save_figure(figure, output_directory, "latent_space")
    return figure


def plot_latent_statistics(means, standard_deviations, output_directory, title):
    dimensions = np.arange(means.shape[1])
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].errorbar(dimensions, np.mean(means, axis=0), yerr=np.std(means, axis=0), fmt="o", capsize=4)
    axes[0].axhline(0, color="gray", linestyle="--")
    axes[0].set_ylabel("Encoder mean")
    axes[0].set_title("Average mean; error bars show spread between images")

    axes[1].bar(dimensions, np.mean(standard_deviations, axis=0))
    axes[1].axhline(1, color="gray", linestyle="--", label="Standard-normal prior")
    axes[1].set_ylabel("Average predicted std. deviation")
    axes[1].set_xlabel("Latent dimension (zero-based)")
    axes[1].set_xticks(dimensions)
    axes[1].legend()

    figure.suptitle(f"Latent-variable statistics\n{title}")
    figure.tight_layout()
    save_figure(figure, output_directory, "latent_statistics")
    return figure


def plot_training_history(history, output_directory):
    epochs = [entry["epoch"] for entry in history]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [entry["loss"] for entry in history], label="Total loss")
    axes[0].plot(epochs, [entry["reconstruction_loss"] for entry in history], label="Reconstruction MSE")
    axes[1].plot(epochs, [entry["kl_loss"] for entry in history], label="KL divergence")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss per image")
        axis.legend()
        axis.grid(alpha=0.2)
    figure.tight_layout()
    save_figure(figure, output_directory, "training_loss")
    plt.close(figure)
