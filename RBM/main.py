import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import numpy as np

from RBM import rbm, utils

CONFIG = {"learning_rate": 0.02, "decay_rate": 0.9, "decay_frequency": 10, "batch_size": 100, "samples_per_epoch": 10000, "number_epochs": 300, "cd_steps": 10, "weight_initialization_scale": 0.01, "random_seed": 42, "generation_steps": 5000, "number_generated_samples": 16, "hidden_sizes": [512], "output_directory": "output", "class_names": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]}


# function used to evaluate the model's reconstruction error and hidden unit activations
def evaluate(model, data, evaluation_batch_size):
    total_squared_error = 0.0
    total_entries = 0
    hidden_probability_sum = np.zeros(model.hidden_units, dtype=np.float64)

    for start in range(0, len(data), evaluation_batch_size):
        batch = data[start : start + evaluation_batch_size]
        reconstruction = model.reconstruct(batch)
        hidden_probabilities = model.hidden_probabilities(batch)

        total_squared_error += np.sum((batch[:, model.label_units :] - reconstruction[:, model.label_units :]) ** 2, dtype=np.float64)
        total_entries += len(batch) * model.pixel_units
        hidden_probability_sum += np.sum(hidden_probabilities, axis=0, dtype=np.float64)

    return {"reconstruction_mse": float(total_squared_error / total_entries), "mean_hidden_activation": hidden_probability_sum / len(data)}


# entire training loop for the RBM
def train(training_data, hidden_size, seed, config, checkpoint_directory=None, resume_from=None):
    decay_rate = config["decay_rate"]
    decay_frequency = config["decay_frequency"]
    samples_per_epoch = config["samples_per_epoch"]
    epoch_size = min(samples_per_epoch, len(training_data))
    rng = np.random.default_rng(seed)
    model = rbm.RBM(visible_units=training_data.shape[1], hidden_units=hidden_size, rng=rng, weight_scale=config["weight_initialization_scale"], class_names=config["class_names"])
    history = []
    start_epoch = 1
    if resume_from is not None:
        with np.load(resume_from, allow_pickle=False) as checkpoint:
            model.weights = checkpoint["weights"].copy()
            model.visible_bias = checkpoint["visible_bias"].copy()
            model.hidden_bias = checkpoint["hidden_bias"].copy()
            model.gibbs_chain = checkpoint["gibbs_chain"].copy()
            rng.bit_generator.state = json.loads(str(checkpoint["rng_state"]))
            history = json.loads(str(checkpoint["history"]))
            start_epoch = int(checkpoint["epoch"]) + 1
        print(f"Resuming training at epoch {start_epoch}")
    if checkpoint_directory is None:
        checkpoint_directory = Path(config["output_directory"]) / f"hidden_{hidden_size}" / "checkpoints"

    for epoch in range(start_epoch, config["number_epochs"] + 1):
        # compute learning rate for this epoch
        learning_rate = config["learning_rate"] * decay_rate ** ((epoch - 1) // decay_frequency)
        weighted_loss_sum = 0.0
        observations_seen = 0
        next_progress = 10

        for batch in rbm.iterate_minibatches(training_data, config["batch_size"], rng, max_samples=epoch_size):
            metrics = model.train_batch(batch, learning_rate, config["cd_steps"])
            weighted_loss_sum += metrics["loss"] * metrics["batch_size"]
            observations_seen += metrics["batch_size"]
            while next_progress <= 100 and observations_seen * 100 >= next_progress * epoch_size:
                print(f"\rEpoch {epoch}/{config['number_epochs']} | Training {next_progress}% | {observations_seen}/{epoch_size} samples", end="", flush=True)
                next_progress += 10

        average_cd_loss = weighted_loss_sum / observations_seen
        print(" | Evaluating reconstruction MSE...", flush=True)
        training_metrics = evaluate(model, training_data, config["batch_size"])

        history.append({"epoch": epoch, "learning_rate": learning_rate, "cd_loss": average_cd_loss, "training_reconstruction_mse": training_metrics["reconstruction_mse"], "training_hidden_activation": training_metrics["mean_hidden_activation"]})

        print(f"Epoch {epoch}/{config['number_epochs']} | Learning rate: {learning_rate:.6g} | CD loss: {average_cd_loss:.6f} | Train MSE: {training_metrics['reconstruction_mse']:.6f}")
        if epoch % 10 == 0 or epoch == config["number_epochs"]:
            checkpoint_path = Path(checkpoint_directory) / f"epoch_{epoch:04d}.npz"
            utils.save_checkpoint(checkpoint_path, model, history, config)
            print(f"Checkpoint saved to: {checkpoint_path.resolve()}")

    return model, history


def main(config=None, resume_from=None):
    if resume_from is not None:
        with np.load(resume_from, allow_pickle=False) as checkpoint:
            saved_config = json.loads(str(checkpoint["config"]))
            saved_config["hidden_sizes"] = [checkpoint["weights"].shape[1]]
        config = saved_config if config is None else config
    config = dict(CONFIG if config is None else config)

    training_data, test_data = rbm.prepare_data()

    output_directory = Path(config["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    run_directory = Path(mkdtemp(prefix="run_", dir=output_directory))
    print(f"Training: {len(training_data)} | Test: {len(test_data)}")

    experiments = []
    for hidden_size in config["hidden_sizes"]:
        print(f"\nTraining RBM with {hidden_size} hidden units")
        model_directory = run_directory / f"hidden_{hidden_size}"
        model, history = train(training_data, hidden_size, config["random_seed"], config, model_directory / "checkpoints", resume_from)
        test_metrics = evaluate(model, test_data, config["batch_size"])
        model_directory.mkdir(parents=True, exist_ok=True)
        utils.save_checkpoint(model_directory / "parameters.npz", model, history, config)
        experiments.append({"hidden_units": hidden_size, "training_reconstruction_mse": history[-1]["training_reconstruction_mse"], "test_metrics": {"reconstruction_mse": test_metrics["reconstruction_mse"], "mean_hidden_activation": test_metrics["mean_hidden_activation"].tolist()}, "model_directory": str(model_directory.resolve())})
        print(f"Test reconstruction MSE: {test_metrics['reconstruction_mse']:.6f}")

    summary = {"training_images": len(training_data), "test_images": len(test_data), "experiments": experiments}
    with (run_directory / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Results saved to: {run_directory.resolve()}")
    return model, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, help="Resume training from an epoch checkpoint")
    parser.add_argument("--class-name", choices=[str(i) for i in range(10)], default=None, help="Digit to generate; omit to sample freely across classes")
    parser.add_argument("--reconstruct-from", type=Path, help="Reconstruct test images without training using parameters.npz or a checkpoint")
    parser.add_argument("--noise-level", type=float, default=None, help="With --reconstruct-from, flip each input pixel with this probability (0 to 1) and compare clean and noisy reconstructions")
    parser.add_argument("--generate-from", type=Path, help="Generate without training using parameters.npz or a checkpoint")
    parser.add_argument("--steps", type=int, default=CONFIG["generation_steps"])
    parser.add_argument("--samples", type=int, default=CONFIG["number_generated_samples"])
    parser.add_argument("--output", type=Path, default=Path("output/conditional_generation"))
    args = parser.parse_args()
    if args.class_name is not None and not args.generate_from:
        parser.error("--class-name requires --generate-from")
    if sum(value is not None for value in (args.generate_from, args.reconstruct_from, args.resume)) > 1:
        parser.error("Choose only one of --generate-from, --reconstruct-from, and --resume")
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.noise_level is not None:
        if args.reconstruct_from is None:
            parser.error("--noise-level requires --reconstruct-from")
        if not 0 <= args.noise_level <= 1:
            parser.error("--noise-level must be between 0 and 1")
    if args.generate_from and args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.generate_from:
        model = utils.load(args.generate_from)
        digit = args.class_name
        output_name = f"digit_{digit}" if digit is not None else "unconditional"
        images = model.generate(args.samples, args.steps, class_name=digit)
        args.output.mkdir(parents=True, exist_ok=True)
        columns = min(4, len(images))
        rows = (len(images) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2 * rows), squeeze=False)
        for index, axis in enumerate(axes.flat):
            if index < len(images):
                axis.imshow(images[index].reshape(28, 28).T, cmap="gray", vmin=0, vmax=1)
            axis.axis("off")
        figure.suptitle(f"Generated digit {digit}: pixel probabilities" if digit is not None else "Unconditional generation: pixel probabilities")
        figure.tight_layout()
        figure.savefig(args.output / f"{output_name}.png", dpi=150)
        plt.close(figure)
        print(f"Generated images saved to {args.output.resolve()}")
    elif args.reconstruct_from:
        model = utils.load(args.reconstruct_from)
        if model.pixel_units != 784:
            parser.error("Reconstruction plots require 28 x 28 images (784 pixel units)")
        data = np.loadtxt("data/raw/emnist-digits-test.csv", delimiter=",", dtype=np.float32, ndmin=2)
        if len(data) == 0:
            parser.error("Reconstruction CSV must contain at least one test example")
        if data.shape[1] != model.pixel_units + 1:
            parser.error("Reconstruction CSV must contain a label followed by 784 pixels per row")
        reconstruction_rng = np.random.default_rng()
        indices = reconstruction_rng.choice(len(data), size=min(args.samples, len(data)), replace=False)
        data = data[indices]
        labels = [str(int(label)) for label in data[:, 0]]
        if any(label not in model.class_names for label in labels):
            parser.error("Reconstruction CSV contains labels absent from the model")
        label_indices = [model.class_names.index(label) for label in labels]
        original_labels = np.eye(model.label_units, dtype=np.float32)[label_indices]
        originals = (data[:, 1:] / 255.0 >= 0.5).astype(np.float32)
        visible = np.concatenate((original_labels, originals), axis=1)
        reconstructions = model.reconstruct(visible)[:, model.label_units :]
        if args.noise_level is None:
            display_rows = [("Original", originals), ("Reconstruction", reconstructions)]
            output_name = "reconstructions.png"
        else:
            noisy_visible, reconstructed_visible = model.reconstruct_noisy(visible, args.noise_level, rng=reconstruction_rng)
            display_rows = [("Original", originals), ("Clean reconstruction", reconstructions), (f"Noisy ({args.noise_level:.0%} flips)", noisy_visible[:, model.label_units :]), ("Noisy reconstruction", reconstructed_visible[:, model.label_units :])]
            output_name = "noisy_reconstructions.png"
        args.output.mkdir(parents=True, exist_ok=True)
        figure, axes = plt.subplots(len(display_rows), len(originals), figsize=(2 * len(originals), 2 * len(display_rows)), squeeze=False)
        for row_index, (title, images) in enumerate(display_rows):
            for index, image in enumerate(images):
                axes[row_index, index].imshow(image.reshape(28, 28).T, cmap="gray", vmin=0, vmax=1)
                axes[row_index, index].set_title(f"Original {labels[index]}" if row_index == 0 else title)
        for axis in axes.flat:
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(args.output / output_name, dpi=150)
        plt.close(figure)
        print(f"Reconstructions saved to {args.output.resolve()}")
    else:
        main(resume_from=args.resume)
