import argparse
import csv
import json
from array import array
from pathlib import Path
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, RandomSampler

from RBM import rbm, utils

CONFIG = {"learning_rate": 0.02, "decay_rate": 0.9, "decay_frequency": 10, "batch_size": 100, "samples_per_epoch": 10000, "number_epochs": 300, "cd_steps": 10, "weight_initialization_scale": 0.01, "random_seed": 42, "generation_steps": 5000, "number_generated_samples": 16, "hidden_sizes": [512], "output_directory": "output", "class_names": [str(i) for i in range(10)], "training_csv": "data/emnist-digits-train.csv", "test_csv": "data/emnist-digits-test.csv", "device": "auto", "num_workers": 0}


def resolve_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose auto, cpu, cuda, or a CUDA device such as cuda:0")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            reason = "This PyTorch installation is CPU-only." if torch.version.cuda is None else "CUDA is unavailable."
            raise ValueError(f"{reason} Install a compatible CUDA-enabled PyTorch build or use --device cpu.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable")
    return device


def print_device(device):
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({name})")


def load_data(path, class_names, pixel_units=784):
    values = array("B")
    with Path(path).open(newline="", encoding="utf-8") as file:
        for line_number, row in enumerate(csv.reader(file), start=1):
            if not row:
                continue
            if len(row) != pixel_units + 1:
                raise ValueError(f"{path}:{line_number}: expected a label followed by {pixel_units} pixels")
            try:
                values.extend(map(int, row))
            except (ValueError, OverflowError) as error:
                raise ValueError(f"{path}:{line_number}: expected integer values between 0 and 255") from error
    if not values:
        raise ValueError(f"{path}: CSV must contain at least one example")

    raw = torch.frombuffer(values, dtype=torch.uint8).reshape(-1, pixel_units + 1)
    class_indices = {name: index for index, name in enumerate(class_names)}
    try:
        label_indices = torch.tensor([class_indices[str(label)] for label in raw[:, 0].tolist()], dtype=torch.long)
    except KeyError as error:
        raise ValueError(f"{path}: label {error.args[0]} is absent from class_names") from error

    visible = torch.empty((len(raw), len(class_names) + pixel_units), dtype=torch.float32)
    visible[:, : len(class_names)] = torch.nn.functional.one_hot(label_indices, num_classes=len(class_names))
    visible[:, len(class_names) :] = raw[:, 1:] >= 128
    return visible


# function used to evaluate the model's reconstruction error and hidden unit activations
@torch.no_grad()
def evaluate(model, data, evaluation_batch_size, num_workers=0):
    model.eval()
    device = model.weights.device
    total_squared_error = torch.zeros((), device=device, dtype=torch.float64)
    total_entries = 0
    hidden_probability_sum = torch.zeros(model.hidden_units, device=device, dtype=torch.float64)
    loader = DataLoader(data, batch_size=evaluation_batch_size, num_workers=num_workers, pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(0))

    for batch in loader:
        batch = batch.to(device=device, dtype=model.weights.dtype, non_blocking=True)
        reconstruction = model.reconstruct(batch)
        hidden_probabilities = model.hidden_probabilities(batch)

        total_squared_error += (batch[:, model.label_units :] - reconstruction[:, model.label_units :]).square().sum(dtype=torch.float64)
        total_entries += len(batch) * model.pixel_units
        hidden_probability_sum += hidden_probabilities.sum(dim=0, dtype=torch.float64)

    return {"reconstruction_mse": (total_squared_error / total_entries).item(), "mean_hidden_activation": (hidden_probability_sum / len(data)).cpu()}


# entire training loop for the RBM
def train(training_data, hidden_size, seed, config, checkpoint_directory=None, resume_from=None):
    decay_rate = config["decay_rate"]
    decay_frequency = config["decay_frequency"]
    samples_per_epoch = config["samples_per_epoch"]
    epoch_size = min(samples_per_epoch, len(training_data))
    device = resolve_device(config.get("device", "auto"))
    num_workers = config.get("num_workers", 0)
    torch.manual_seed(seed)
    history = []
    start_epoch = 1
    if resume_from is not None:
        checkpoint = torch.load(resume_from, map_location="cpu", weights_only=True)
        model = utils.load(resume_from, device=device)
        if model.visible_units != training_data.shape[1] or model.hidden_units != hidden_size or model.class_names != config["class_names"]:
            raise ValueError("Checkpoint architecture and class_names must match the training data and configuration")
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
        if config["number_epochs"] < checkpoint["epoch"]:
            raise ValueError("number_epochs must be at least the checkpoint epoch")
        print(f"Resuming training at epoch {start_epoch}")
    else:
        model = rbm.RBM(visible_units=training_data.shape[1], hidden_units=hidden_size, weight_scale=config["weight_initialization_scale"], class_names=config["class_names"]).to(device)
    if checkpoint_directory is None:
        checkpoint_directory = Path(config["output_directory"]) / f"hidden_{hidden_size}" / "checkpoints"

    sampler = RandomSampler(training_data, replacement=False, num_samples=epoch_size)
    loader = DataLoader(training_data, batch_size=config["batch_size"], sampler=sampler, num_workers=num_workers, pin_memory=device.type == "cuda")

    for epoch in range(start_epoch, config["number_epochs"] + 1):
        model.train()
        # compute learning rate for this epoch
        learning_rate = config["learning_rate"] * decay_rate ** ((epoch - 1) // decay_frequency)
        weighted_loss_sum = model.weights.new_zeros(())
        observations_seen = 0
        next_progress = 10

        for batch in loader:
            batch = batch.to(device=device, dtype=model.weights.dtype, non_blocking=True)
            metrics = model.train_batch(batch, learning_rate, config["cd_steps"], return_tensors=True)
            weighted_loss_sum += metrics["loss"] * metrics["batch_size"]
            observations_seen += metrics["batch_size"]
            while next_progress <= 100 and observations_seen * 100 >= next_progress * epoch_size:
                print(f"\rEpoch {epoch}/{config['number_epochs']} | Training {next_progress}% | {observations_seen}/{epoch_size} samples", end="", flush=True)
                next_progress += 10

        average_cd_loss = (weighted_loss_sum / observations_seen).item()
        print(" | Evaluating reconstruction MSE...", flush=True)
        training_metrics = evaluate(model, training_data, config["batch_size"], num_workers)

        history.append({"epoch": epoch, "learning_rate": learning_rate, "cd_loss": average_cd_loss, "training_reconstruction_mse": training_metrics["reconstruction_mse"], "training_hidden_activation": training_metrics["mean_hidden_activation"].tolist()})

        print(f"Epoch {epoch}/{config['number_epochs']} | Learning rate: {learning_rate:.6g} | CD loss: {average_cd_loss:.6f} | Train MSE: {training_metrics['reconstruction_mse']:.6f}")
        if epoch % 10 == 0 or epoch == config["number_epochs"]:
            checkpoint_path = Path(checkpoint_directory) / f"epoch_{epoch:04d}.pt"
            utils.save_checkpoint(checkpoint_path, model, history, config)
            print(f"Checkpoint saved to: {checkpoint_path.resolve()}")

    return model, history


def main(config=None, resume_from=None):
    settings = dict(CONFIG)
    if resume_from is not None:
        checkpoint = torch.load(resume_from, map_location="cpu", weights_only=True)
        settings.update(checkpoint["config"])
    settings.update({} if config is None else config)
    if resume_from is not None:
        settings["hidden_sizes"] = [checkpoint["model_config"]["hidden_units"]]
    config = settings
    for key in ("batch_size", "samples_per_epoch", "number_epochs", "cd_steps", "decay_frequency"):
        if config[key] < 1:
            raise ValueError(f"{key} must be at least 1")
    if config["num_workers"] < 0 or not config["hidden_sizes"]:
        raise ValueError("num_workers must be nonnegative and hidden_sizes must not be empty")
    device = resolve_device(config["device"])
    print_device(device)

    training_data = load_data(config["training_csv"], config["class_names"])
    test_data = load_data(config["test_csv"], config["class_names"])

    output_directory = Path(config["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    run_directory = Path(mkdtemp(prefix="run_", dir=output_directory))
    print(f"Training: {len(training_data)} | Test: {len(test_data)}")

    experiments = []
    for hidden_size in config["hidden_sizes"]:
        print(f"\nTraining RBM with {hidden_size} hidden units")
        model_directory = run_directory / f"hidden_{hidden_size}"
        model, history = train(training_data, hidden_size, config["random_seed"], config, model_directory / "checkpoints", resume_from)
        test_metrics = evaluate(model, test_data, config["batch_size"], config["num_workers"])
        model_directory.mkdir(parents=True, exist_ok=True)
        utils.save_checkpoint(model_directory / "parameters.pt", model, history, config)
        experiments.append({"hidden_units": hidden_size, "training_reconstruction_mse": history[-1]["training_reconstruction_mse"], "test_metrics": {"reconstruction_mse": test_metrics["reconstruction_mse"], "mean_hidden_activation": test_metrics["mean_hidden_activation"].tolist()}, "model_directory": str(model_directory.resolve())})
        print(f"Test reconstruction MSE: {test_metrics['reconstruction_mse']:.6f}")

    summary = {"training_images": len(training_data), "test_images": len(test_data), "experiments": experiments}
    with (run_directory / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"Results saved to: {run_directory.resolve()}")
    return model, summary


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, help="Resume training from an epoch checkpoint")
    parser.add_argument("--class-name", choices=[str(i) for i in range(10)], default=None, help="Digit to generate; omit to sample freely across classes")
    parser.add_argument("--reconstruct-from", type=Path, help="Reconstruct test images without training using parameters.pt or a checkpoint")
    parser.add_argument("--noise-level", type=float, default=None, help="With --reconstruct-from, flip each input pixel with this probability (0 to 1) and compare clean and noisy reconstructions")
    parser.add_argument("--generate-from", type=Path, help="Generate without training using parameters.pt or a checkpoint")
    parser.add_argument("--device", help="auto (default), cpu, cuda, or cuda:0")
    parser.add_argument("--epochs", type=int, help="Total target epochs, including any saved epochs when resuming")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--samples-per-epoch", type=int)
    parser.add_argument("--training-csv", type=Path)
    parser.add_argument("--test-csv", type=Path)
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
    overrides = {"device": args.device, "number_epochs": args.epochs, "batch_size": args.batch_size, "samples_per_epoch": args.samples_per_epoch, "training_csv": str(args.training_csv) if args.training_csv is not None else None, "test_csv": str(args.test_csv) if args.test_csv is not None else None}
    overrides = {key: value for key, value in overrides.items() if value is not None}
    try:
        device = resolve_device(args.device or CONFIG["device"])
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if args.generate_from or args.reconstruct_from:
        print_device(device)
    if args.generate_from:
        model = utils.load(args.generate_from, device=device)
        model.eval()
        if model.pixel_units != 784:
            parser.error("Generation plots require 28 x 28 images (784 pixel units)")
        digit = args.class_name
        output_name = f"digit_{digit}" if digit is not None else "unconditional"
        images = model.generate(args.samples, args.steps, class_name=digit).cpu()
        args.output.mkdir(parents=True, exist_ok=True)
        columns = min(4, len(images))
        rows = (len(images) + columns - 1) // columns
        figure, axes = plt.subplots(rows, columns, figsize=(2 * columns, 2 * rows), squeeze=False)
        for index, axis in enumerate(axes.flat):
            if index < len(images):
                axis.imshow(images[index].reshape(28, 28).T.numpy(), cmap="gray", vmin=0, vmax=1)
            axis.axis("off")
        figure.suptitle(f"Generated digit {digit}: pixel probabilities" if digit is not None else "Unconditional generation: pixel probabilities")
        figure.tight_layout()
        figure.savefig(args.output / f"{output_name}.png", dpi=150)
        plt.close(figure)
        print(f"Generated images saved to {args.output.resolve()}")
    elif args.reconstruct_from:
        model = utils.load(args.reconstruct_from, device=device)
        model.eval()
        if model.pixel_units != 784:
            parser.error("Reconstruction plots require 28 x 28 images (784 pixel units)")
        data = load_data(args.test_csv or CONFIG["test_csv"], model.class_names, model.pixel_units)
        indices = torch.randperm(len(data))[: min(args.samples, len(data))]
        visible = data[indices].to(device=device, dtype=model.weights.dtype)
        labels = [model.class_names[index] for index in visible[:, : model.label_units].argmax(dim=1).tolist()]
        originals = visible[:, model.label_units :].cpu()
        with torch.no_grad():
            reconstructions = model.reconstruct(visible)[:, model.label_units :].cpu()
        if args.noise_level is None:
            display_rows = [("Original", originals), ("Reconstruction", reconstructions)]
            output_name = "reconstructions.png"
        else:
            noisy_visible, reconstructed_visible = model.reconstruct_noisy(visible, args.noise_level)
            display_rows = [("Original", originals), ("Clean reconstruction", reconstructions), (f"Noisy ({args.noise_level:.0%} flips)", noisy_visible[:, model.label_units :].cpu()), ("Noisy reconstruction", reconstructed_visible[:, model.label_units :].cpu())]
            output_name = "noisy_reconstructions.png"
        args.output.mkdir(parents=True, exist_ok=True)
        figure, axes = plt.subplots(len(display_rows), len(originals), figsize=(2 * len(originals), 2 * len(display_rows)), squeeze=False)
        for row_index, (title, images) in enumerate(display_rows):
            for index, image in enumerate(images):
                axes[row_index, index].imshow(image.reshape(28, 28).T.numpy(), cmap="gray", vmin=0, vmax=1)
                axes[row_index, index].set_title(f"Original {labels[index]}" if row_index == 0 else title)
        for axis in axes.flat:
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(args.output / output_name, dpi=150)
        plt.close(figure)
        print(f"Reconstructions saved to {args.output.resolve()}")
    else:
        main(config=overrides, resume_from=args.resume)


if __name__ == "__main__":
    cli()
