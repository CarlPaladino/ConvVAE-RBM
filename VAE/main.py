import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from VAE import functions, plots, utils
from VAE.vae import VAE

CONFIG = {
    "learning_rate": 0.001,
    "decay_rate": 0.9,
    "decay_frequency": 10,
    "batch_size": 100,
    "samples_per_epoch": 10000,
    "number_epochs": 300,
    "beta": 1.0,
    "random_seed": 42,
    "image_shape": (1, 28, 28),
    "filter_counts": (16, 32),
    "latent_size": 8,
    "kernel_size": 3,
    "stride": 2,
    "padding": 1,
    "checkpoint_frequency": 10,
    "number_generated_samples": 25,
    "map_samples": 500,
    "output_directory": "output",
    "training_csv": "data/emnist-digits-train.csv",
    "test_csv": "data/emnist-digits-test.csv",
    "device": "auto",
    "num_workers": 0,
}


def resolve_device(requested="auto"):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)


def print_device(device):
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({name})")


@torch.no_grad()
def evaluate(model, data, batch_size, beta=1.0, num_workers=0):
    model.eval()
    parameter = next(model.parameters())
    totals = parameter.new_zeros(3)
    loader = DataLoader(data, batch_size=batch_size, num_workers=num_workers, pin_memory=parameter.is_cuda)

    for batch in loader:
        batch = batch.to(device=parameter.device, dtype=parameter.dtype, non_blocking=True)
        reconstruction, mean, log_variance = model(batch)
        pixel_loss = functions.reconstruction_loss(batch, reconstruction)
        latent_loss = functions.kl_loss(mean, log_variance)
        totals.add_(torch.stack((batch[0].numel() * pixel_loss + beta * latent_loss, pixel_loss, latent_loss)), alpha=len(batch))

    averages = (totals / len(data)).tolist()
    return dict(zip(("loss", "reconstruction_loss", "kl_loss"), averages))


def train(training_data, config, checkpoint_directory=None, resume_from=None):
    device = resolve_device(config["device"])
    torch.manual_seed(config["random_seed"])
    history = []
    start_epoch = 1

    if resume_from is None:
        model_config = {key: config[key] for key in ("image_shape", "filter_counts", "latent_size", "kernel_size", "stride", "padding")}
        model = VAE(**model_config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    else:
        checkpoint = utils.load_checkpoint(resume_from)
        model = VAE(**checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
        torch.set_rng_state(checkpoint["rng_state"])
        if device.type == "cuda" and checkpoint["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
        print(f"Resuming training at epoch {start_epoch}")

    checkpoint_directory = Path(checkpoint_directory or Path(config["output_directory"]) / "checkpoints")
    epoch_size = min(config["samples_per_epoch"], len(training_data))
    sampler = RandomSampler(training_data, replacement=False, num_samples=epoch_size)
    loader = DataLoader(training_data, batch_size=config["batch_size"], sampler=sampler, num_workers=config["num_workers"], pin_memory=device.type == "cuda")
    parameter = next(model.parameters())

    for epoch in range(start_epoch, config["number_epochs"] + 1):
        learning_rate = config["learning_rate"] * config["decay_rate"] ** ((epoch - 1) // config["decay_frequency"])
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        totals = parameter.new_zeros(3)
        observations_seen = 0
        next_progress = 10

        for batch in loader:
            batch = batch.to(device=device, dtype=parameter.dtype, non_blocking=True)
            metrics = model.train_step(batch, optimizer, config["beta"])
            totals.add_(torch.stack(metrics), alpha=len(batch))
            observations_seen += len(batch)
            while next_progress <= 100 and observations_seen * 100 >= next_progress * epoch_size:
                print(f"\rEpoch {epoch}/{config['number_epochs']} | Training {next_progress}% | {observations_seen}/{epoch_size} samples", end="", flush=True)
                next_progress += 10

        loss, pixel_loss, latent_loss = (totals / observations_seen).tolist()
        history.append({"epoch": epoch, "learning_rate": learning_rate, "samples": observations_seen, "loss": loss, "reconstruction_loss": pixel_loss, "kl_loss": latent_loss})
        print(f"\nEpoch {epoch}/{config['number_epochs']} | Learning rate: {learning_rate:.6g} | Loss: {loss:.6f} | MSE: {pixel_loss:.6f} | KL: {latent_loss:.6f}")

        if epoch % config["checkpoint_frequency"] == 0 or epoch == config["number_epochs"]:
            checkpoint_path = checkpoint_directory / f"epoch_{epoch:04d}.pt"
            plots.save_reconstructions(checkpoint_directory.parent / "reconstructions" / f"epoch_{epoch:04d}.svg", training_data, model.encoder, model.decoder, epoch)
            utils.save_checkpoint(checkpoint_path, model, optimizer, epoch, history, config["beta"], config)
            print(f"Checkpoint saved to: {checkpoint_path.resolve()}")

    utils.save_checkpoint(checkpoint_directory.parent / "parameters.pt", model, optimizer, history[-1]["epoch"], history, config["beta"], config)
    return model, history


def main(config=None, resume_from=None):
    settings = dict(CONFIG)
    if resume_from is not None:
        checkpoint = utils.load_checkpoint(resume_from)
        settings.update(checkpoint.get("config", {}))
        settings["beta"] = checkpoint["beta"]
    settings.update({} if config is None else config)
    if resume_from is not None:
        settings.update(checkpoint["model_config"])
    device = resolve_device(settings["device"])
    print_device(device)
    _, height, width = settings["image_shape"]
    training_data, _ = utils.load_images(settings["training_csv"], height=height, width=width)
    test_data, _ = utils.load_images(settings["test_csv"], height=height, width=width)
    output_directory = Path(settings["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    run_directory = Path(mkdtemp(prefix="vae_run_", dir=output_directory))
    print(f"Training: {len(training_data)} | Test: {len(test_data)}")
    model, history = train(training_data, settings, run_directory / "checkpoints", resume_from)
    test_metrics = evaluate(model, test_data, settings["batch_size"], settings["beta"], settings["num_workers"])
    summary = {"training_images": len(training_data), "test_images": len(test_data), "history": history, "test_metrics": test_metrics, "model_directory": str(run_directory.resolve())}
    with (run_directory / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    plots.plot_training_history(history, run_directory)
    print(f"Test loss: {test_metrics['loss']:.6f} | MSE: {test_metrics['reconstruction_loss']:.6f} | KL: {test_metrics['kl_loss']:.6f}")
    print(f"Results saved to: {run_directory.resolve()}")
    return model, summary


@torch.no_grad()
def generate(checkpoint_path, config=None, output_directory=None, latent_axes=None, show=False):
    checkpoint_path = Path(checkpoint_path)
    checkpoint = utils.load_checkpoint(checkpoint_path)
    settings = dict(CONFIG)
    settings.update(checkpoint.get("config", {}))
    settings.update({} if config is None else config)
    device = resolve_device(settings["device"])
    print_device(device)
    model = VAE(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    parameter = next(model.parameters())
    generator = torch.Generator(device=device).manual_seed(settings["random_seed"])
    latent_vectors = torch.randn(settings["number_generated_samples"], model.encoder.latent_size, device=device, dtype=parameter.dtype, generator=generator)
    generated_images = model.decode(latent_vectors).cpu().numpy()
    generated_latents = latent_vectors.cpu().numpy()
    _, height, width = model.config["image_shape"]
    inputs, labels = utils.load_images(settings["test_csv"], height=height, width=width, limit=settings["map_samples"])
    means, standard_deviations = plots.encode_images(inputs, model.encoder, settings["batch_size"])
    labels = labels.numpy()
    output_directory = Path(output_directory or Path(settings["output_directory"]) / "vae_generation" / f"{checkpoint_path.parent.name}-{checkpoint_path.stem}-seed-{settings['random_seed']}")
    output_directory.mkdir(parents=True, exist_ok=True)
    title = f"{checkpoint_path.parent.name} / epoch {checkpoint['epoch']}"
    figures = [plots.plot_generated(generated_images, output_directory, title), plots.plot_latent_space(means, labels, generated_latents, output_directory, f"{title}; {len(inputs)} images", latent_axes), plots.plot_latent_statistics(means, standard_deviations, output_directory, title)]
    np.savez(output_directory / "latent_values.npz", means=means, standard_deviations=standard_deviations, labels=labels, generated_latents=generated_latents, generated_images=generated_images, checkpoint=str(checkpoint_path), data_path=settings["test_csv"], seed=settings["random_seed"])
    print(f"Checkpoint: {checkpoint_path.resolve()}")
    print(f"Generated images and latent plots saved to: {output_directory.resolve()}")
    if show:
        plt.show()
    else:
        for figure in figures:
            plt.close(figure)
    return generated_images, generated_latents


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-from", "--generate", dest="generate_from", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int, help="Total target epochs, including saved epochs when resuming")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--samples-per-epoch", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--decay-rate", type=float)
    parser.add_argument("--decay-frequency", type=int)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--latent-size", type=int)
    parser.add_argument("--filter-counts", type=int, nargs="+")
    parser.add_argument("--checkpoint-frequency", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--training-csv", type=Path)
    parser.add_argument("--test-csv", "--data", dest="test_csv", type=Path)
    parser.add_argument("--samples", "--count", dest="samples", type=int)
    parser.add_argument("--map-samples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--latent-axes", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    overrides = {
        "device": args.device,
        "number_epochs": args.epochs,
        "batch_size": args.batch_size,
        "samples_per_epoch": args.samples_per_epoch,
        "learning_rate": args.learning_rate,
        "decay_rate": args.decay_rate,
        "decay_frequency": args.decay_frequency,
        "beta": args.beta,
        "latent_size": args.latent_size,
        "filter_counts": args.filter_counts,
        "checkpoint_frequency": args.checkpoint_frequency,
        "num_workers": args.num_workers,
        "training_csv": str(args.training_csv) if args.training_csv is not None else None,
        "test_csv": str(args.test_csv) if args.test_csv is not None else None,
        "number_generated_samples": args.samples,
        "map_samples": args.map_samples,
        "random_seed": args.seed,
    }
    overrides = {key: value for key, value in overrides.items() if value is not None}
    if args.generate_from is not None:
        generate(args.generate_from, overrides, args.output, args.latent_axes, args.show)
    else:
        if args.output is not None:
            overrides["output_directory"] = str(args.output)
        main(overrides, args.resume)


if __name__ == "__main__":
    cli()
