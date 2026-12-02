import csv
from array import array
from pathlib import Path

import torch


def load_images(path, height=28, width=28, limit=None):
    pixels = array("B")
    labels = array("q")

    with open(path, "r", newline="") as file:
        for row in csv.reader(file):
            if limit is not None and len(labels) >= limit:
                break
            labels.append(int(row[0]))
            pixels.extend(map(int, row[1:]))

    images = torch.frombuffer(pixels, dtype=torch.uint8).reshape(-1, 1, width, height)
    images = images.transpose(-2, -1).to(dtype=torch.float32).div_(255)
    return images, torch.frombuffer(labels, dtype=torch.int64)


def save_checkpoint(path, model, optimizer, epoch, history, beta, config=None):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config,
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "epoch": epoch,
        "history": history,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "beta": beta,
        "config": {} if config is None else config,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)
