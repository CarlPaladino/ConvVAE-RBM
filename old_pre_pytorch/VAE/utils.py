import csv
import pickle
from pathlib import Path

import numpy as np
from decoder import Decoder
from encoder import Encoder
from layers import ConvolutionalLayer


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Classes saved from a script must also load when VAE is imported as a package.
        classes = {"Encoder": ("encoder", Encoder), "Decoder": ("decoder", Decoder), "ConvolutionalLayer": ("layers", ConvolutionalLayer)}
        if name in classes:
            source_module, cls = classes[name]
            if module in (source_module, f"VAE.{source_module}"):
                return cls
        return super().find_class(module, name)


def load_images(path, height=28, width=28, limit=None):
    images = []
    labels = []

    with open(path, "r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if limit is not None and len(images) >= limit:
                break

            label = int(row[0])
            image = np.empty((1, height, width), dtype=float)

            for image_row in range(height):
                for image_column in range(width):
                    pixel_index = 1 + image_column * height + image_row
                    pixel = float(row[pixel_index])

                    image[0, image_row, image_column] = pixel / 255.0

            images.append(image)
            labels.append(label)

    return np.array(images), np.array(labels, dtype=int)


def save_checkpoint(path, encoder, decoder, rng, epoch, history, learning_rate, beta):
    checkpoint = {"encoder": encoder, "decoder": decoder, "rng_state": rng.bit_generator.state, "epoch": epoch, "history": history, "learning_rate": learning_rate, "beta": beta}

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("wb") as file:
        pickle.dump(checkpoint, file)

    temporary_path.replace(path)


def load_checkpoint(path):
    with open(path, "rb") as file:
        return _CheckpointUnpickler(file).load()
