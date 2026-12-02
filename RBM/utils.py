import os
from pathlib import Path

import torch

from RBM.rbm import RBM


def save_checkpoint(path, model, history, config):
    """Save model state and training metadata using PyTorch serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "visible_units": model.visible_units,
            "hidden_units": model.hidden_units,
            "class_names": model.class_names,
        },
        "history": history,
        "config": config,
        "epoch": history[-1]["epoch"] if history else 0,
        "rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }

    with temporary_path.open("wb") as file:
        torch.save(checkpoint, file)
        file.flush()
        os.fsync(file.fileno())
    temporary_path.replace(path)


def load(path, device="cpu"):
    """Restore an RBM and PyTorch RNG states from a PyTorch checkpoint."""
    # Keep RNG tensors on CPU; move the model to the requested device separately.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    model = RBM(**checkpoint["model_config"]).to(device=device, dtype=state["weights"].dtype)

    # A buffer registered as None needs a tensor before load_state_dict can fill it.
    if "gibbs_chain" in state:
        model.gibbs_chain = model.weights.new_empty(state["gibbs_chain"].shape)
    model.load_state_dict(state)

    torch.set_rng_state(checkpoint["rng_state"])
    if checkpoint["cuda_rng_states"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    return model
