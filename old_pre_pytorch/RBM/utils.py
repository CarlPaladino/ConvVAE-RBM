import json
import os
from pathlib import Path

import numpy as np

from RBM.rbm import RBM


# save all model parameters, training history, and configuration to a checkpoint file
def save_checkpoint(path, model, history, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    serializable_history = [{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in record.items()} for record in history]

    with temporary_path.open("wb") as file:
        np.savez_compressed(file, weights=model.weights, visible_bias=model.visible_bias, hidden_bias=model.hidden_bias, class_names=np.array(model.class_names, dtype=str), rng_state=json.dumps(model.rng.bit_generator.state), history=json.dumps(serializable_history), config=json.dumps(config), epoch=history[-1]["epoch"], gibbs_chain=model.gibbs_chain)
        file.flush()
        os.fsync(file.fileno())
    temporary_path.replace(path)


def load(path, seed=42):
    with np.load(path, allow_pickle=False) as saved:
        names = saved["class_names"].tolist()
        model = RBM(*saved["weights"].shape, np.random.default_rng(seed), class_names=names)
        model.weights = saved["weights"].copy()
        model.visible_bias = saved["visible_bias"].copy()
        model.hidden_bias = saved["hidden_bias"].copy()
        model.gibbs_chain = saved["gibbs_chain"].copy()
        model.rng.bit_generator.state = json.loads(str(saved["rng_state"]))
    return model
