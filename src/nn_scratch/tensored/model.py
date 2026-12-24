from pathlib import Path

import numpy as np

from nn_scratch.tensored.sequential import Sequential
from nn_scratch.tensored.linear import Linear
from nn_scratch.tensored.relu import ReLU

MODEL_PATH = Path(__file__).parents[3] / "models" / "from_scratch.npz"

def build_model():
    return Sequential(
        Linear(784, 128),
        ReLU(),
        Linear(128, 10)
    )

def save_model(model, path):
    arrays = {
        f"p{i}": p.data
        for i, p in enumerate(model.parameters())
    }
    np.savez(path, **arrays)

def load_model(model, path):
    params = model.parameters()

    with np.load(path) as saved:
        if len(saved.files) != len(params):
            raise ValueError(
                f"file has {len(saved.files)} arrays, "
                f"model needs {len(params)}"
            )

        arrays = [saved[f"p{i}"] for i in range(len(params))]

    for i, (p, a) in enumerate(zip(params, arrays)):
        if a.shape != p.data.shape:
            raise ValueError(
                f"parameter {i}: file has {a.shape}, "
                f"model needs {p.data.shape}"
            )

    for p, a in zip(params, arrays):
        p.data = a
        p.grad = np.zeros_like(a)

    return model