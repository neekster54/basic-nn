from pathlib import Path

import torch
from torch import nn

MODEL_PATH = Path(__file__).parents[3] / "models" / "model.pt"

def build_model():
    model = nn.Sequential(
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )

    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=(2 / layer.in_features) ** 0.5)
            nn.init.zeros_(layer.bias)
    return model

def save_model(model, path=MODEL_PATH):
    torch.save(model.state_dict(), path)
    print(f"saved model to {path}")

def load_model(path=MODEL_PATH):
    model = build_model()
    if Path(path).exists():
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        print(f"loaded model from {path}")
    else:
        print("no saved model found, starting fresh")
    return model