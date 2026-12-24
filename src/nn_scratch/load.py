from functools import cache
from pathlib import Path

import numpy as np
from torchvision.datasets import MNIST
from nn_scratch.paths import DATA_DIR

type Split = tuple[np.ndarray, np.ndarray]


def get_dataset(train: bool, transform=None, root: Path = DATA_DIR) -> MNIST:
    return MNIST(root=root, train=train, transform=transform, download=True)

@cache
def load_mnist() -> tuple[Split, Split]:
    """Return (x_train, y_train), (x_test, y_test) as NumPy arrays"""
    return _to_numpy(get_dataset(train=True)), _to_numpy(get_dataset(train=False))


def _to_numpy(dataset: MNIST) -> Split:
    x = dataset.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
    y = dataset.targets.numpy()
    x.flags.writeable = False
    y.flags.writeable = False
    return x, y


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(f"train: {x_train.shape} {y_train.shape}")
    print(f"test:  {x_test.shape} {y_test.shape}")


if __name__ == "__main__":
    main()
