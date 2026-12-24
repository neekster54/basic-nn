import numpy as np

from nn_scratch.tensored.tensor import Tensor
from nn_scratch.load import load_mnist
from nn_scratch.tensored.model import (
    MODEL_PATH,
    build_model,
    save_model,
    load_model,
)

def cross_entropy(scores, targets):
    biggest = Tensor(scores.data.max(axis=1, keepdims=True))
    z = scores + (-biggest)
    log_probs = z + (-z.exp().sum(axis=1, keepdims=True).log())

    return -(targets * log_probs).sum() / len(scores.data)

def train(model, x_train, y_train_onehot,
          steps=2001, batch_size=128, lr=0.3):
    for step in range(steps):
        batch = np.random.randint(0, len(x_train), size=batch_size)

        x = Tensor(x_train[batch])
        y = Tensor(y_train_onehot[batch])

        pred = model(x)
        loss = cross_entropy(pred, y)

        model.zero_grad()
        loss.backward()

        for p in model.parameters():
            p.data -= lr * p.grad

        if step % 200 == 0:
            print(f"step {step:4d} | loss {loss.data:.4f}")

def evaluate(model, x_test, y_test):
    guesses = model(Tensor(x_test)).data.argmax(axis=1)
    return (guesses == y_test).mean()


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist()
    y_train_onehot = np.eye(10)[y_train]

    print(f"train: {x_train.shape} {y_train.shape}")
    print(f"test:  {x_test.shape} {y_test.shape}")

    model = build_model()

    if MODEL_PATH.exists():
        load_model(model, MODEL_PATH)
        print(f"loaded {MODEL_PATH.name}")
    else:
        train(model, x_train, y_train_onehot)
        save_model(model, MODEL_PATH)
        print(f"saved {MODEL_PATH.name}")

    print(f"test accuracy: {evaluate(model, x_test, y_test):.2%}")


if __name__ == "__main__":
    main()