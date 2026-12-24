import torch
from torch import nn
from nn_scratch.load import load_mnist

from nn_scratch.pytorch.model import load_model, save_model

STEPS = 2001
BATCH_SIZE = 128
LEARNING_RATE = 0.3

def train(model, X, Y):
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    model.train()

    for step in range(STEPS):
        batch = torch.randint(0, len(X), (BATCH_SIZE,))

        pred = model(X[batch])
        loss = loss_fn(pred, Y[batch])

        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        if step % 200 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")


def accuracy(model, X, Y):
    model.eval()
    with torch.no_grad():
        guesses = model(X).argmax(dim=1)
    return (guesses == Y).float().mean().item()


def main():
    (x_train, y_train), (x_test, y_test) = load_mnist()
    X_train = torch.tensor(x_train)
    Y_train = torch.tensor(y_train)
    X_test = torch.tensor(x_test)
    Y_test = torch.tensor(y_test)

    model = load_model()
    print(f"accuracy before training: {accuracy(model, X_test, Y_test):.2%}")

    train(model, X_train, Y_train)
    print(f"accuracy after training:  {accuracy(model, X_test, Y_test):.2%}")

    save_model(model)


if __name__ == "__main__":
    main()