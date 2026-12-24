import numpy as np
from nn_scratch.tensored.tensor import Tensor

class Linear:
    def __init__(self, n_in, n_out):
        self.W = Tensor(np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)) # He init
        self.b = Tensor(np.zeros((1, n_out)))
        self.W.label, self.b.label = 'W', 'b'

    def __call__(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]
