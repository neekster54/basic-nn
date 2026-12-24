import numpy as np
from nn_scratch.basic.node import Node

class Neurons:
  def __init__(self, nin) -> None:
    rng = np.random.default_rng()
    self.w = [Node(rng.uniform(low=-1.0, high=1.0)) for _ in range(nin)]
    self.b = Node(rng.uniform(low=-1.0, high=1.0))

  def __call__(self, x):
    total = sum(i * j for i, j in zip(x, self.w)) + self.b
    out = total.tanh()
    return out
  
  def parameters(self):
    return self.w + [self.b]
            