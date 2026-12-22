import math

class Node:
    def __init__(self, value, _children=(), label=''):
        self.value = value
        self.grad = 0.0
        self._backward = lambda: None
        self._op = ''
        self._prev = set(_children)
        self.label = label

    def __repr__(self):
        return f"Node(value={self.value})"

    def __add__(self, other):
        other = other if isinstance(other, Node) else Node(other) 
        out = Node(other.value + self.value, _children=(self, other))
        out._op = '+'

        def _backward():
          self.grad += 1.0 * out.grad
          other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Node) else Node(other) 
        out = Node(other.value * self.value, _children=(self, other))
        out._op = '*'

        def _backward():
          self.grad += other.value * out.grad
          other.grad += self.value * out.grad
        
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other
    
    def __pow__(self, other):
        out = Node(self.value**other, (self,), f'**{other}')

        def _backward():
            self.grad += other * (self.value ** (other - 1)) * out.grad
        out._backward = _backward
        return out
      
    def tanh(self):
        out = Node(math.tanh(self.value), _children=(self,))
        out._op = 'tanh'

        def _backward():
          self.grad += out.grad * (1 - out.value ** 2)
        
        out._backward = _backward
        return out 

    def backward(self):
        sort = []
        def topo(root):
          if root == None:
            return
          for p in root._prev:
              topo(p)
          sort.append(root)
          return sort
        res = topo(self)

        self.grad = 1.0
        for n in reversed(res): 
          n._backward()
