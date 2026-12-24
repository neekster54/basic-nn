import math
import pytest
from nn_scratch.basic.node import Node

def test_forward_add_and_mul():
    a = Node(2.0)
    b = Node(-3.0)

    assert (a * b + 10).value == 4.0
    assert (1 + a).value == 3.0
    assert (2 * a).value == 4.0


def test_backward_add_and_mul():
    a = Node(2.0)
    b = Node(-3.0)
    c = Node(10.0)

    out = a * b + c
    out.backward()

    assert out.grad == 1.0
    assert a.grad == -3.0  # d(out)/da = b
    assert b.grad == 2.0  # d(out)/db = a
    assert c.grad == 1.0  # d(out)/dc = 1


def test_backward_pow_and_tanh():
    x = Node(0.5)

    out = (x**2).tanh()
    out.backward()

    assert out.value == pytest.approx(math.tanh(0.25))
    assert x.grad == pytest.approx((1 - math.tanh(0.25) ** 2) * 2 * 0.5)
