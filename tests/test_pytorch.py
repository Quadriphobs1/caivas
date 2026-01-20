"""Test PyTorch installation and basic functionality."""

import pytest
import torch
import torch.nn as nn


def test_pytorch_available():
    """Test that PyTorch is installed."""
    assert torch.__version__ is not None


def test_tensor_creation():
    """Test basic tensor creation."""
    x = torch.randn(3, 3)
    assert x.shape == (3, 3)


def test_tensor_operations():
    """Test basic tensor operations."""
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

    # Addition
    c = a + b
    assert c[0, 0].item() == 6.0

    # Matrix multiplication
    d = torch.matmul(a, b)
    assert d.shape == (2, 2)


def test_simple_neural_network():
    """Test creating a simple neural network."""
    model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

    x = torch.randn(1, 10)
    output = model(x)

    assert output.shape == (1, 1)


def test_autograd():
    """Test automatic differentiation."""
    x = torch.tensor([2.0], requires_grad=True)
    y = x**2 + 3 * x + 1

    y.backward()

    # dy/dx = 2x + 3 = 2*2 + 3 = 7
    assert x.grad.item() == 7.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
