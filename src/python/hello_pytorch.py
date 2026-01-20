"""
Example PyTorch script to verify installation.
Run with: python src/python/hello_pytorch.py
"""

import torch
import torch.nn as nn


def check_pytorch():
    """Check PyTorch installation and basic functionality."""
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create a simple tensor
    x = torch.randn(3, 3)
    print(f"\nRandom tensor:\n{x}")

    # Simple neural network
    model = nn.Sequential(
        nn.Linear(10, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

    # Forward pass with random input
    sample_input = torch.randn(1, 10)
    output = model(sample_input)
    print(f"\nSimple NN output: {output.item():.4f}")

    print("\nPyTorch is working correctly!")


if __name__ == "__main__":
    check_pytorch()
