"""Feedforward neural network for robotics sensor classification."""

import torch
from torch import nn


class SensorClassifier(nn.Module):
    """A small MLP for tabular IMU-like sensor data."""

    def __init__(self, input_features: int = 6, num_classes: int = 4) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
