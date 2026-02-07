"""Iris CNN branch — PyTorch port of notebook's create_iris_branch().

Notebook Keras architecture:
    Input(64, 64, 1)
    Conv2D(16, 3x3, relu)
    MaxPooling2D
    Conv2D(32, 3x3, relu)
    MaxPooling2D
    GlobalAveragePooling2D
    → 32-d feature vector

Shared weights for left and right iris (same model instance).
"""

import torch
import torch.nn as nn


class IrisCNN(nn.Module):
    """Small CNN for iris feature extraction.

    Output: 32-dimensional feature vector (from GAP over 32 filters).
    """

    def __init__(self, in_channels: int = 1):
        super().__init__()
        self.features = nn.Sequential(
            # notebook: Conv2D(16, (3,3), activation='relu')
            nn.Conv2d(in_channels, 16, kernel_size=3),
            nn.ReLU(inplace=True),
            # notebook: MaxPooling2D
            nn.MaxPool2d(2),
            # notebook: Conv2D(32, (3,3), activation='relu')
            nn.Conv2d(16, 32, kernel_size=3),
            nn.ReLU(inplace=True),
            # notebook: MaxPooling2D
            nn.MaxPool2d(2),
        )
        # notebook: GlobalAveragePooling2D
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 32) feature vector."""
        x = self.features(x)
        x = self.gap(x)
        return x.view(x.size(0), -1)
