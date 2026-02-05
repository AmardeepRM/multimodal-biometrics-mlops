"""Fingerprint CNN branch.

Lightweight CNN designed for fingerprint ridge pattern extraction.
Uses small kernels to capture fine-grained edge features.
"""

import torch
import torch.nn as nn


class FingerprintCNN(nn.Module):
    """Custom CNN for fingerprint feature extraction and classification.

    Architecture: 3 conv blocks → global avg pool → FC classifier.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 1,
        num_filters: list[int] | None = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        if num_filters is None:
            num_filters = [32, 64, 128]

        layers: list[nn.Module] = []
        prev_channels = in_channels

        for n_filters in num_filters:
            layers.extend([
                nn.Conv2d(prev_channels, n_filters, kernel_size=3, padding=1),
                nn.BatchNorm2d(n_filters),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            prev_channels = n_filters

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_filters[-1], 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature vector before classifier (for fusion)."""
        x = self.features(x)
        x = self.pool(x)
        return x.view(x.size(0), -1)
