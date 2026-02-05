"""Iris ResNet branch.

Uses a pretrained ResNet18 backbone for iris texture feature
extraction. The final FC layer is replaced for our classification task.
"""

import torch
import torch.nn as nn
from torchvision import models


class IrisResNet(nn.Module):
    """ResNet18-based model for iris recognition.

    Uses pretrained ImageNet weights for transfer learning.
    Replaces final FC for num_classes output.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        # Adjust first conv if input channels differ
        if in_channels != 3:
            self.backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes),
        )
        self._num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return feature vector before classifier (for fusion)."""
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        return x.view(x.size(0), -1)
