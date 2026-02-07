"""Fingerprint branch — PyTorch port of notebook's MobileNetV2 setup.

Notebook:
    MobileNetV2(input_shape=(128,128,3), include_top=False,
                weights='imagenet', pooling='avg')
    base_model.trainable = False  # freeze all weights

Output: 1280-d feature vector (MobileNetV2 avg-pooled).
"""

import torch
import torch.nn as nn
from torchvision import models


class FingerprintMobileNet(nn.Module):
    """MobileNetV2 feature extractor for fingerprints.

    Pretrained on ImageNet, frozen weights, global average pooling.
    Output: 1280-dimensional feature vector.
    """

    def __init__(self, pretrained: bool = True, frozen: bool = True):
        super().__init__()

        # notebook: MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)

        # Remove classifier, keep features
        self.features = backbone.features  # conv layers
        self.pool = nn.AdaptiveAvgPool2d(1)  # notebook: pooling='avg'

        # notebook: base_model.trainable = False
        if frozen:
            for param in self.features.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 1280) feature vector."""
        x = self.features(x)
        x = self.pool(x)
        return x.view(x.size(0), -1)
