"""Multimodal fusion model — PyTorch port of notebook's create_multimodal_model().

Notebook architecture:
    fingerprint_input → MobileNetV2(frozen) → 1280-d features
    left_iris_input   → IrisCNN(shared)      → 32-d features   ← same weights
    right_iris_input  → IrisCNN(shared)      → 32-d features   ← same weights
                                    ↓
                          Concatenate → 1344-d
                                    ↓
                        Dense(128, relu, l2=0.01)
                        Dropout(0.5)
                        Dense(num_classes, softmax)

Key: feature-level fusion (concatenation), NOT score-level fusion.
     Iris branch shares weights between left and right.
"""

import torch
import torch.nn as nn

from src.multimodal_biometrics.model.fingerprint_mobilenet import FingerprintMobileNet
from src.multimodal_biometrics.model.iris_cnn import IrisCNN


class MultimodalBiometricModel(nn.Module):
    """Complete multimodal biometric recognition model.

    Feature fusion via concatenation, matching the notebook exactly.
    """

    def __init__(
        self,
        num_classes: int,
        fp_pretrained: bool = True,
        fp_frozen: bool = True,
        classifier_units: int = 128,
        dropout: float = 0.5,
        l2_reg: float = 0.01,  # applied via weight_decay in optimizer
    ):
        super().__init__()

        # notebook: MobileNetV2 → 1280-d
        self.fingerprint_branch = FingerprintMobileNet(
            pretrained=fp_pretrained, frozen=fp_frozen,
        )

        # notebook: shared IrisCNN for left and right → 32-d each
        # SINGLE instance used for both = shared weights
        self.iris_branch = IrisCNN(in_channels=1)

        # notebook: Concatenate → 1280 + 32 + 32 = 1344
        # Dense(128, relu, l2=0.01) → Dropout(0.5) → Dense(N, softmax)
        self.classifier = nn.Sequential(
            nn.Linear(1280 + 32 + 32, classifier_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(classifier_units, num_classes),
        )

        self._l2_reg = l2_reg

    def forward(
        self,
        fingerprint: torch.Tensor,
        iris_left: torch.Tensor,
        iris_right: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with feature-level fusion.

        Args:
            fingerprint: (B, 3, 128, 128) RGB
            iris_left:   (B, 1, 64, 64) grayscale
            iris_right:  (B, 1, 64, 64) grayscale

        Returns:
            logits: (B, num_classes)
        """
        fp_feat = self.fingerprint_branch(fingerprint)      # (B, 1280)
        left_feat = self.iris_branch(iris_left)              # (B, 32) ← shared
        right_feat = self.iris_branch(iris_right)            # (B, 32) ← shared

        # notebook: Concatenate
        combined = torch.cat([fp_feat, left_feat, right_feat], dim=1)  # (B, 1344)

        return self.classifier(combined)

    def get_l2_reg_loss(self) -> torch.Tensor:
        """L2 regularization on classifier weights (notebook: l2=0.01)."""
        l2_loss = torch.tensor(0.0, device=next(self.parameters()).device)
        for name, param in self.classifier.named_parameters():
            if "weight" in name:
                l2_loss = l2_loss + torch.sum(param ** 2)
        return self._l2_reg * l2_loss
