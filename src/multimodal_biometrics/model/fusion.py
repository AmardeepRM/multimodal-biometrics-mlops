"""Score-level fusion for multimodal biometric recognition.

Combines softmax outputs from fingerprint and iris branches
via weighted averaging. Simple, effective, and modular.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.fingerprint_cnn import FingerprintCNN
from src.model.iris_resnet import IrisResNet


class MultimodalFusionModel(nn.Module):
    """Multimodal biometric model with score-level fusion.

    Runs fingerprint and iris branches independently, then
    fuses their softmax scores with configurable weights.
    """

    def __init__(
        self,
        num_classes: int,
        fingerprint_cfg: dict,
        iris_cfg: dict,
        weight_fingerprint: float = 0.5,
        weight_iris: float = 0.5,
    ):
        super().__init__()
        self.fingerprint_branch = FingerprintCNN(
            num_classes=num_classes,
            in_channels=fingerprint_cfg.get("in_channels", 1),
            num_filters=fingerprint_cfg.get("num_filters", [32, 64, 128]),
            dropout=fingerprint_cfg.get("dropout", 0.3),
        )
        self.iris_branch = IrisResNet(
            num_classes=num_classes,
            in_channels=iris_cfg.get("in_channels", 3),
            pretrained=iris_cfg.get("pretrained", True),
            dropout=iris_cfg.get("dropout", 0.3),
        )
        self.w_fp = weight_fingerprint
        self.w_iris = weight_iris

    def forward(
        self, fingerprint: torch.Tensor, iris: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with score fusion.

        Args:
            fingerprint: (B, 1, H, W) grayscale fingerprint images.
            iris: (B, 3, H, W) RGB iris images.

        Returns:
            fused_scores: (B, C) weighted average of softmax scores.
            fp_logits: (B, C) raw fingerprint logits (for per-branch loss).
            iris_logits: (B, C) raw iris logits (for per-branch loss).
        """
        fp_logits = self.fingerprint_branch(fingerprint)
        iris_logits = self.iris_branch(iris)

        fp_scores = F.softmax(fp_logits, dim=1)
        iris_scores = F.softmax(iris_logits, dim=1)

        fused = self.w_fp * fp_scores + self.w_iris * iris_scores
        return fused, fp_logits, iris_logits
