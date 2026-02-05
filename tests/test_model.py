"""Tests for model architectures."""

import torch
import pytest


class TestFingerprintCNN:
    def test_forward_shape(self):
        from src.model.fingerprint_cnn import FingerprintCNN

        model = FingerprintCNN(num_classes=10, in_channels=1)
        x = torch.randn(4, 1, 128, 128)
        out = model(x)
        assert out.shape == (4, 10)

    def test_extract_features(self):
        from src.model.fingerprint_cnn import FingerprintCNN

        model = FingerprintCNN(num_classes=10, in_channels=1)
        x = torch.randn(2, 1, 64, 64)
        features = model.extract_features(x)
        assert features.shape[0] == 2
        assert features.dim() == 2


class TestIrisResNet:
    def test_forward_shape(self):
        from src.model.iris_resnet import IrisResNet

        model = IrisResNet(num_classes=10, pretrained=False)
        x = torch.randn(4, 3, 128, 128)
        out = model(x)
        assert out.shape == (4, 10)


class TestFusionModel:
    def test_forward_outputs(self):
        from src.model.fusion import MultimodalFusionModel

        model = MultimodalFusionModel(
            num_classes=5,
            fingerprint_cfg={"in_channels": 1, "num_filters": [16, 32], "dropout": 0.1},
            iris_cfg={"in_channels": 3, "pretrained": False, "dropout": 0.1},
        )
        fp = torch.randn(2, 1, 64, 64)
        iris = torch.randn(2, 3, 64, 64)
        fused, fp_logits, iris_logits = model(fp, iris)

        assert fused.shape == (2, 5)
        assert fp_logits.shape == (2, 5)
        assert iris_logits.shape == (2, 5)
        # Fused scores should be valid probabilities
        assert torch.allclose(fused.sum(dim=1), torch.ones(2), atol=1e-5)
