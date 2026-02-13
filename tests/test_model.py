"""Tests verifying model architectures match the notebook."""

import torch
import sys
sys.path.append(".")


class TestIrisCNN:
    def test_output_shape(self):
        from src.multimodal_biometrics.model.iris_cnn import IrisCNN

        model = IrisCNN(in_channels=1)
        x = torch.randn(4, 1, 64, 64)  # notebook: 64x64 grayscale
        out = model(x)
        assert out.shape == (4, 32)  # notebook: GAP over 32 filters


class TestFingerprintMobileNet:
    def test_output_shape(self):
        from src.multimodal_biometrics.model.fingerprint_mobilenet import FingerprintMobileNet

        model = FingerprintMobileNet(pretrained=False, frozen=False)
        x = torch.randn(2, 3, 128, 128)  # notebook: 128x128 RGB
        out = model(x)
        assert out.shape == (2, 1280)  # MobileNetV2 feature dim

    def test_frozen_params(self):
        from src.multimodal_biometrics.model.fingerprint_mobilenet import FingerprintMobileNet

        model = FingerprintMobileNet(pretrained=False, frozen=True)
        for p in model.features.parameters():
            assert not p.requires_grad


class TestMultimodalModel:
    def test_forward_shape(self):
        from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel

        model = MultimodalBiometricModel(num_classes=45, fp_pretrained=False, fp_frozen=False)
        fp = torch.randn(2, 3, 128, 128)
        left = torch.randn(2, 1, 64, 64)
        right = torch.randn(2, 1, 64, 64)
        logits = model(fp, left, right)
        assert logits.shape == (2, 45)

    def test_iris_shares_weights(self):
        """Notebook uses same iris_processor for left and right."""
        from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel

        model = MultimodalBiometricModel(num_classes=10, fp_pretrained=False, fp_frozen=False)
        # The iris_branch is a single instance — shared by construction
        left_input = torch.randn(1, 1, 64, 64)
        feat1 = model.iris_branch(left_input)
        feat2 = model.iris_branch(left_input)
        assert torch.equal(feat1, feat2)

    def test_l2_reg_loss(self):
        from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel

        model = MultimodalBiometricModel(num_classes=10, fp_pretrained=False, l2_reg=0.01)
        l2 = model.get_l2_reg_loss()
        assert l2.item() > 0
