"""Inference pipeline — load checkpoint, predict from image triplets."""

import logging
from pathlib import Path

import torch
from PIL import Image

from src.multimodal_biometrics.data.dataset import get_fingerprint_transform, get_iris_transform
from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel

logger = logging.getLogger(__name__)

VALID_EXT = {".bmp", ".BMP"}


class Predictor:
    """Load trained model and predict subject identity."""

    def __init__(
        self,
        checkpoint_path: str,
        num_classes: int,
        fp_size: tuple[int, int] = (128, 128),
        iris_size: tuple[int, int] = (64, 64),
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = MultimodalBiometricModel(
            num_classes=num_classes, fp_pretrained=False, fp_frozen=False,
        )
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.fp_transform = get_fingerprint_transform(fp_size)
        self.iris_transform = get_iris_transform(iris_size)

        logger.info(f"Loaded checkpoint: epoch={ckpt.get('epoch')}, acc={ckpt.get('val_acc')}")

    @torch.no_grad()
    def predict(
        self, fingerprint_path: str, iris_left_path: str, iris_right_path: str,
    ) -> dict:
        """Predict from a single (fingerprint, left_iris, right_iris) triplet."""
        fp = self.fp_transform(Image.open(fingerprint_path).convert("RGB")).unsqueeze(0)
        left = self.iris_transform(Image.open(iris_left_path).convert("L")).unsqueeze(0)
        right = self.iris_transform(Image.open(iris_right_path).convert("L")).unsqueeze(0)

        logits = self.model(
            fp.to(self.device), left.to(self.device), right.to(self.device),
        )
        probs = torch.softmax(logits, dim=1).squeeze(0)
        confidence, predicted = probs.max(dim=0)

        return {
            "predicted_class": predicted.item(),
            "confidence": confidence.item(),
            "scores": probs.cpu().numpy(),
        }

    @torch.no_grad()
    def predict_subject_dir(self, subject_dir: str) -> dict | None:
        """Predict using first BMP found in each subfolder (mirrors notebook)."""
        path = Path(subject_dir)

        def first_bmp(subdir: str) -> str | None:
            d = path / subdir
            if not d.exists():
                return None
            bmps = sorted(f for f in d.iterdir() if f.suffix in VALID_EXT)
            return str(bmps[0]) if bmps else None

        fp = first_bmp("Fingerprint")
        left = first_bmp("left")
        right = first_bmp("right")

        if not all([fp, left, right]):
            logger.warning(f"Missing modality in {subject_dir}")
            return None

        return self.predict(fp, left, right)
