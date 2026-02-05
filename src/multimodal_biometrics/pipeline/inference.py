"""Inference pipeline for multimodal biometric recognition."""

import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.model.fusion import MultimodalFusionModel

logger = logging.getLogger(__name__)


class Predictor:
    """Run inference using a trained multimodal fusion model.

    Loads a checkpoint and predicts subject identity from
    paired fingerprint + iris images.
    """

    def __init__(
        self,
        checkpoint_path: str,
        num_classes: int,
        fingerprint_cfg: dict,
        iris_cfg: dict,
        fusion_cfg: dict,
        image_size: int = 128,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size

        self.model = MultimodalFusionModel(
            num_classes=num_classes,
            fingerprint_cfg=fingerprint_cfg,
            iris_cfg=iris_cfg,
            weight_fingerprint=fusion_cfg.get("weight_fingerprint", 0.5),
            weight_iris=fusion_cfg.get("weight_iris", 0.5),
        )
        self._load_checkpoint(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

        self._fp_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        self._iris_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(
            f"Loaded checkpoint from {path} "
            f"(epoch={checkpoint.get('epoch', '?')}, "
            f"val_acc={checkpoint.get('val_acc', '?')})"
        )

    @torch.no_grad()
    def predict(
        self, fingerprint_path: str, iris_path: str
    ) -> dict[str, any]:
        """Predict subject identity from a fingerprint + iris pair.

        Returns:
            Dict with 'predicted_class', 'confidence', and 'scores'.
        """
        fp_img = Image.open(fingerprint_path).convert("RGB")
        iris_img = Image.open(iris_path).convert("RGB")

        fp_tensor = self._fp_transform(fp_img).unsqueeze(0).to(self.device)
        iris_tensor = self._iris_transform(iris_img).unsqueeze(0).to(self.device)

        fused_scores, _, _ = self.model(fp_tensor, iris_tensor)
        probs = F.softmax(fused_scores, dim=1)
        confidence, predicted = probs.max(dim=1)

        return {
            "predicted_class": predicted.item(),
            "confidence": confidence.item(),
            "scores": probs.squeeze(0).cpu().numpy(),
        }

    @torch.no_grad()
    def predict_batch(
        self,
        fingerprint_paths: list[str],
        iris_paths: list[str],
    ) -> list[dict]:
        """Predict for a batch of pairs."""
        results = []
        for fp_path, iris_path in zip(fingerprint_paths, iris_paths):
            results.append(self.predict(fp_path, iris_path))
        return results

    @torch.no_grad()
    def predict_subject_dir(self, subject_dir: str) -> list[dict]:
        """Predict all image pairs found in a subject directory."""
        path = Path(subject_dir)
        fp_files = sorted(
            [f for f in path.iterdir() if "finger" in f.name.lower()]
        )
        iris_files = sorted(
            [f for f in path.iterdir() if "iris" in f.name.lower()]
        )

        n = min(len(fp_files), len(iris_files))
        if n == 0:
            logger.warning(f"No valid pairs found in {subject_dir}")
            return []

        return self.predict_batch(
            [str(f) for f in fp_files[:n]],
            [str(f) for f in iris_files[:n]],
        )
