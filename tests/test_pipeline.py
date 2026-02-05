"""Tests for training and inference pipelines."""

import tempfile
from pathlib import Path

import numpy as np
import torch
import pytest
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import BiometricDataset
from src.model.fusion import MultimodalFusionModel
from src.utils.metrics import compute_metrics
from src.utils.seed import set_seed


def _create_dummy_dataset(root: Path, num_subjects: int = 3, num_samples: int = 2) -> None:
    for i in range(num_subjects):
        subject_dir = root / f"{i:03d}"
        subject_dir.mkdir(parents=True)
        for j in range(num_samples):
            fp = Image.fromarray(np.random.randint(0, 255, (64, 64), dtype=np.uint8), mode="L")
            fp.save(subject_dir / f"fingerprint_{j}.png")
            iris = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8), mode="RGB")
            iris.save(subject_dir / f"iris_{j}.png")


class TestMetrics:
    def test_compute_metrics(self):
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 2, 0, 2])
        result = compute_metrics(y_true, y_pred)
        assert 0.0 <= result.accuracy <= 1.0
        assert result.accuracy == 0.8

    def test_metrics_str(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        result = compute_metrics(y_true, y_pred)
        assert "1.0000" in str(result)


class TestSeed:
    def test_reproducibility(self):
        set_seed(42)
        a = torch.randn(5)
        set_seed(42)
        b = torch.randn(5)
        assert torch.equal(a, b)


class TestTrainerIntegration:
    def test_single_training_step(self):
        from src.pipeline.trainer import Trainer

        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            _create_dummy_dataset(data_dir, num_subjects=3, num_samples=4)

            train_ds = BiometricDataset(str(data_dir), image_size=32, split="train", val_split=0.25)
            val_ds = BiometricDataset(str(data_dir), image_size=32, split="val", val_split=0.25)

            train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=4)

            model = MultimodalFusionModel(
                num_classes=train_ds.num_classes,
                fingerprint_cfg={"in_channels": 1, "num_filters": [8, 16], "dropout": 0.1},
                iris_cfg={"in_channels": 3, "pretrained": False, "dropout": 0.1},
            )

            ckpt_dir = Path(tmpdir) / "checkpoints"
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                use_amp=False,
                checkpoint_dir=str(ckpt_dir),
            )

            loss = trainer.train_epoch(1)
            assert isinstance(loss, float)
            assert loss > 0

            val_loss, val_acc = trainer.validate()
            assert isinstance(val_acc, float)
