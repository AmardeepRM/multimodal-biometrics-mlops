"""Tests for dataset and data loading."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _create_dummy_dataset(root: Path, num_subjects: int = 3, num_samples: int = 2) -> None:
    """Create a minimal fake dataset for testing."""
    for i in range(num_subjects):
        subject_dir = root / f"{i:03d}"
        subject_dir.mkdir(parents=True)
        for j in range(num_samples):
            # Fingerprint (grayscale-like)
            fp = Image.fromarray(np.random.randint(0, 255, (64, 64), dtype=np.uint8), mode="L")
            fp.save(subject_dir / f"fingerprint_{j}.png")
            # Iris (RGB)
            iris = Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8), mode="RGB")
            iris.save(subject_dir / f"iris_{j}.png")


class TestBiometricDataset:
    def test_dataset_loads(self):
        from src.data.dataset import BiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            _create_dummy_dataset(Path(tmpdir), num_subjects=3, num_samples=2)
            ds = BiometricDataset(tmpdir, image_size=32, split="train", val_split=0.2)
            assert len(ds) > 0
            assert ds.num_classes == 3

    def test_dataset_returns_correct_shapes(self):
        from src.data.dataset import BiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            _create_dummy_dataset(Path(tmpdir))
            ds = BiometricDataset(tmpdir, image_size=32, split="train", val_split=0.0)
            fp, iris, label = ds[0]
            assert fp.shape == (1, 32, 32)
            assert iris.shape == (3, 32, 32)
            assert isinstance(label, int)

    def test_train_val_split(self):
        from src.data.dataset import BiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            _create_dummy_dataset(Path(tmpdir), num_subjects=5, num_samples=4)
            train_ds = BiometricDataset(tmpdir, image_size=32, split="train", val_split=0.2)
            val_ds = BiometricDataset(tmpdir, image_size=32, split="val", val_split=0.2)
            total = len(train_ds) + len(val_ds)
            assert total == 20  # 5 subjects * 4 samples


class TestPreprocessing:
    def test_discover_images(self):
        from src.data.preprocessing import discover_images

        with tempfile.TemporaryDirectory() as tmpdir:
            _create_dummy_dataset(Path(tmpdir))
            result = discover_images(tmpdir)
            assert "fingerprint" in result
            assert "iris" in result
            assert len(result["fingerprint"]) == 6  # 3 subjects * 2 samples
            assert len(result["iris"]) == 6
