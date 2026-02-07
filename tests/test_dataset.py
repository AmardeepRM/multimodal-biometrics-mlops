"""Tests for dataset and preprocessing."""

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def _make_dataset(root: Path, n: int = 3) -> None:
    """Create fake dataset matching real structure."""
    for i in range(1, n + 1):
        for d in ["Fingerprint", "left", "right"]:
            (root / str(i) / d).mkdir(parents=True)
        Image.fromarray(np.random.randint(0, 255, (96, 103, 3), dtype=np.uint8)).save(
            root / str(i) / "Fingerprint" / f"{i}__M_finger.BMP"
        )
        Image.fromarray(np.random.randint(0, 255, (64, 64), dtype=np.uint8), mode="L").save(
            root / str(i) / "left" / "aeval1.bmp"
        )
        Image.fromarray(np.random.randint(0, 255, (64, 64), dtype=np.uint8), mode="L").save(
            root / str(i) / "right" / "aevar1.bmp"
        )


class TestMultimodalDataset:
    def test_loads_correct_shapes(self):
        from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_dataset(root)
            ds = MultimodalBiometricDataset(str(root), num_people=3, fp_size=(32, 32), iris_size=(16, 16))
            assert len(ds) == 3
            assert ds.num_classes == 3

            fp, left, right, label = ds[0]
            assert fp.shape == (3, 32, 32)     # RGB fingerprint
            assert left.shape == (1, 16, 16)   # grayscale iris
            assert right.shape == (1, 16, 16)  # grayscale iris
            assert label == 0                   # zero-based

    def test_skips_missing_modality(self):
        from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_dataset(root, n=2)
            # Remove iris for person 2
            (root / "2" / "left" / "aeval1.bmp").unlink()
            ds = MultimodalBiometricDataset(str(root), num_people=2, fp_size=(32, 32), iris_size=(16, 16))
            assert len(ds) == 1  # only person 1 loaded

    def test_train_val_split(self):
        from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset, create_train_val_split

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_dataset(root, n=10)
            ds = MultimodalBiometricDataset(str(root), num_people=10, fp_size=(32, 32), iris_size=(16, 16))
            train_idx, val_idx = create_train_val_split(ds, val_split=0.2)
            assert len(train_idx) + len(val_idx) == 10
            assert len(val_idx) == 2


class TestPreprocessing:
    def test_discover_person_dirs(self):
        from src.multimodal_biometrics.data.preprocessing import discover_person_dirs

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_dataset(root, n=5)
            dirs = discover_person_dirs(str(root), num_people=5)
            assert len(dirs) == 5
