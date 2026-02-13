"""Tests for dataset and preprocessing."""

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import sys
sys.path.append(".")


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


class TestCachedDataset:
    """Test that dataset correctly loads from parquet cache when available."""

    def _make_parquet_cache(self, cache_dir: Path, n: int = 3) -> None:
        """Create fake parquet cache matching what Ray preprocessing produces."""
        from src.multimodal_biometrics.data.parquet_cache import save_modality_cache

        fp_records, left_records, right_records = [], [], []
        for i in range(n):
            # Fingerprint: 32x32 RGB (already resized)
            fp_arr = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
            fp_records.append({"pixels": fp_arr.tobytes(), "shape": list(fp_arr.shape), "path": f"fake/{i}/fp.bmp"})

            # Iris: 16x16 grayscale (already resized)
            left_arr = np.random.randint(0, 255, (16, 16), dtype=np.uint8)
            left_records.append({"pixels": left_arr.tobytes(), "shape": list(left_arr.shape), "path": f"fake/{i}/left.bmp"})

            right_arr = np.random.randint(0, 255, (16, 16), dtype=np.uint8)
            right_records.append({"pixels": right_arr.tobytes(), "shape": list(right_arr.shape), "path": f"fake/{i}/right.bmp"})

        person_ids = list(range(n))
        save_modality_cache(fp_records, person_ids, str(cache_dir / "fingerprint.parquet"))
        save_modality_cache(left_records, person_ids, str(cache_dir / "iris_left.parquet"))
        save_modality_cache(right_records, person_ids, str(cache_dir / "iris_right.parquet"))

    def test_loads_from_cache(self):
        from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "raw"
            cache = Path(tmpdir) / "cache"
            _make_dataset(root, n=3)
            self._make_parquet_cache(cache, n=3)

            ds = MultimodalBiometricDataset(
                str(root), num_people=3, fp_size=(32, 32), iris_size=(16, 16),
                cache_dir=str(cache),
            )
            assert ds.use_cache is True
            assert len(ds) == 3

            fp, left, right, label = ds[0]
            assert fp.shape == (3, 32, 32)
            assert left.shape == (1, 16, 16)
            assert right.shape == (1, 16, 16)
            assert 0.0 <= fp.min() and fp.max() <= 1.0  # normalized to [0,1]

    def test_falls_back_to_raw_when_no_cache(self):
        from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_dataset(root, n=3)

            ds = MultimodalBiometricDataset(
                str(root), num_people=3, fp_size=(32, 32), iris_size=(16, 16),
                cache_dir="/nonexistent/cache",
            )
            assert ds.use_cache is False
            assert len(ds) == 3

    def test_cached_and_raw_produce_same_labels(self):
        from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "raw"
            cache = Path(tmpdir) / "cache"
            _make_dataset(root, n=3)
            self._make_parquet_cache(cache, n=3)

            ds_raw = MultimodalBiometricDataset(str(root), num_people=3, fp_size=(32, 32), iris_size=(16, 16))
            ds_cached = MultimodalBiometricDataset(
                str(root), num_people=3, fp_size=(32, 32), iris_size=(16, 16),
                cache_dir=str(cache),
            )

            raw_labels = [ds_raw[i][3] for i in range(len(ds_raw))]
            cached_labels = [ds_cached[i][3] for i in range(len(ds_cached))]
            assert raw_labels == cached_labels
