"""PyTorch Dataset — loads from parquet cache if available, falls back to raw BMPs.

Data flow:
    1. If cache_dir has {fingerprint,iris_left,iris_right}.parquet → load pre-resized
       pixels from parquet (fast, no BMP I/O, no resize needed)
    2. Else → load raw BMPs from disk, apply resize transforms (original behavior)

Parquet stores already-resized uint8 pixel bytes (from Ray preprocessing), so
__getitem__ only needs to deserialize bytes → numpy → tensor. No PIL open, no resize.
"""

import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.multimodal_biometrics.data.parquet_cache import cache_exists, load_modality_cache

logger = logging.getLogger(__name__)

VALID_EXT = {".bmp", ".BMP"}


def get_fingerprint_transform(size: tuple[int, int] = (128, 128)) -> transforms.Compose:
    """RGB, resize to 128x128, normalize to [0,1]."""
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),  # [0,255] → [0,1], HWC→CHW
    ])


def get_iris_transform(size: tuple[int, int] = (64, 64)) -> transforms.Compose:
    """grayscale, resize to 64x64, normalize to [0,1]."""
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
    ])


class MultimodalBiometricDataset(Dataset):
    """One sample per person, three modalities.

    Supports two loading modes:
        - Cached: reads pre-resized pixels from parquet (after Ray preprocessing)
        - Raw:    reads BMP files from disk and applies resize transforms

    Args:
        raw_dir:    Path to raw dataset (always required for discovery/fallback).
        cache_dir:  Path to parquet cache directory. If cache exists, it's used.
        num_people: Number of persons (1..num_people).
        fp_size:    Fingerprint target size (used only in raw mode).
        iris_size:  Iris target size (used only in raw mode).
        indices:    Optional subset indices for train/val split.
    """

    def __init__(
        self,
        raw_dir: str,
        num_people: int = 45,
        fp_size: tuple[int, int] = (128, 128),
        iris_size: tuple[int, int] = (64, 64),
        indices: list[int] | None = None,
        cache_dir: str | None = None,
    ):
        self.fp_transform = get_fingerprint_transform(fp_size)
        self.iris_transform = get_iris_transform(iris_size)
        self.samples: list[dict] = []
        self.use_cache = False

        # Try loading from parquet cache first
        if cache_dir and cache_exists(cache_dir):
            self._load_from_cache(cache_dir, num_people)
            self.use_cache = True
            logger.info(f"Using parquet cache from {cache_dir} ({len(self.samples)} persons)")
        else:
            self._load_from_raw(raw_dir, num_people)
            if cache_dir:
                logger.info(f"Parquet cache not found at {cache_dir}, loading from raw BMPs")

        # Apply index filter for train/val split
        if indices is not None:
            self.samples = [self.samples[i] for i in indices]

    # ── Cache loading ────────────────────────────────────────────────────────

    def _load_from_cache(self, cache_dir: str, num_people: int) -> None:
        """Load pre-resized pixels from parquet files.

        Parquet schema: person_id (int), path (str), pixels (bytes), shape (list[int])
        Preprocessing already resized to target size, so no transforms needed.
        """
        fp_cache = load_modality_cache(f"{cache_dir}/fingerprint.parquet")
        left_cache = load_modality_cache(f"{cache_dir}/iris_left.parquet")
        right_cache = load_modality_cache(f"{cache_dir}/iris_right.parquet")

        for person_id in range(num_people):
            if person_id not in fp_cache or person_id not in left_cache or person_id not in right_cache:
                continue

            self.samples.append({
                "fingerprint_cache": fp_cache[person_id],   # {pixels, shape, path}
                "iris_left_cache": left_cache[person_id],
                "iris_right_cache": right_cache[person_id],
                "label": person_id,  # parquet person_ids are already zero-based
            })

    # ── Raw BMP loading ──────────────────────────────────────────────────────

    def _first_bmp(self, directory: Path) -> str | None:
        """Return first BMP file path — matches notebook's files[0]."""
        if not directory.exists():
            return None
        bmps = sorted(f for f in directory.iterdir() if f.suffix in VALID_EXT)
        return str(bmps[0]) if bmps else None

    def _load_from_raw(self, raw_dir: str, num_people: int) -> None:
        """Load file paths from raw BMP dataset (original behavior)."""
        raw_path = Path(raw_dir)
        if not raw_path.exists():
            raise FileNotFoundError(f"Dataset not found: {raw_dir}")

        for person_id in range(1, num_people + 1):
            person_path = raw_path / str(person_id)
            if not person_path.exists():
                continue

            fp_path = self._first_bmp(person_path / "Fingerprint")
            left_path = self._first_bmp(person_path / "left")
            right_path = self._first_bmp(person_path / "right")

            if not all([fp_path, left_path, right_path]):
                logger.warning(f"Skipping person {person_id}: missing modality")
                continue

            self.samples.append({
                "fingerprint": fp_path,
                "iris_left": left_path,
                "iris_right": right_path,
                "label": person_id - 1,
            })

        logger.info(f"Loaded {len(self.samples)} persons with complete data")

    # ── Properties ───────────────────────────────────────────────────────────

    @property
    def num_classes(self) -> int:
        if not self.samples:
            return 0
        return max(s["label"] for s in self.samples) + 1

    def __len__(self) -> int:
        return len(self.samples)

    # ── __getitem__ ──────────────────────────────────────────────────────────

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        s = self.samples[idx]

        if self.use_cache:
            return self._getitem_cached(s)
        else:
            return self._getitem_raw(s)

    def _getitem_cached(self, s: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Load from parquet cache — pixels are already resized uint8 bytes.

        Fingerprint: bytes → numpy (H, W, 3) → ToTensor → (3, H, W) float [0,1]
        Iris:        bytes → numpy (H, W)     → ToTensor → (1, H, W) float [0,1]
        """
        # Fingerprint — RGB, shape = [H, W, 3]
        fp_rec = s["fingerprint_cache"]
        fp_arr = np.frombuffer(fp_rec["pixels"], dtype=np.uint8).reshape(fp_rec["shape"])
        fp_tensor = torch.from_numpy(fp_arr.copy()).permute(2, 0, 1).float() / 255.0  # (3, H, W)

        # Left iris — grayscale, shape = [H, W]
        left_rec = s["iris_left_cache"]
        left_arr = np.frombuffer(left_rec["pixels"], dtype=np.uint8).reshape(left_rec["shape"])
        left_tensor = torch.from_numpy(left_arr.copy()).unsqueeze(0).float() / 255.0  # (1, H, W)

        # Right iris — grayscale, shape = [H, W]
        right_rec = s["iris_right_cache"]
        right_arr = np.frombuffer(right_rec["pixels"], dtype=np.uint8).reshape(right_rec["shape"])
        right_tensor = torch.from_numpy(right_arr.copy()).unsqueeze(0).float() / 255.0  # (1, H, W)

        return fp_tensor, left_tensor, right_tensor, s["label"]

    def _getitem_raw(self, s: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Load from raw BMP files with transforms (original behavior)."""
        fp = self.fp_transform(Image.open(s["fingerprint"]).convert("RGB"))
        left = self.iris_transform(Image.open(s["iris_left"]).convert("L"))
        right = self.iris_transform(Image.open(s["iris_right"]).convert("L"))
        return fp, left, right, s["label"]


def create_train_val_split(
    dataset: MultimodalBiometricDataset,
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split sample indices into train/val."""
    n = len(dataset)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n).tolist()
    split = int(n * (1 - val_split))
    return indices[:split], indices[split:]
