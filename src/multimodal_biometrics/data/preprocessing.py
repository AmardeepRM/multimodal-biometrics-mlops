"""Ray-based parallel preprocessing.

Mirrors the notebook's load_image() and load_all_data() logic,
but parallelized across CPU cores using Ray.

Notebook loads ONE image per modality per person (first BMP found):
    - Fingerprint: 128x128 RGB
    - Left iris:   64x64 grayscale
    - Right iris:  64x64 grayscale
"""

import logging
import time
from pathlib import Path

import numpy as np
import ray
from PIL import Image

logger = logging.getLogger(__name__)

VALID_EXTENSIONS = {".bmp", ".BMP"}


# ── Ray remote tasks ─────────────────────────────────────────────────────────


@ray.remote
def process_fingerprints_batch(
    person_dirs: list[str], target_size: tuple[int, int]
) -> list[dict | None]:
    """Load first fingerprint BMP per person, resize to RGB.

    Matches notebook: load_img(files[0], color_mode='rgb', target_size=size)
    """
    results = []
    for person_dir in person_dirs:
        fp_dir = Path(person_dir) / "Fingerprint"
        if not fp_dir.exists():
            results.append(None)
            continue
        bmps = sorted(f for f in fp_dir.iterdir() if f.suffix in VALID_EXTENSIONS)
        if not bmps:
            results.append(None)
            continue
        try:
            img = Image.open(bmps[0]).convert("RGB")
            img = img.resize(target_size, Image.BILINEAR)
            arr = np.array(img, dtype=np.uint8)
            results.append({"pixels": arr.tobytes(), "shape": list(arr.shape), "path": str(bmps[0])})
        except Exception:
            results.append(None)
    return results


@ray.remote
def process_iris_batch(
    person_dirs: list[str], subfolder: str, target_size: tuple[int, int]
) -> list[dict | None]:
    """Load first iris BMP per person, resize to grayscale.

    Matches notebook: load_img(files[0], color_mode='grayscale', target_size=size)
    """
    results = []
    for person_dir in person_dirs:
        iris_dir = Path(person_dir) / subfolder
        if not iris_dir.exists():
            results.append(None)
            continue
        bmps = sorted(f for f in iris_dir.iterdir() if f.suffix in VALID_EXTENSIONS)
        if not bmps:
            results.append(None)
            continue
        try:
            img = Image.open(bmps[0]).convert("L")
            img = img.resize(target_size, Image.BILINEAR)
            arr = np.array(img, dtype=np.uint8)
            results.append({"pixels": arr.tobytes(), "shape": list(arr.shape), "path": str(bmps[0])})
        except Exception:
            results.append(None)
    return results


# ── Public API ───────────────────────────────────────────────────────────────


def discover_person_dirs(raw_dir: str, num_people: int = 45) -> list[str]:
    """Return sorted list of person directories (1..num_people).

    Matches notebook: for person_id in range(1, num_people + 1)
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found: {raw_dir}")
    dirs = []
    for pid in range(1, num_people + 1):
        p = raw_path / str(pid)
        if p.exists():
            dirs.append(str(p))
    logger.info(f"Found {len(dirs)}/{num_people} person directories")
    return dirs


def preprocess_all_parallel(
    person_dirs: list[str],
    fp_size: tuple[int, int] = (128, 128),
    iris_size: tuple[int, int] = (64, 64),
    num_cpus: int = 4,
    batch_size: int = 16,
) -> dict[str, list]:
    """Preprocess all modalities in parallel using Ray.

    Splits person_dirs into batches, processes fingerprint / left / right
    concurrently across Ray workers.

    Returns:
        {
            "fingerprint": [dict | None, ...],  # one per person
            "iris_left":   [dict | None, ...],
            "iris_right":  [dict | None, ...],
        }
    """
    if not ray.is_initialized():
        ray.init(num_cpus=num_cpus, log_to_driver=False)

    batches = [person_dirs[i : i + batch_size] for i in range(0, len(person_dirs), batch_size)]

    logger.info(
        f"Ray preprocessing: {len(person_dirs)} persons, "
        f"{len(batches)} batches, {num_cpus} workers"
    )
    start = time.time()

    # Submit all three modalities in parallel
    fp_futures = [process_fingerprints_batch.remote(b, fp_size) for b in batches]
    left_futures = [process_iris_batch.remote(b, "left", iris_size) for b in batches]
    right_futures = [process_iris_batch.remote(b, "right", iris_size) for b in batches]

    fp_results = [item for batch in ray.get(fp_futures) for item in batch]
    left_results = [item for batch in ray.get(left_futures) for item in batch]
    right_results = [item for batch in ray.get(right_futures) for item in batch]

    elapsed = time.time() - start
    valid = sum(1 for f, l, r in zip(fp_results, left_results, right_results) if f and l and r)
    logger.info(f"Preprocessed {valid}/{len(person_dirs)} complete triplets in {elapsed:.2f}s")

    return {"fingerprint": fp_results, "iris_left": left_results, "iris_right": right_results}
