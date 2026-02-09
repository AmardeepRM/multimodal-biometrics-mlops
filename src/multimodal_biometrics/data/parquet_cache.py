"""PyArrow parquet caching for preprocessed images.

Stores preprocessed (resized) image bytes so we skip raw BMP I/O
on subsequent runs. One parquet file per modality.
"""

import logging
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

SCHEMA = pa.schema([
    ("person_id", pa.int32()),
    ("path", pa.string()),
    ("pixels", pa.binary()),
    ("shape", pa.list_(pa.int32())),
])


def save_modality_cache(
    records: list[dict | None], person_ids: list[int], output_path: str
) -> None:
    """Save preprocessed modality data to parquet.

    Args:
        records: List of {path, pixels, shape} dicts (or None for missing).
        person_ids: Corresponding person IDs.
        output_path: Destination parquet file.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    rows = {"person_id": [], "path": [], "pixels": [], "shape": []}
    for pid, rec in zip(person_ids, records):
        if rec is None:
            continue
        rows["person_id"].append(pid)
        rows["path"].append(rec["path"])
        rows["pixels"].append(rec["pixels"])
        rows["shape"].append(rec["shape"])
    table = pa.table(rows, schema=SCHEMA)
    pq.write_table(table, output_path, compression="snappy")
    logger.info(f"Cached {table.num_rows} records → {output_path}")


def load_modality_cache(parquet_path: str) -> dict[int, dict]:
    """Load parquet cache, indexed by person_id."""
    table = pq.read_table(parquet_path)
    cols = table.to_pydict()
    result = {}
    for i in range(table.num_rows):
        result[cols["person_id"][i]] = {
            "path": cols["path"][i],
            "pixels": cols["pixels"][i],
            "shape": cols["shape"][i],
        }
    logger.info(f"Loaded {len(result)} records ← {parquet_path}")
    return result


def cache_exists(cache_dir: str) -> bool:
    p = Path(cache_dir)
    return all(
        (p / f"{m}.parquet").exists()
        for m in ["fingerprint", "iris_left", "iris_right"]
    )
