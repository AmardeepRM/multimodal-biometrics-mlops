"""Preprocess raw biometric images using Ray parallelism and cache to parquet."""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.data.parquet_cache import cache_exists, save_to_parquet
from src.data.preprocessing import discover_images, preprocess_parallel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    cache_dir = cfg.data.cache_dir

    if cache_exists(cache_dir):
        logger.info(f"Cache already exists at {cache_dir}. Skipping preprocessing.")
        return

    # Discover images
    images = discover_images(cfg.data.raw_dir)

    # Process fingerprints (grayscale)
    logger.info("Preprocessing fingerprints...")
    fp_results = preprocess_parallel(
        images["fingerprint"],
        size=cfg.data.image_size,
        grayscale=True,
        num_cpus=cfg.preprocessing.num_cpus,
        batch_size=cfg.preprocessing.batch_size,
    )
    # Add metadata
    for record in fp_results:
        record["modality"] = "fingerprint"
        record["subject_id"] = Path(record["path"]).parent.name

    save_to_parquet(fp_results, f"{cache_dir}/fingerprint.parquet")

    # Process iris images (RGB)
    logger.info("Preprocessing iris images...")
    iris_results = preprocess_parallel(
        images["iris"],
        size=cfg.data.image_size,
        grayscale=False,
        num_cpus=cfg.preprocessing.num_cpus,
        batch_size=cfg.preprocessing.batch_size,
    )
    for record in iris_results:
        record["modality"] = "iris"
        record["subject_id"] = Path(record["path"]).parent.name

    save_to_parquet(iris_results, f"{cache_dir}/iris.parquet")
    logger.info("Preprocessing complete.")


if __name__ == "__main__":
    main()
