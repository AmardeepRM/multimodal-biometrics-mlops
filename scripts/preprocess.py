"""Preprocess all modalities in parallel with Ray → cache to parquet."""

import logging

import hydra
from omegaconf import DictConfig
import sys
sys.path.append(".")  # for src imports in this script
from src.multimodal_biometrics.data.parquet_cache import cache_exists, save_modality_cache
from src.multimodal_biometrics.data.preprocessing import discover_person_dirs, preprocess_all_parallel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if cache_exists(cfg.data.cache_dir):
        logger.info(f"Cache exists at {cfg.data.cache_dir}. Delete to re-run.")
        return

    person_dirs = discover_person_dirs(cfg.data.raw_dir, cfg.data.num_people)
    person_ids = list(range(len(person_dirs)))

    results = preprocess_all_parallel(
        person_dirs,
        fp_size=tuple(cfg.preprocessing.fingerprint_size),
        iris_size=tuple(cfg.preprocessing.iris_size),
        num_cpus=cfg.preprocessing.num_cpus,
        batch_size=cfg.preprocessing.batch_size,
    )

    for modality in ["fingerprint", "iris_left", "iris_right"]:
        save_modality_cache(
            results[modality],
            person_ids,
            f"{cfg.data.cache_dir}/{modality}.parquet",
        )

    logger.info("Preprocessing complete.")


if __name__ == "__main__":
    main()
