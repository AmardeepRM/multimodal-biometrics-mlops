"""Run inference on a subject directory."""

import logging

import hydra
from omegaconf import DictConfig
import sys
sys.path.append(".")  # for src imports in this script
from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset
from src.multimodal_biometrics.pipeline.inference import Predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    ds = MultimodalBiometricDataset(raw_dir=cfg.data.raw_dir, num_people=cfg.data.num_people, cache_dir=cfg.data.cache_dir)

    predictor = Predictor(
        checkpoint_path=cfg.inference.checkpoint,
        num_classes=ds.num_classes,
        fp_size=tuple(cfg.preprocessing.fingerprint_size),
        iris_size=tuple(cfg.preprocessing.iris_size),
    )

    # Predict on a few subjects
    for pid in [1, 2, 3]:
        subject_dir = f"{cfg.data.raw_dir}/{pid}"
        result = predictor.predict_subject_dir(subject_dir)
        if result:
            logger.info(
                f"Subject {pid}: predicted={result['predicted_class']} "
                f"confidence={result['confidence']:.4f}"
            )


if __name__ == "__main__":
    main()
