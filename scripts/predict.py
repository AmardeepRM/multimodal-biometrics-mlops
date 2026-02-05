"""Inference entry point."""

import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from src.data.dataset import BiometricDataset
from src.pipeline.inference import Predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    # We need num_classes from the dataset structure
    ds = BiometricDataset(
        raw_dir=cfg.data.raw_dir,
        image_size=cfg.data.image_size,
        split="train",
        val_split=0.0,
    )
    num_classes = ds.num_classes
    label_map_inv = {v: k for k, v in ds.label_map.items()}

    predictor = Predictor(
        checkpoint_path=cfg.inference.checkpoint,
        num_classes=num_classes,
        fingerprint_cfg=OmegaConf.to_container(cfg.model.fingerprint),
        iris_cfg=OmegaConf.to_container(cfg.model.iris),
        fusion_cfg=OmegaConf.to_container(cfg.model.fusion),
        image_size=cfg.data.image_size,
    )

    results = predictor.predict_subject_dir(cfg.inference.input_dir)

    for i, result in enumerate(results):
        pred_id = label_map_inv.get(result["predicted_class"], "unknown")
        logger.info(
            f"Sample {i}: Predicted={pred_id} "
            f"(class={result['predicted_class']}, "
            f"confidence={result['confidence']:.4f})"
        )


if __name__ == "__main__":
    main()
