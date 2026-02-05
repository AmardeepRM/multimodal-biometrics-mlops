"""Training entry point with Hydra config."""

import logging

import hydra
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from src.data.dataset import BiometricDataset
from src.model.fusion import MultimodalFusionModel
from src.pipeline.trainer import Trainer
from src.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    # Reproducibility
    set_seed(cfg.training.seed)

    # Datasets
    train_ds = BiometricDataset(
        raw_dir=cfg.data.raw_dir,
        image_size=cfg.data.image_size,
        split="train",
        val_split=cfg.data.val_split,
        seed=cfg.training.seed,
    )
    val_ds = BiometricDataset(
        raw_dir=cfg.data.raw_dir,
        image_size=cfg.data.image_size,
        split="val",
        val_split=cfg.data.val_split,
        seed=cfg.training.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )

    # Model
    num_classes = train_ds.num_classes
    logger.info(f"Number of classes (subjects): {num_classes}")

    model = MultimodalFusionModel(
        num_classes=num_classes,
        fingerprint_cfg=OmegaConf.to_container(cfg.model.fingerprint),
        iris_cfg=OmegaConf.to_container(cfg.model.iris),
        weight_fingerprint=cfg.model.fusion.weight_fingerprint,
        weight_iris=cfg.model.fusion.weight_iris,
    )

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        scheduler_step=cfg.training.scheduler_step,
        scheduler_gamma=cfg.training.scheduler_gamma,
        use_amp=cfg.training.use_amp,
        checkpoint_dir=cfg.training.checkpoint_dir,
    )

    history = trainer.fit(
        epochs=cfg.training.epochs,
        log_interval=cfg.training.log_interval,
    )
    logger.info(f"Final best validation accuracy: {trainer.best_val_acc:.4f}")


if __name__ == "__main__":
    main()
