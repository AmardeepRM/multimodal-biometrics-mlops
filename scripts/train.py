"""Train the multimodal biometric model with MLflow tracking and early stopping."""

import logging
import sys

import hydra
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Subset

sys.path.append(".")
from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset, create_train_val_split
from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel
from src.multimodal_biometrics.pipeline.trainer import Trainer
from src.multimodal_biometrics.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")
    set_seed(cfg.training.seed)

    # ── Dataset (uses parquet cache if available, else raw BMPs) ────────────
    full_ds = MultimodalBiometricDataset(
        raw_dir=cfg.data.raw_dir,
        num_people=cfg.data.num_people,
        fp_size=tuple(cfg.preprocessing.fingerprint_size),
        iris_size=tuple(cfg.preprocessing.iris_size),
        cache_dir=cfg.data.cache_dir,
    )

    train_idx, val_idx = create_train_val_split(
        full_ds, val_split=cfg.training.val_split, seed=cfg.training.seed,
    )
    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)

    logger.info(f"Classes: {full_ds.num_classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.training.batch_size,
        shuffle=True, num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.training.batch_size,
        shuffle=False, num_workers=cfg.data.num_workers, pin_memory=cfg.data.pin_memory,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = MultimodalBiometricModel(
        num_classes=full_ds.num_classes,
        fp_pretrained=cfg.model.fingerprint_frozen,
        fp_frozen=cfg.model.fingerprint_frozen,
        classifier_units=cfg.model.classifier_units,
        dropout=cfg.model.dropout,
        l2_reg=cfg.model.l2_reg,
    )

    # ── MLflow setup ─────────────────────────────────────────────────────────
    mlflow_enabled = cfg.mlflow.enabled
    if mlflow_enabled:
        try:
            import mlflow
            mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
            mlflow.set_experiment(cfg.mlflow.experiment_name)
            run_name = cfg.mlflow.run_name or f"train-ep{cfg.training.epochs}-lr{cfg.training.lr}"
            mlflow.start_run(run_name=run_name)

            # Log all hyperparameters
            flat_cfg = OmegaConf.to_container(cfg, resolve=True)
            mlflow.log_params({
                "epochs": cfg.training.epochs,
                "batch_size": cfg.training.batch_size,
                "lr": cfg.training.lr,
                "seed": cfg.training.seed,
                "dropout": cfg.model.dropout,
                "l2_reg": cfg.model.l2_reg,
                "classifier_units": cfg.model.classifier_units,
                "fingerprint_frozen": cfg.model.fingerprint_frozen,
                "early_stopping_enabled": cfg.training.early_stopping.enabled,
                "early_stopping_patience": cfg.training.early_stopping.patience,
                "early_stopping_monitor": cfg.training.early_stopping.monitor,
                "num_classes": full_ds.num_classes,
                "train_size": len(train_ds),
                "val_size": len(val_ds),
            })
            logger.info(f"MLflow run started: {run_name}")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}. Continuing without MLflow.")
            mlflow_enabled = False

    # ── Trainer ──────────────────────────────────────────────────────────────
    es_cfg = cfg.training.early_stopping
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=cfg.training.lr,
        use_amp=cfg.training.use_amp,
        checkpoint_dir=cfg.training.checkpoint_dir,
        early_stopping_enabled=es_cfg.enabled,
        early_stopping_patience=es_cfg.patience,
        early_stopping_min_delta=es_cfg.min_delta,
        early_stopping_monitor=es_cfg.monitor,
        mlflow_enabled=mlflow_enabled,
    )

    history = trainer.fit(epochs=cfg.training.epochs)

    # ── MLflow: log best model + register ────────────────────────────────────
    if mlflow_enabled:
        try:
            import mlflow
            import mlflow.pytorch

            mlflow.log_metrics({
                "best_val_acc": trainer.best_val_acc,
                "best_val_loss": trainer.best_val_loss,
            })

            # Log best_model.pt as artifact
            best_model_path = f"{cfg.training.checkpoint_dir}/best_model.pt"
            mlflow.log_artifact(best_model_path, artifact_path="model")

            # Register model in MLflow Model Registry
            model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
            mlflow.register_model(
                model_uri=model_uri,
                name=cfg.mlflow.registry_model_name,
            )
            logger.info(f"Model registered in MLflow as '{cfg.mlflow.registry_model_name}'")

            mlflow.end_run()
        except Exception as e:
            logger.warning(f"MLflow finalization failed: {e}")
            try:
                mlflow.end_run()
            except Exception:
                pass


if __name__ == "__main__":
    main()
