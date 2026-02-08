"""Evaluate the best trained model on the validation set."""

import logging
import sys

import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset

sys.path.append(".")
from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset, create_train_val_split
from src.multimodal_biometrics.pipeline.evaluator import Evaluator
from src.multimodal_biometrics.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.training.seed)

    full_ds = MultimodalBiometricDataset(
        raw_dir=cfg.data.raw_dir,
        num_people=cfg.data.num_people,
        fp_size=tuple(cfg.preprocessing.fingerprint_size),
        iris_size=tuple(cfg.preprocessing.iris_size),
        cache_dir=cfg.data.cache_dir,
    )

    _, val_idx = create_train_val_split(
        full_ds, val_split=cfg.training.val_split, seed=cfg.training.seed,
    )
    val_ds = Subset(full_ds, val_idx)

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.evaluation.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )

    evaluator = Evaluator(
        checkpoint_path=cfg.evaluation.checkpoint,
        num_classes=full_ds.num_classes,
        output_dir=cfg.evaluation.output_dir,
    )

    result = evaluator.run(val_loader, generate_plots=cfg.evaluation.generate_plots)

    # Log to MLflow if enabled
    if cfg.mlflow.enabled:
        try:
            import mlflow
            mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
            mlflow.set_experiment(cfg.mlflow.experiment_name)
            with mlflow.start_run(run_name="evaluation"):
                mlflow.log_metrics(result["overall_metrics"])
                mlflow.log_artifact(f"{cfg.evaluation.output_dir}/evaluation_report.json")
                if cfg.evaluation.generate_plots:
                    for plot in ["confusion_matrix.png", "roc_curves.png"]:
                        plot_path = f"{cfg.evaluation.output_dir}/{plot}"
                        try:
                            mlflow.log_artifact(plot_path)
                        except Exception:
                            pass
        except Exception as e:
            logger.warning(f"MLflow evaluation logging failed: {e}")

    logger.info(f"Evaluation complete: {result['overall_metrics']}")


if __name__ == "__main__":
    main()
