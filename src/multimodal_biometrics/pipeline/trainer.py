"""Training pipeline with early stopping, best model checkpointing, and MLflow tracking."""

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel
from src.multimodal_biometrics.utils.early_stopping import EarlyStopping
from src.multimodal_biometrics.utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


class Trainer:
    """Training loop with AMP, L2 regularization, early stopping, MLflow, and checkpointing."""

    def __init__(
        self,
        model: MultimodalBiometricModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-4,
        use_amp: bool = True,
        checkpoint_dir: str = "outputs/checkpoints",
        device: str | None = None,
        # Early stopping params
        early_stopping_enabled: bool = True,
        early_stopping_patience: int = 7,
        early_stopping_min_delta: float = 0.001,
        early_stopping_monitor: str = "val_loss",
        # MLflow params
        mlflow_enabled: bool = False,
        mlflow_params: dict | None = None,
        registry_model_name: str = "multimodal-biometric-model",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.mlflow_enabled = mlflow_enabled
        self._registry_model_name = registry_model_name

        # Log all hyperparameters to MLflow at init time
        if self.mlflow_enabled and mlflow_params:
            try:
                import mlflow
                mlflow.log_params(mlflow_params)
                logger.info(f"MLflow: logged {len(mlflow_params)} parameters")
            except Exception as e:
                logger.warning(f"MLflow param logging failed: {e}")

        # Detect if CUDA is actually available for AMP
        self.use_amp = use_amp and self.device == "cuda"

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Use non-deprecated AMP API (torch >= 2.0)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_acc = -1.0  # ensures first epoch always saves
        self.best_val_loss = float("inf")

        # Early stopping
        self.early_stopping: EarlyStopping | None = None
        if early_stopping_enabled:
            self.early_stopping = EarlyStopping(
                patience=early_stopping_patience,
                min_delta=early_stopping_min_delta,
                monitor=early_stopping_monitor,
            )
            logger.info(
                f"EarlyStopping enabled: monitor={early_stopping_monitor}, "
                f"patience={early_stopping_patience}, min_delta={early_stopping_min_delta}"
            )

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]", leave=False)
        for fp, left, right, labels in pbar:
            fp = fp.to(self.device)
            left = left.to(self.device)
            right = right.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            # Use non-deprecated autocast API
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(fp, left, right)
                ce_loss = self.criterion(logits, labels)
                l2_loss = self.model.get_l2_reg_loss()
                loss = ce_loss + l2_loss

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / max(len(self.train_loader), 1)

    @torch.no_grad()
    def _validate(self) -> tuple[float, float, dict]:
        """Returns (val_loss, val_acc, full_metrics_dict)."""
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for fp, left, right, labels in self.val_loader:
            fp = fp.to(self.device)
            left = left.to(self.device)
            right = right.to(self.device)
            labels = labels.to(self.device)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(fp, left, right)
                loss = self.criterion(logits, labels)

            total_loss += loss.item()
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / max(len(self.val_loader), 1)
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
        metrics_dict = {
            "val_loss": avg_loss,
            "val_accuracy": metrics.accuracy,
            "val_precision": metrics.precision,
            "val_recall": metrics.recall,
            "val_f1": metrics.f1,
        }
        return avg_loss, metrics.accuracy, metrics_dict

    def _save_checkpoint(self, epoch: int, val_loss: float, val_acc: float) -> str | None:
        """Save epoch checkpoint. Save best_model.pt if this is the best epoch.

        Uses val_loss as primary criterion (lower is better). If val_loss ties,
        uses val_acc as tiebreaker. First epoch always saves as best.

        Returns path to best_model.pt if it was updated, else None.
        """
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
            "val_loss": val_loss,
        }
        torch.save(state, self.checkpoint_dir / f"epoch_{epoch}.pt")

        # Save best model: use val_loss improvement OR first epoch
        best_saved = None
        is_better = (
            val_loss < self.best_val_loss
            or (val_loss == self.best_val_loss and val_acc > self.best_val_acc)
            or self.best_val_acc < 0  # first epoch — always save
        )

        if is_better:
            self.best_val_acc = val_acc
            self.best_val_loss = val_loss
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(state, best_path)
            logger.info(f"  ★ New best model saved: acc={val_acc:.4f}, loss={val_loss:.4f} → {best_path}")
            best_saved = str(best_path)

        return best_saved

    def fit(self, epochs: int = 50) -> dict:
        """Full training loop with early stopping and MLflow logging.

        Returns history dict with per-epoch metrics.
        """
        history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [], "val_acc": [],
        }
        start = time.time()
        stopped_epoch = epochs

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(epoch)
            val_loss, val_acc, val_metrics = self._validate()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            logger.info(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

            # Save checkpoint + best_model.pt
            self._save_checkpoint(epoch, val_loss, val_acc)

            # MLflow per-epoch logging
            if self.mlflow_enabled:
                try:
                    import mlflow
                    mlflow.log_metrics({"train_loss": train_loss, **val_metrics}, step=epoch)
                except Exception as e:
                    logger.warning(f"MLflow logging failed: {e}")

            # Early stopping check
            if self.early_stopping is not None:
                monitor_val = val_loss if self.early_stopping.monitor == "val_loss" else val_acc
                if self.early_stopping.step(monitor_val):
                    stopped_epoch = epoch
                    logger.info(f"Training stopped early at epoch {epoch}")
                    break

        elapsed = time.time() - start

        # Ensure best_val_loss is JSON-safe (never inf)
        if self.best_val_loss == float("inf"):
            self.best_val_loss = 0.0

        # ── MLflow: log final metrics + artifact + register model ────────
        if self.mlflow_enabled:
            try:
                import mlflow
                import mlflow.pytorch

                # Log best metrics
                mlflow.log_metrics({
                    "best_val_acc": self.best_val_acc,
                    "best_val_loss": self.best_val_loss,
                    "epochs_completed": stopped_epoch,
                    "training_duration_sec": elapsed,
                })

                # Log best_model.pt as artifact
                best_path = self.checkpoint_dir / "best_model.pt"
                if best_path.exists():
                    mlflow.log_artifact(str(best_path), artifact_path="model")
                    logger.info(f"MLflow: logged artifact {best_path}")

                    # Register model in Model Registry
                    run_id = mlflow.active_run().info.run_id
                    model_uri = f"runs:/{run_id}/model"
                    try:
                        result = mlflow.register_model(
                            model_uri=model_uri,
                            name=self._registry_model_name,
                        )
                        logger.info(
                            f"MLflow: registered model '{self._registry_model_name}' "
                            f"version {result.version}"
                        )
                    except Exception as reg_err:
                        logger.warning(f"MLflow model registration failed: {reg_err}")

            except Exception as e:
                logger.warning(f"MLflow finalization failed: {e}")

        logger.info(
            f"Training done in {elapsed:.1f}s | "
            f"Stopped at epoch {stopped_epoch}/{epochs} | "
            f"Best Val Acc: {self.best_val_acc:.4f}"
        )
        return history
