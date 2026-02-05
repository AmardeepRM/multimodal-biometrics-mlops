"""Training pipeline with reproducibility, AMP, and checkpointing."""

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model.fusion import MultimodalFusionModel
from src.utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


class Trainer:
    """Handles model training, validation, and checkpointing.

    Features:
        - Mixed precision training (AMP)
        - Per-branch + fusion loss
        - Best model checkpointing
        - Epoch-level metrics logging
    """

    def __init__(
        self,
        model: MultimodalFusionModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler_step: int = 7,
        scheduler_gamma: float = 0.1,
        use_amp: bool = True,
        checkpoint_dir: str = "outputs/checkpoints",
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.use_amp = use_amp and self.device == "cuda"

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=scheduler_step, gamma=scheduler_gamma
        )
        self.scaler = GradScaler(enabled=self.use_amp)

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_acc = 0.0

    def train_epoch(self, epoch: int) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]")
        for fp_imgs, iris_imgs, labels in pbar:
            fp_imgs = fp_imgs.to(self.device)
            iris_imgs = iris_imgs.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            with autocast(enabled=self.use_amp):
                fused_scores, fp_logits, iris_logits = self.model(fp_imgs, iris_imgs)

                # Combined loss: per-branch CE + fusion CE
                loss_fp = self.criterion(fp_logits, labels)
                loss_iris = self.criterion(iris_logits, labels)
                loss_fused = self.criterion(fused_scores, labels)
                loss = 0.3 * loss_fp + 0.3 * loss_iris + 0.4 * loss_fused

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss

    @torch.no_grad()
    def validate(self) -> tuple[float, float]:
        """Run validation. Returns (loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []

        for fp_imgs, iris_imgs, labels in self.val_loader:
            fp_imgs = fp_imgs.to(self.device)
            iris_imgs = iris_imgs.to(self.device)
            labels = labels.to(self.device)

            with autocast(enabled=self.use_amp):
                fused_scores, fp_logits, iris_logits = self.model(fp_imgs, iris_imgs)
                loss = self.criterion(fused_scores, labels)

            total_loss += loss.item()
            preds = fused_scores.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / max(len(self.val_loader), 1)
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
        return avg_loss, metrics.accuracy

    def save_checkpoint(self, epoch: int, val_acc: float) -> None:
        """Save model checkpoint."""
        path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
        }, path)

        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "val_acc": val_acc,
            }, best_path)
            logger.info(f"New best model saved (acc={val_acc:.4f})")

    def fit(self, epochs: int, log_interval: int = 10) -> dict:
        """Full training loop.

        Returns:
            Dict with training history (losses, accuracies per epoch).
        """
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        start = time.time()

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_acc = self.validate()
            self.scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            logger.info(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"LR: {self.scheduler.get_last_lr()[0]:.6f}"
            )

            self.save_checkpoint(epoch, val_acc)

        elapsed = time.time() - start
        logger.info(
            f"Training complete in {elapsed:.1f}s | "
            f"Best Val Acc: {self.best_val_acc:.4f}"
        )
        return history
