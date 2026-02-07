"""Model evaluation pipeline.

Loads best_model.pt, runs full evaluation on the validation set,
generates confusion matrix, classification report, per-class metrics,
and optionally ROC curves.
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.cuda.amp import autocast
from torch.utils.data import DataLoader

from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel
from src.multimodal_biometrics.utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluate a trained model and generate reports."""

    def __init__(
        self,
        checkpoint_path: str,
        num_classes: int,
        output_dir: str = "outputs/evaluation",
        device: str | None = None,
        fp_pretrained: bool = False,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load model from checkpoint
        self.model = MultimodalBiometricModel(
            num_classes=num_classes, fp_pretrained=fp_pretrained, fp_frozen=False,
        )
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.checkpoint_epoch = ckpt.get("epoch", "?")
        self.checkpoint_val_acc = ckpt.get("val_acc", "?")
        logger.info(
            f"Loaded checkpoint: epoch={self.checkpoint_epoch}, "
            f"val_acc={self.checkpoint_val_acc}"
        )

    @torch.no_grad()
    def run(self, dataloader: DataLoader, generate_plots: bool = True) -> dict:
        """Run full evaluation.

        Returns:
            Dict with all metrics, confusion matrix, and classification report.
        """
        all_preds, all_labels, all_probs = [], [], []

        for fp, left, right, labels in dataloader:
            fp = fp.to(self.device)
            left = left.to(self.device)
            right = right.to(self.device)

            with autocast(enabled=self.device == "cuda"):
                logits = self.model(fp, left, right)

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)
        y_prob = np.array(all_probs)

        # Overall metrics
        metrics = compute_metrics(y_true, y_pred)
        logger.info(f"Evaluation metrics: {metrics}")

        # Confusion matrix
        from sklearn.metrics import classification_report, confusion_matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(self.num_classes)))
        report = classification_report(
            y_true, y_pred,
            labels=list(range(self.num_classes)),
            output_dict=True,
            zero_division=0,
        )

        # Build result
        result = {
            "checkpoint_epoch": self.checkpoint_epoch,
            "checkpoint_val_acc": float(self.checkpoint_val_acc) if isinstance(self.checkpoint_val_acc, (int, float)) else self.checkpoint_val_acc,
            "overall_metrics": {
                "accuracy": metrics.accuracy,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
            },
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "num_samples": len(y_true),
            "num_classes": self.num_classes,
        }

        # Save JSON report
        report_path = self.output_dir / "evaluation_report.json"
        with open(report_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info(f"Report saved → {report_path}")

        # Generate plots
        if generate_plots:
            self._plot_confusion_matrix(cm)
            self._plot_roc_curves(y_true, y_prob)

        return result

    def _plot_confusion_matrix(self, cm: np.ndarray) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title("Confusion Matrix")
            path = self.output_dir / "confusion_matrix.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Confusion matrix → {path}")
        except ImportError:
            logger.warning("matplotlib/seaborn not installed, skipping confusion matrix plot")

    def _plot_roc_curves(self, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.metrics import auc, roc_curve
            from sklearn.preprocessing import label_binarize

            y_bin = label_binarize(y_true, classes=list(range(self.num_classes)))

            fig, ax = plt.subplots(figsize=(10, 8))
            for i in range(min(self.num_classes, 10)):  # plot up to 10 classes
                if y_bin[:, i].sum() == 0:
                    continue
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, label=f"Class {i} (AUC={roc_auc:.2f})")

            ax.plot([0, 1], [0, 1], "k--")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curves (per class)")
            ax.legend(fontsize=7)
            path = self.output_dir / "roc_curves.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"ROC curves → {path}")
        except ImportError:
            logger.warning("matplotlib not installed, skipping ROC plot")
