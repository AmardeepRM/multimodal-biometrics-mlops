"""Evaluation metrics."""

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


@dataclass
class MetricsResult:
    accuracy: float
    precision: float
    recall: float
    f1: float

    def __str__(self) -> str:
        return (
            f"Acc={self.accuracy:.4f} | Prec={self.precision:.4f} | "
            f"Rec={self.recall:.4f} | F1={self.f1:.4f}"
        )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> MetricsResult:
    return MetricsResult(
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, average="macro", zero_division=0),
        recall=recall_score(y_true, y_pred, average="macro", zero_division=0),
        f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
    )
