"""Early stopping to halt training when validation metric stops improving."""

import logging

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop training when a monitored metric has stopped improving.

    Args:
        patience: Number of epochs with no improvement before stopping.
        min_delta: Minimum change to qualify as an improvement.
        monitor: Metric to monitor — 'val_loss' (lower is better) or 'val_acc' (higher is better).
    """

    def __init__(self, patience: int = 7, min_delta: float = 0.001, monitor: str = "val_loss"):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.counter = 0
        self.best_score: float | None = None
        self.should_stop = False

    def _is_improvement(self, current: float) -> bool:
        if self.best_score is None:
            return True
        if self.monitor == "val_loss":
            return current < self.best_score - self.min_delta
        else:  # val_acc — higher is better
            return current > self.best_score + self.min_delta

    def step(self, current: float) -> bool:
        """Check if training should stop.

        Args:
            current: Current epoch's monitored metric value.

        Returns:
            True if training should stop.
        """
        if self._is_improvement(current):
            self.best_score = current
            self.counter = 0
        else:
            self.counter += 1
            logger.info(
                f"EarlyStopping: no improvement for {self.counter}/{self.patience} epochs "
                f"(best {self.monitor}={self.best_score:.4f}, current={current:.4f})"
            )
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(f"EarlyStopping triggered after {self.patience} epochs without improvement")

        return self.should_stop
