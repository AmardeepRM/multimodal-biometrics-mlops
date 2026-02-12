"""Tests for Prefect orchestrator tasks."""

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def _make_dataset(root: Path, n: int = 3) -> None:
    for i in range(1, n + 1):
        for d in ["Fingerprint", "left", "right"]:
            (root / str(i) / d).mkdir(parents=True)
        Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(
            root / str(i) / "Fingerprint" / "finger.BMP"
        )
        Image.fromarray(np.random.randint(0, 255, (32, 32), dtype=np.uint8), "L").save(
            root / str(i) / "left" / "aeval1.bmp"
        )
        Image.fromarray(np.random.randint(0, 255, (32, 32), dtype=np.uint8), "L").save(
            root / str(i) / "right" / "aevar1.bmp"
        )


class TestDetectNewData:
    def test_detects_first_run(self):
        from orchestrator.tasks import detect_new_data

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "raw"
            _make_dataset(root, n=3)

            state_file = str(Path(tmpdir) / "state.json")
            result = detect_new_data.fn(raw_dir=str(root), state_file=state_file)
            assert result["has_new_data"] is True
            assert result["num_files"] == 9  # 3 persons × 3 modalities

    def test_no_change_second_run(self):
        from orchestrator.tasks import detect_new_data

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "raw"
            _make_dataset(root, n=3)

            state_file = str(Path(tmpdir) / "state.json")
            detect_new_data.fn(raw_dir=str(root), state_file=state_file)
            result = detect_new_data.fn(raw_dir=str(root), state_file=state_file)
            assert result["has_new_data"] is False

    def test_detects_new_file(self):
        from orchestrator.tasks import detect_new_data

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "raw"
            _make_dataset(root, n=3)

            state_file = str(Path(tmpdir) / "state.json")
            detect_new_data.fn(raw_dir=str(root), state_file=state_file)

            # Add a new file
            _make_dataset(root, n=4)
            result = detect_new_data.fn(raw_dir=str(root), state_file=state_file)
            assert result["has_new_data"] is True
            assert result["num_files"] == 12  # 4 persons × 3


class TestCheckModelDrift:
    def test_no_drift_first_run(self):
        from orchestrator.tasks import check_model_drift

        with tempfile.TemporaryDirectory() as tmpdir:
            history_file = str(Path(tmpdir) / "history.json")
            metrics = {
                "overall_metrics": {"accuracy": 0.9, "f1": 0.85, "precision": 0.88, "recall": 0.87}
            }
            result = check_model_drift.fn(
                current_metrics=metrics, history_file=history_file,
            )
            assert result["drift_detected"] is False

    def test_detects_drift(self):
        from orchestrator.tasks import check_model_drift

        with tempfile.TemporaryDirectory() as tmpdir:
            history_file = str(Path(tmpdir) / "history.json")

            # First run — baseline
            good_metrics = {
                "overall_metrics": {"accuracy": 0.95, "f1": 0.93, "precision": 0.94, "recall": 0.92}
            }
            check_model_drift.fn(current_metrics=good_metrics, history_file=history_file)

            # Second run — degraded
            bad_metrics = {
                "overall_metrics": {"accuracy": 0.80, "f1": 0.75, "precision": 0.78, "recall": 0.73}
            }
            result = check_model_drift.fn(
                current_metrics=bad_metrics,
                history_file=history_file,
                accuracy_threshold=0.05,
                f1_threshold=0.05,
            )
            assert result["drift_detected"] is True
            assert result["action"] == "retrain_recommended"

    def test_no_drift_within_threshold(self):
        from orchestrator.tasks import check_model_drift

        with tempfile.TemporaryDirectory() as tmpdir:
            history_file = str(Path(tmpdir) / "history.json")

            metrics1 = {
                "overall_metrics": {"accuracy": 0.90, "f1": 0.88, "precision": 0.89, "recall": 0.87}
            }
            check_model_drift.fn(current_metrics=metrics1, history_file=history_file)

            # Small drop within threshold
            metrics2 = {
                "overall_metrics": {"accuracy": 0.87, "f1": 0.85, "precision": 0.86, "recall": 0.84}
            }
            result = check_model_drift.fn(
                current_metrics=metrics2,
                history_file=history_file,
                accuracy_threshold=0.05,
                f1_threshold=0.05,
            )
            assert result["drift_detected"] is False

    def test_history_accumulates(self):
        from orchestrator.tasks import check_model_drift

        with tempfile.TemporaryDirectory() as tmpdir:
            history_file = str(Path(tmpdir) / "history.json")

            for acc in [0.80, 0.85, 0.90]:
                check_model_drift.fn(
                    current_metrics={"overall_metrics": {"accuracy": acc, "f1": acc, "precision": acc, "recall": acc}},
                    history_file=history_file,
                )

            with open(history_file) as f:
                history = json.load(f)
            assert len(history) == 3
