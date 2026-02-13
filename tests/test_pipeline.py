"""Integration tests for training, evaluation, early stopping, MLflow tracking, and inference."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import sys
sys.path.append(".")
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset, create_train_val_split
from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel
from src.multimodal_biometrics.utils.early_stopping import EarlyStopping
from src.multimodal_biometrics.utils.metrics import compute_metrics
from src.multimodal_biometrics.utils.seed import set_seed


def _make_dataset(root: Path, n: int = 5) -> None:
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


class TestMetrics:
    def test_perfect(self):
        m = compute_metrics(np.array([0, 1, 2]), np.array([0, 1, 2]))
        assert m.accuracy == 1.0

    def test_partial(self):
        m = compute_metrics(np.array([0, 1, 2, 0, 1]), np.array([0, 1, 2, 0, 2]))
        assert m.accuracy == 0.8

    def test_str_representation(self):
        m = compute_metrics(np.array([0, 1]), np.array([0, 1]))
        assert "Acc=" in str(m) and "F1=" in str(m)


class TestSeed:
    def test_reproducibility(self):
        set_seed(42)
        a = torch.randn(10)
        set_seed(42)
        b = torch.randn(10)
        assert torch.equal(a, b)


class TestEarlyStopping:
    def test_triggers_after_patience(self):
        es = EarlyStopping(patience=3, min_delta=0.01, monitor="val_loss")
        assert not es.step(1.0)
        assert not es.step(0.9)
        assert not es.step(0.8)
        assert not es.step(0.85)
        assert not es.step(0.85)
        assert es.step(0.85)

    def test_resets_on_improvement(self):
        es = EarlyStopping(patience=2, min_delta=0.01, monitor="val_loss")
        assert not es.step(1.0)
        assert not es.step(1.0)
        assert not es.step(0.5)
        assert not es.step(0.5)
        assert es.step(0.5)

    def test_val_acc_mode(self):
        es = EarlyStopping(patience=2, min_delta=0.01, monitor="val_acc")
        assert not es.step(0.5)
        assert not es.step(0.6)
        assert not es.step(0.6)
        assert es.step(0.6)


class TestTrainerIntegration:
    def _make_trainer(self, tmpdir, mlflow_enabled=False, mlflow_params=None):
        root = Path(tmpdir) / "data"
        _make_dataset(root, n=6)
        ds = MultimodalBiometricDataset(str(root), num_people=6, fp_size=(32, 32), iris_size=(16, 16))
        train_idx, val_idx = create_train_val_split(ds, val_split=0.33)
        train_loader = DataLoader(Subset(ds, train_idx), batch_size=2)
        val_loader = DataLoader(Subset(ds, val_idx), batch_size=2)
        model = MultimodalBiometricModel(num_classes=ds.num_classes, fp_pretrained=False, fp_frozen=False)
        from src.multimodal_biometrics.pipeline.trainer import Trainer
        trainer = Trainer(
            model=model, train_loader=train_loader, val_loader=val_loader,
            use_amp=False, checkpoint_dir=str(Path(tmpdir) / "ckpt"),
            early_stopping_enabled=True, early_stopping_patience=3,
            early_stopping_monitor="val_loss",
            mlflow_enabled=mlflow_enabled, mlflow_params=mlflow_params,
        )
        return trainer, ds

    def test_one_epoch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer, _ = self._make_trainer(tmpdir)
            loss = trainer._train_epoch(1)
            assert isinstance(loss, float) and loss > 0
            val_loss, val_acc, val_metrics = trainer._validate()
            assert 0.0 <= val_acc <= 1.0
            assert "val_loss" in val_metrics

    def test_best_model_saved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer, _ = self._make_trainer(tmpdir)
            trainer.fit(epochs=2)
            ckpt_dir = Path(tmpdir) / "ckpt"
            assert (ckpt_dir / "best_model.pt").exists()
            ckpt = torch.load(ckpt_dir / "best_model.pt", weights_only=True)
            assert all(k in ckpt for k in ["model_state_dict", "val_acc", "val_loss", "epoch"])

    def test_fit_returns_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer, _ = self._make_trainer(tmpdir)
            history = trainer.fit(epochs=3)
            assert all(k in history for k in ["train_loss", "val_loss", "val_acc"])

    @patch("mlflow.log_params")
    @patch("mlflow.log_metrics")
    @patch("mlflow.log_artifact")
    @patch("mlflow.register_model")
    @patch("mlflow.active_run")
    def test_mlflow_logs_params(self, mock_run, mock_reg, mock_art, mock_metrics, mock_params):
        """Verify MLflow logs all hyperparameters at init."""
        mock_run.return_value = MagicMock(info=MagicMock(run_id="test-123"))
        mock_reg.return_value = MagicMock(version=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            params = {"lr": 0.001, "epochs": 50, "seed": 42, "dropout": 0.5}
            self._make_trainer(tmpdir, mlflow_enabled=True, mlflow_params=params)
            mock_params.assert_called_once_with(params)

    @patch("mlflow.log_params")
    @patch("mlflow.log_metrics")
    @patch("mlflow.log_artifact")
    @patch("mlflow.register_model")
    @patch("mlflow.active_run")
    def test_mlflow_registers_model(self, mock_run, mock_reg, mock_art, mock_metrics, mock_params):
        """Verify MLflow registers model in registry after training."""
        mock_run.return_value = MagicMock(info=MagicMock(run_id="test-456"))
        mock_reg.return_value = MagicMock(version=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer, _ = self._make_trainer(tmpdir, mlflow_enabled=True, mlflow_params={"lr": 0.001})
            trainer.fit(epochs=1)
            mock_art.assert_called()  # artifact logged
            mock_reg.assert_called()  # model registered

    @patch("mlflow.log_params")
    @patch("mlflow.log_metrics")
    @patch("mlflow.log_artifact")
    @patch("mlflow.register_model")
    @patch("mlflow.active_run")
    def test_mlflow_logs_final_metrics(self, mock_run, mock_reg, mock_art, mock_metrics, mock_params):
        """Verify MLflow logs best_val_acc and best_val_loss after training."""
        mock_run.return_value = MagicMock(info=MagicMock(run_id="test-789"))
        mock_reg.return_value = MagicMock(version=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer, _ = self._make_trainer(tmpdir, mlflow_enabled=True, mlflow_params={"lr": 0.001})
            trainer.fit(epochs=1)
            # Check that final metrics were logged (last call includes best_val_acc)
            logged_keys = set()
            for call in mock_metrics.call_args_list:
                logged_keys.update(call[0][0].keys())
            assert "best_val_acc" in logged_keys
            assert "best_val_loss" in logged_keys


class TestEvaluator:
    def test_evaluation_produces_report(self):
        from src.multimodal_biometrics.pipeline.evaluator import Evaluator
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "data"
            _make_dataset(root, n=6)
            ds = MultimodalBiometricDataset(str(root), num_people=6, fp_size=(32, 32), iris_size=(16, 16))
            model = MultimodalBiometricModel(num_classes=ds.num_classes, fp_pretrained=False, fp_frozen=False)
            ckpt_path = Path(tmpdir) / "model.pt"
            torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": {}, "val_acc": 0.5, "val_loss": 1.0}, ckpt_path)
            evaluator = Evaluator(checkpoint_path=str(ckpt_path), num_classes=ds.num_classes,
                                   output_dir=str(Path(tmpdir) / "eval"))
            result = evaluator.run(DataLoader(ds, batch_size=4), generate_plots=False)
            assert "overall_metrics" in result
            assert (Path(tmpdir) / "eval" / "evaluation_report.json").exists()
            with open(Path(tmpdir) / "eval" / "evaluation_report.json") as f:
                report = json.load(f)
            assert "accuracy" in report["overall_metrics"]

    def test_metrics_in_valid_range(self):
        from src.multimodal_biometrics.pipeline.evaluator import Evaluator
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "data"
            _make_dataset(root, n=4)
            ds = MultimodalBiometricDataset(str(root), num_people=4, fp_size=(32, 32), iris_size=(16, 16))
            model = MultimodalBiometricModel(num_classes=ds.num_classes, fp_pretrained=False, fp_frozen=False)
            ckpt_path = Path(tmpdir) / "model.pt"
            torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": {}, "val_acc": 0.5, "val_loss": 1.0}, ckpt_path)
            evaluator = Evaluator(checkpoint_path=str(ckpt_path), num_classes=ds.num_classes,
                                   output_dir=str(Path(tmpdir) / "eval"))
            result = evaluator.run(DataLoader(ds, batch_size=4), generate_plots=False)
            for key in ["accuracy", "precision", "recall", "f1"]:
                assert 0.0 <= result["overall_metrics"][key] <= 1.0


class TestPredictor:
    def test_predict_subject_dir(self):
        from src.multimodal_biometrics.pipeline.inference import Predictor
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "data"
            _make_dataset(root, n=3)
            model = MultimodalBiometricModel(num_classes=3, fp_pretrained=False, fp_frozen=False)
            ckpt_path = Path(tmpdir) / "model.pt"
            torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": {}, "val_acc": 0.5, "val_loss": 1.0}, ckpt_path)
            predictor = Predictor(checkpoint_path=str(ckpt_path), num_classes=3, fp_size=(32, 32), iris_size=(16, 16))
            result = predictor.predict_subject_dir(str(root / "1"))
            assert result is not None
            assert "predicted_class" in result
            assert 0.0 <= result["confidence"] <= 1.0

    def test_returns_none_for_missing_modality(self):
        from src.multimodal_biometrics.pipeline.inference import Predictor
        with tempfile.TemporaryDirectory() as tmpdir:
            model = MultimodalBiometricModel(num_classes=2, fp_pretrained=False, fp_frozen=False)
            ckpt_path = Path(tmpdir) / "model.pt"
            torch.save({"epoch": 1, "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": {}, "val_acc": 0.5, "val_loss": 1.0}, ckpt_path)
            predictor = Predictor(checkpoint_path=str(ckpt_path), num_classes=2, fp_size=(32, 32), iris_size=(16, 16))
            assert predictor.predict_subject_dir(str(Path(tmpdir) / "nonexistent")) is None
