"""Integration tests for training, evaluation, and early stopping."""

import tempfile
from pathlib import Path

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
        # Improving
        assert not es.step(1.0)
        assert not es.step(0.9)
        assert not es.step(0.8)
        # No improvement for 3 epochs
        assert not es.step(0.85)
        assert not es.step(0.85)
        assert es.step(0.85)  # triggers at patience=3

    def test_resets_on_improvement(self):
        es = EarlyStopping(patience=2, min_delta=0.01, monitor="val_loss")
        assert not es.step(1.0)
        assert not es.step(1.0)  # counter=1
        assert not es.step(0.5)  # improved → counter=0
        assert not es.step(0.5)  # counter=1
        assert es.step(0.5)      # counter=2 → triggers

    def test_val_acc_mode(self):
        es = EarlyStopping(patience=2, min_delta=0.01, monitor="val_acc")
        assert not es.step(0.5)
        assert not es.step(0.6)   # improved
        assert not es.step(0.6)   # no improvement, counter=1
        assert es.step(0.6)       # counter=2 → triggers


class TestTrainerIntegration:
    def test_one_epoch_with_early_stopping(self):
        from src.multimodal_biometrics.pipeline.trainer import Trainer

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "data"
            _make_dataset(root, n=6)

            ds = MultimodalBiometricDataset(str(root), num_people=6, fp_size=(32, 32), iris_size=(16, 16))
            train_idx, val_idx = create_train_val_split(ds, val_split=0.33)

            train_loader = DataLoader(Subset(ds, train_idx), batch_size=2)
            val_loader = DataLoader(Subset(ds, val_idx), batch_size=2)

            model = MultimodalBiometricModel(
                num_classes=ds.num_classes, fp_pretrained=False, fp_frozen=False,
            )

            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                use_amp=False,
                checkpoint_dir=str(Path(tmpdir) / "ckpt"),
                early_stopping_enabled=True,
                early_stopping_patience=3,
                early_stopping_monitor="val_loss",
            )

            loss = trainer._train_epoch(1)
            assert isinstance(loss, float) and loss > 0

            val_loss, val_acc, val_metrics = trainer._validate()
            assert 0.0 <= val_acc <= 1.0
            assert "val_loss" in val_metrics

    def test_best_model_saved(self):
        from src.multimodal_biometrics.pipeline.trainer import Trainer

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "data"
            _make_dataset(root, n=6)

            ds = MultimodalBiometricDataset(str(root), num_people=6, fp_size=(32, 32), iris_size=(16, 16))
            train_idx, val_idx = create_train_val_split(ds, val_split=0.33)

            train_loader = DataLoader(Subset(ds, train_idx), batch_size=4)
            val_loader = DataLoader(Subset(ds, val_idx), batch_size=4)

            model = MultimodalBiometricModel(
                num_classes=ds.num_classes, fp_pretrained=False, fp_frozen=False,
            )

            ckpt_dir = str(Path(tmpdir) / "ckpt")
            trainer = Trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                use_amp=False,
                checkpoint_dir=ckpt_dir,
                early_stopping_enabled=False,
            )
            trainer.fit(epochs=2)

            assert (Path(ckpt_dir) / "best_model.pt").exists()
            ckpt = torch.load(Path(ckpt_dir) / "best_model.pt", weights_only=True)
            assert "model_state_dict" in ckpt
            assert "val_acc" in ckpt
            assert "val_loss" in ckpt


class TestEvaluator:
    def test_evaluation_produces_report(self):
        from src.multimodal_biometrics.pipeline.evaluator import Evaluator

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "data"
            _make_dataset(root, n=6)

            ds = MultimodalBiometricDataset(str(root), num_people=6, fp_size=(32, 32), iris_size=(16, 16))

            # Create and save a dummy model
            model = MultimodalBiometricModel(
                num_classes=ds.num_classes, fp_pretrained=False, fp_frozen=False,
            )
            ckpt_path = Path(tmpdir) / "model.pt"
            torch.save({
                "epoch": 1, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": {}, "val_acc": 0.5, "val_loss": 1.0,
            }, ckpt_path)

            output_dir = str(Path(tmpdir) / "eval")
            evaluator = Evaluator(
                checkpoint_path=str(ckpt_path),
                num_classes=ds.num_classes,
                output_dir=output_dir,
            )

            loader = DataLoader(ds, batch_size=4)
            result = evaluator.run(loader, generate_plots=False)

            assert "overall_metrics" in result
            assert "confusion_matrix" in result
            assert (Path(output_dir) / "evaluation_report.json").exists()
