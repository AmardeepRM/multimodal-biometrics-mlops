"""Training microservice API router."""

import logging

from fastapi import APIRouter, HTTPException

from api.schemas.models import TrainRequest, TrainResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/train", tags=["training"])


@router.post("/run", response_model=TrainResponse)
async def run_training(request: TrainRequest) -> TrainResponse:
    """Train the multimodal biometric model."""
    try:
        from torch.utils.data import DataLoader, Subset

        from src.multimodal_biometrics.data.dataset import (
            MultimodalBiometricDataset,
            create_train_val_split,
        )
        from src.multimodal_biometrics.model.fusion import MultimodalBiometricModel
        from src.multimodal_biometrics.pipeline.trainer import Trainer
        from src.multimodal_biometrics.utils.seed import set_seed

        set_seed(request.seed)

        full_ds = MultimodalBiometricDataset(
            raw_dir=request.raw_dir, num_people=request.num_people,
            cache_dir=request.cache_dir,
        )
        train_idx, val_idx = create_train_val_split(
            full_ds, val_split=request.val_split, seed=request.seed,
        )

        train_loader = DataLoader(Subset(full_ds, train_idx), batch_size=request.batch_size, shuffle=True)
        val_loader = DataLoader(Subset(full_ds, val_idx), batch_size=request.batch_size, shuffle=False)

        model = MultimodalBiometricModel(
            num_classes=full_ds.num_classes, fp_pretrained=True, fp_frozen=True,
        )

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=request.lr,
            checkpoint_dir=request.checkpoint_dir,
            early_stopping_enabled=request.early_stopping_enabled,
            early_stopping_patience=request.early_stopping_patience,
            early_stopping_monitor=request.early_stopping_monitor,
            mlflow_enabled=request.mlflow_enabled,
        )

        history = trainer.fit(epochs=request.epochs)

        # Ensure JSON-safe floats (no inf/nan)
        import math
        best_acc = trainer.best_val_acc if math.isfinite(trainer.best_val_acc) else 0.0
        best_loss = trainer.best_val_loss if math.isfinite(trainer.best_val_loss) else 0.0

        return TrainResponse(
            status="success",
            message=f"Training complete. Best acc: {best_acc:.4f}",
            best_val_acc=best_acc,
            best_val_loss=best_loss,
            epochs_trained=len(history["train_loss"]),
            checkpoint_path=f"{request.checkpoint_dir}/best_model.pt",
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail=str(e))
