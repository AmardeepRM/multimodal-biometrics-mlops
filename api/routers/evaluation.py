"""Evaluation microservice API router."""

import logging

from fastapi import APIRouter, HTTPException

from api.schemas.models import EvaluateRequest, EvaluateResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/evaluate", tags=["evaluation"])


@router.post("/run", response_model=EvaluateResponse)
async def run_evaluation(request: EvaluateRequest) -> EvaluateResponse:
    """Evaluate best_model.pt on the validation set."""
    try:
        from torch.utils.data import DataLoader, Subset

        from src.multimodal_biometrics.data.dataset import (
            MultimodalBiometricDataset,
            create_train_val_split,
        )
        from src.multimodal_biometrics.pipeline.evaluator import Evaluator
        from src.multimodal_biometrics.utils.seed import set_seed

        set_seed(request.seed)

        full_ds = MultimodalBiometricDataset(
            raw_dir=request.raw_dir, num_people=request.num_people,
            cache_dir=request.cache_dir,
        )
        _, val_idx = create_train_val_split(
            full_ds, val_split=request.val_split, seed=request.seed,
        )
        val_loader = DataLoader(Subset(full_ds, val_idx), batch_size=16, shuffle=False)

        evaluator = Evaluator(
            checkpoint_path=request.checkpoint_path,
            num_classes=full_ds.num_classes,
            output_dir=request.output_dir,
        )

        result = evaluator.run(val_loader, generate_plots=request.generate_plots)

        return EvaluateResponse(
            status="success",
            message="Evaluation complete",
            overall_metrics=result["overall_metrics"],
            num_samples=result["num_samples"],
            report_path=f"{request.output_dir}/evaluation_report.json",
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(status_code=500, detail=str(e))
