"""Inference microservice API router."""

import logging

import numpy as np
from fastapi import APIRouter, HTTPException

from api.schemas.models import PredictRequest, PredictResponse, PredictSubjectDirRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["inference"])

# Module-level predictor cache (lazy loaded)
_predictor = None


def _get_predictor(
    checkpoint_path: str = "outputs/checkpoints/best_model.pt",
    num_classes: int = 45,
):
    """Lazy-load predictor singleton."""
    global _predictor
    if _predictor is None:
        from src.multimodal_biometrics.pipeline.inference import Predictor
        _predictor = Predictor(
            checkpoint_path=checkpoint_path,
            num_classes=num_classes,
        )
    return _predictor


@router.post("/triplet", response_model=PredictResponse)
async def predict_triplet(request: PredictRequest) -> PredictResponse:
    """Predict identity from a (fingerprint, left_iris, right_iris) triplet."""
    try:
        predictor = _get_predictor()
        result = predictor.predict(
            request.fingerprint_path, request.iris_left_path, request.iris_right_path,
        )
        scores = result["scores"]
        top_k_idx = np.argsort(scores)[::-1][:5]
        top_k = [{"class": int(i), "confidence": float(scores[i])} for i in top_k_idx]

        return PredictResponse(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            top_k=top_k,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/subject", response_model=PredictResponse)
async def predict_subject(request: PredictSubjectDirRequest) -> PredictResponse:
    """Predict using first BMP found in each subfolder of a subject directory."""
    try:
        predictor = _get_predictor()
        result = predictor.predict_subject_dir(request.subject_dir)
        if result is None:
            raise HTTPException(status_code=404, detail="Missing modality files in subject directory")

        scores = result["scores"]
        top_k_idx = np.argsort(scores)[::-1][:5]
        top_k = [{"class": int(i), "confidence": float(scores[i])} for i in top_k_idx]

        return PredictResponse(
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            top_k=top_k,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(e))
