"""Preprocessing microservice API router."""

import logging
from fastapi import APIRouter, HTTPException
from api.schemas.models import PreprocessRequest, PreprocessResponse
from src.multimodal_biometrics.data.parquet_cache import cache_exists, save_modality_cache
from src.multimodal_biometrics.data.preprocessing import (
    discover_person_dirs,
    preprocess_all_parallel,
        )
logger = logging.getLogger(__name__)
router = APIRouter(prefix="/preprocess", tags=["preprocessing"])

@router.post("/run", response_model=PreprocessResponse)
async def run_preprocessing(request: PreprocessRequest) -> PreprocessResponse:
    """Run Ray-parallel preprocessing and cache to parquet."""
    try:


        if cache_exists(request.cache_dir):
            return PreprocessResponse(
                status="skipped",
                message=f"Cache already exists at {request.cache_dir}. Delete to re-run.",
                cache_dir=request.cache_dir,
            )

        person_dirs = discover_person_dirs(request.raw_dir, request.num_people)
        person_ids = list(range(len(person_dirs)))

        results = preprocess_all_parallel(
            person_dirs,
            fp_size=tuple(request.fingerprint_size),
            iris_size=tuple(request.iris_size),
            num_cpus=request.num_cpus,
        )

        for modality in ["fingerprint", "iris_left", "iris_right"]:
            save_modality_cache(
                results[modality], person_ids,
                f"{request.cache_dir}/{modality}.parquet",
            )

        valid = sum(
            1 for f, l, r in zip(results["fingerprint"], results["iris_left"], results["iris_right"])
            if f and l and r
        )

        return PreprocessResponse(
            status="success",
            message="Preprocessing complete",
            num_processed=valid,
            cache_dir=request.cache_dir,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Preprocessing failed")
        raise HTTPException(status_code=500, detail=str(e))
