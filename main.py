"""FastAPI application — multimodal biometric recognition service."""

import logging

from fastapi import FastAPI

from api.routers import evaluation, inference, preprocessing, training
from api.schemas.models import HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = FastAPI(
    title="Multimodal Biometric Recognition API",
    description="MLOps pipeline API for fingerprint + iris biometric recognition",
    version="0.1.0",
)

# Register routers
app.include_router(preprocessing.router)
app.include_router(training.router)
app.include_router(inference.router)
app.include_router(evaluation.router)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(status="ok", service="multimodal-biometrics-api")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
