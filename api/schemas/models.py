"""Pydantic schemas for API request/response validation."""

from pydantic import BaseModel, Field


# ── Health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    service: str
    version: str = "0.1.0"


# ── Preprocessing ────────────────────────────────────────────────────────────

class PreprocessRequest(BaseModel):
    raw_dir: str = Field(..., description="Path to raw dataset directory")
    cache_dir: str = Field(default="data/processed", description="Output parquet cache directory")
    num_people: int = Field(default=45, ge=1)
    num_cpus: int = Field(default=4, ge=1)
    fingerprint_size: list[int] = Field(default=[128, 128])
    iris_size: list[int] = Field(default=[64, 64])


class PreprocessResponse(BaseModel):
    status: str
    message: str
    num_processed: int = 0
    cache_dir: str = ""


# ── Training ─────────────────────────────────────────────────────────────────

class TrainRequest(BaseModel):
    raw_dir: str = Field(..., description="Path to raw dataset directory")
    cache_dir: str = Field(default="data/processed", description="Path to parquet cache directory")
    num_people: int = Field(default=45, ge=1)
    epochs: int = Field(default=50, ge=1)
    batch_size: int = Field(default=8, ge=1)
    lr: float = Field(default=1e-4, gt=0)
    val_split: float = Field(default=0.2, gt=0, lt=1)
    seed: int = Field(default=42)
    checkpoint_dir: str = Field(default="outputs/checkpoints")
    early_stopping_enabled: bool = Field(default=True)
    early_stopping_patience: int = Field(default=7, ge=1)
    early_stopping_monitor: str = Field(default="val_loss")
    mlflow_enabled: bool = Field(default=True)


class TrainResponse(BaseModel):
    status: str
    message: str
    best_val_acc: float = 0.0
    best_val_loss: float = 0.0
    epochs_trained: int = 0
    checkpoint_path: str = ""


# ── Inference ────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    fingerprint_path: str = Field(..., description="Path to fingerprint image")
    iris_left_path: str = Field(..., description="Path to left iris image")
    iris_right_path: str = Field(..., description="Path to right iris image")


class PredictSubjectDirRequest(BaseModel):
    subject_dir: str = Field(..., description="Path to subject directory")


class PredictResponse(BaseModel):
    predicted_class: int
    confidence: float
    top_k: list[dict] = Field(default_factory=list, description="Top-K predictions")


# ── Evaluation ───────────────────────────────────────────────────────────────

class EvaluateRequest(BaseModel):
    raw_dir: str = Field(..., description="Path to raw dataset directory")
    cache_dir: str = Field(default="data/processed", description="Path to parquet cache directory")
    checkpoint_path: str = Field(default="outputs/checkpoints/best_model.pt")
    output_dir: str = Field(default="outputs/evaluation")
    num_people: int = Field(default=45, ge=1)
    val_split: float = Field(default=0.2, gt=0, lt=1)
    seed: int = Field(default=42)
    generate_plots: bool = Field(default=True)


class EvaluateResponse(BaseModel):
    status: str
    message: str
    overall_metrics: dict = Field(default_factory=dict)
    num_samples: int = 0
    report_path: str = ""
