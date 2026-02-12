# Multimodal Biometric Recognition — MLOps Pipeline

Production MLOps pipeline for multimodal biometric recognition (fingerprint + iris). Features Ray preprocessing, PyArrow caching, FastAPI microservices, MLflow experiment tracking, DVC data/model versioning, early stopping, and **Prefect orchestration** with scheduled pipelines and drift detection.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                  Prefect Orchestrator (orchestrator/)                    │
│                                                                         │
│  ┌─ data-ingestion (daily 02:00) ─────────────────────────────────────┐ │
│  │  detect_new_data → run_preprocessing → dvc_version_data            │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│  ┌─ model-training (weekly Sunday 04:00) ─────────────────────────────┐ │
│  │  run_training (MLflow tracked) → dvc_version_model                 │ │
│  └────────────────────────────────────────────────────────────────────┘ │
│  ┌─ evaluation-drift (daily 06:00) ───────────────────────────────────┐ │
│  │  run_evaluation → check_model_drift → send_drift_alert             │ │
│  └────────────────────────────────────────────────────────────────────┘ │
├─────────────────────────────────────────────────────────────────────────┤
│                        Hydra Config (configs/config.yaml)               │
├───────────────┬───────────────┬────────────────┬────────────────────────┤
│  Preprocessing│   Training    │   Inference    │     Evaluation         │
│  Ray parallel │ MobileNetV2   │  Load ckpt     │  Confusion matrix      │
│  → parquet    │ + IrisCNN     │  Predict       │  Classification report │
│  cache        │ + Fusion      │  Top-K scores  │  ROC curves            │
│               │ EarlyStopping │                │  Drift detection       │
│               │ MLflow track  │                │  MLflow log artifacts  │
├───────────────┴───────────────┴────────────────┴────────────────────────┤
│                    FastAPI (4 microservice routers)                      │
├───────────────┬───────────────┬────────────────┬────────────────────────┤
│ POST /preprocess/run │ POST /train/run │ POST /predict/triplet │ POST /evaluate/run │
├───────────────┴───────────────┴────────────────┴────────────────────────┤
│                    Docker Compose (7 containers)                         │
│   preprocessing:8001 │ training:8002 │ inference:8003 │ evaluation:8004  │
│          mlflow:5000 │ prefect-server:4200 │ prefect-worker             │
├─────────────────────────────────────────────────────────────────────────┤
│                    DVC Pipeline (dvc.yaml)                               │
│              preprocess → train → evaluate                               │
│          data/processed versioned │ best_model.pt versioned              │
└─────────────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
├── configs/config.yaml                 # All hyperparams + MLflow/DVC/API/Prefect config
├── orchestrator/                        # Prefect orchestration (NEW)
│   ├── tasks.py                        # Atomic tasks (data watch, preprocess, train, eval, drift)
│   ├── flows.py                        # Composed flows with scheduling
│   └── deploy.py                       # Deployment registration
├── src/multimodal_biometrics/
│   ├── data/
│   │   ├── preprocessing.py            # Ray parallel preprocessing
│   │   ├── parquet_cache.py            # PyArrow caching
│   │   └── dataset.py                  # PyTorch Dataset (cache-aware)
│   ├── model/
│   │   ├── fingerprint_mobilenet.py    # MobileNetV2 frozen backbone
│   │   ├── iris_cnn.py                 # CNN (shared left/right)
│   │   └── fusion.py                   # Feature concat + classifier
│   ├── pipeline/
│   │   ├── trainer.py                  # Training + EarlyStopping + MLflow
│   │   ├── inference.py                # Inference pipeline
│   │   └── evaluator.py               # Evaluation pipeline
│   └── utils/
│       ├── seed.py
│       ├── metrics.py
│       └── early_stopping.py           # EarlyStopping callback (NEW)
├── api/                                # FastAPI (NEW)
│   ├── schemas/models.py              # Pydantic request/response models
│   └── routers/
│       ├── preprocessing.py            # POST /preprocess/run
│       ├── training.py                 # POST /train/run
│       ├── inference.py                # POST /predict/triplet, /predict/subject
│       └── evaluation.py              # POST /evaluate/run
├── scripts/
│   ├── preprocess.py
│   ├── train.py                        # Updated with MLflow + early stopping
│   ├── predict.py
│   ├── evaluate.py                     # Evaluation script (NEW)
│   └── setup_dvc.sh                    # DVC initialization (NEW)
├── docker/                             # Docker (NEW)
│   ├── Dockerfile.base
│   ├── Dockerfile.preprocessing
│   ├── Dockerfile.training
│   ├── Dockerfile.inference
│   ├── Dockerfile.evaluation
│   └── docker-compose.yml             # 4 services + MLflow
├── dvc.yaml                            # DVC pipeline (NEW)
├── .dvc/config                         # DVC remote config (NEW)
├── tests/
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── test_pipeline.py                # Updated with early stopping + evaluator
│   └── test_api.py                     # API tests (NEW)
├── main.py                             # FastAPI app entry point
├── Makefile
└── requirements.txt
```

## Setup

```bash
pip install -e ".[dev,dvc]"

# Download dataset
kaggle datasets download -d ninadmehendale/multimodal-iris-fingerprint-biometric-data
unzip multimodal-iris-fingerprint-biometric-data.zip -d data/raw/

```

## Usage

### CLI Scripts

```bash
python scripts/preprocess.py          # Ray preprocessing → parquet
python scripts/train.py               # Train with early stopping + MLflow
python scripts/evaluate.py            # Evaluate best_model.pt
python scripts/predict.py             # Inference
```

### FastAPI

```bash
make api                               # http://localhost:8000
# or
uvicorn main:app --reload

# Endpoints:
# GET  /health
# POST /preprocess/run
# POST /train/run
# POST /predict/triplet
# POST /predict/subject
# POST /evaluate/run
# Swagger docs: http://localhost:8000/docs
```

### Docker (4 Microservices)

```bash
make docker-build                      # Build all images
make docker-up                         # Start all services
make docker-down                       # Stop

# Services:
# preprocessing  → http://localhost:8001
# training       → http://localhost:8002
# inference      → http://localhost:8003
# evaluation     → http://localhost:8004
# mlflow         → http://localhost:5000
# prefect UI     → http://localhost:4200
```

### Prefect Orchestration

```bash
# Start Prefect server (UI at http://localhost:4200)
make prefect-server

# Run flows manually
make prefect-run-ingestion             # Check for new data → preprocess → DVC version
make prefect-run-training              # Train → DVC version model
make prefect-run-evaluation            # Evaluate → drift check → alert
make prefect-run-full                  # Full pipeline end-to-end

# Deploy scheduled flows (starts long-running scheduler)
make prefect-deploy
# Schedules:
#   data-ingestion:    daily at 02:00 AM
#   model-training:    weekly Sunday at 04:00 AM
#   evaluation-drift:  daily at 06:00 AM

# Or run flows from Python
python -c "from orchestrator.flows import training_flow; training_flow(epochs=100, lr=0.001)"
```

### DVC Pipeline

```bash
dvc repro                              # Run full pipeline
dvc repro preprocess                   # Run one stage
dvc push                               # Push data/models to remote
dvc pull                               # Pull from remote
dvc metrics show                       # Show evaluation metrics
dvc params diff                        # Compare params between commits
```

### MLflow

```bash
make mlflow-server                     # Start local MLflow server
# Then train: python scripts/train.py
# View: http://localhost:5000
```

## Feature Details

### 1. Evaluation Pipeline (`scripts/evaluate.py`)

Loads `best_model.pt`, evaluates on the validation set, and produces:
- `evaluation_report.json` — accuracy, precision, recall, F1, per-class metrics
- `confusion_matrix.png` — heatmap of classification errors
- `roc_curves.png` — per-class ROC curves with AUC

### 2. FastAPI + Pydantic (`api/`)

All endpoints use Pydantic models for request/response validation. Four routers map to the four microservices. Swagger UI available at `/docs`.

### 3. Docker Microservices (`docker/`)

Five containers via `docker-compose.yml`:
- **preprocessing** (port 8001) — Ray preprocessing endpoint
- **training** (port 8002) — Training with MLflow logging
- **inference** (port 8003) — Prediction endpoint
- **evaluation** (port 8004) — Evaluation endpoint
- **mlflow** (port 5000) — MLflow tracking server

All share data and output volumes.

### 4. MLflow Integration

Training (`scripts/train.py`) logs to MLflow:
- **Parameters**: epochs, lr, batch_size, dropout, l2_reg, early_stopping config
- **Metrics**: per-epoch train_loss, val_loss, val_accuracy, val_precision, val_recall, val_f1
- **Artifacts**: `best_model.pt`
- **Model Registry**: auto-registers best model as `multimodal-biometric-model`

### 5. DVC — Data & Model Versioning

`dvc.yaml` defines three stages: `preprocess → train → evaluate`.
- **Preprocessed data** (`data/processed/*.parquet`) is versioned as DVC outputs
- **Model** (`outputs/checkpoints/best_model.pt`) is versioned
- **Metrics** (`outputs/evaluation/evaluation_report.json`) tracked for comparison
- Params from `configs/config.yaml` are tracked so `dvc params diff` shows changes

### 6. Early Stopping + best_model.pt

The `Trainer` now:
- Monitors `val_loss` (or `val_acc`) each epoch
- Counts epochs with no improvement beyond `min_delta`
- Stops training after `patience` consecutive epochs without improvement
- Always saves `best_model.pt` with the lowest val_loss / highest val_acc
- Checkpoint includes `epoch`, `model_state_dict`, `optimizer_state_dict`, `val_acc`, `val_loss`

### 7. Prefect Orchestration (`orchestrator/`)

Three scheduled flows built from reusable tasks:

**Flow 1 — Data Ingestion** (daily 02:00):
```
detect_new_data → run_preprocessing → dvc_version_data
```
- `detect_new_data`: scans raw dir, compares file count + mtime against saved state
- Skips entirely if no new files detected
- Forces cache rebuild when new data arrives
- Versions preprocessed parquet with DVC after each run

**Flow 2 — Model Training** (weekly Sunday 04:00):
```
run_training → dvc_version_model
```
- Trains with all config params (early stopping, MLflow tracking)
- Accepts parameter overrides (e.g. `training_flow(epochs=100, lr=0.001)`)
- Versions `best_model.pt` with DVC

**Flow 3 — Evaluation + Drift Detection** (daily 06:00):
```
run_evaluation → check_model_drift → send_drift_alert
```
- Evaluates current `best_model.pt` on validation set
- Compares accuracy/F1 against historical best (stored in `metrics_history.json`)
- Flags drift if accuracy drops >5% or F1 drops >5% (configurable thresholds)
- Logs `⚠ DRIFT ALERT` with details (extend `send_drift_alert` for Slack/email)

**Flow 4 — Full Pipeline** (manual):
```
data_ingestion_flow → training_flow → evaluation_drift_flow
```
- Runs all three flows sequentially for initial setup or major data changes

## Performance Benchmarks

Run `make benchmark` to compare raw BMP loading vs parquet cached loading:

```bash
python scripts/benchmark.py
```

Measures 5 dimensions across both loading paths:

| # | Benchmark | What it measures |
|---|-----------|-----------------|
| 1 | Dataset init | Time to scan dirs vs read parquet files |
| 2 | Single sample latency | `__getitem__` cost: PIL open+resize+ToTensor vs bytes→numpy→tensor |
| 3 | Full dataset iteration | All 45 samples sequentially |
| 4 | DataLoader throughput | Batched loading with 0 and 2 workers |
| 5 | Peak memory | tracemalloc during full iteration |

Sample output (45 subjects, CPU):
```
══════════════════════════════════════════════════════════════════════
  SUMMARY — Raw BMP vs Parquet Cache
══════════════════════════════════════════════════════════════════════
Metric                                 Raw (BMP)       Cached      Speedup
──────────────────────────────────────────────────────────────────────
Dataset init                             15.2ms       45.8ms        0.3×
Single sample (mean)                     12.1ms        0.3ms       40.3×
Full iteration                          540.5ms       13.8ms       39.2×
DataLoader (workers=0)                  558.2ms       18.4ms       30.3×
DataLoader (workers=2)                  312.6ms       15.1ms       20.7×
```

**Key takeaway:** Cached loading is ~30-40× faster per sample because it skips
PIL image open, color conversion, and resize — the parquet stores pre-resized
uint8 bytes that only need `frombuffer → reshape → tensor`. Dataset init is
slower for cached (reads 3 parquet files upfront) but this is a one-time cost
that pays for itself after the first epoch.
