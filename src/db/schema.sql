-- ══════════════════════════════════════════════════════════════════════════════
-- Multimodal Biometric Recognition — PostgreSQL Schema
-- ══════════════════════════════════════════════════════════════════════════════
-- Tracks the complete ML pipeline lifecycle:
--   1. data_ingestion    — raw data arrivals and preprocessing runs
--   2. training_runs     — training jobs with hyperparams and metrics
--   3. evaluation_runs   — model evaluation results + drift detection
--   4. inference_logs    — prediction requests and responses
--
-- Designed for Amazon RDS PostgreSQL in production.
-- ══════════════════════════════════════════════════════════════════════════════

-- ── Extensions ──────────────────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ══════════════════════════════════════════════════════════════════════════════
-- 1. DATA INGESTION
-- ══════════════════════════════════════════════════════════════════════════════
-- Logs every data ingestion event: new data detection + preprocessing.
-- One row per ingestion run (typically daily via Prefect schedule).

CREATE TABLE IF NOT EXISTS data_ingestion (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_timestamp       TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),

    -- Data detection
    raw_dir             TEXT NOT NULL,
    num_files_detected  INTEGER NOT NULL,
    has_new_data        BOOLEAN NOT NULL,
    latest_file_mtime   TIMESTAMP WITH TIME ZONE,

    -- Preprocessing results
    preprocessing_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (preprocessing_status IN ('pending', 'skipped', 'running', 'success', 'failed')),
    num_persons_processed INTEGER,
    cache_dir           TEXT,
    cache_size_bytes    BIGINT,

    -- DVC versioning
    dvc_version_tag     TEXT,
    dvc_commit_sha      TEXT,

    -- Timing
    preprocessing_duration_sec FLOAT,
    total_duration_sec  FLOAT,

    -- Error tracking
    error_message       TEXT,

    -- Metadata
    triggered_by        TEXT DEFAULT 'prefect_schedule'
        CHECK (triggered_by IN ('prefect_schedule', 'manual', 'api', 's3_event')),
    config_snapshot     JSONB
);

CREATE INDEX idx_data_ingestion_timestamp ON data_ingestion (run_timestamp DESC);
CREATE INDEX idx_data_ingestion_status ON data_ingestion (preprocessing_status);

-- ══════════════════════════════════════════════════════════════════════════════
-- 2. TRAINING RUNS
-- ══════════════════════════════════════════════════════════════════════════════
-- One row per training job. Stores all hyperparams, per-epoch history,
-- and final metrics. Links to the data_ingestion that produced the training data.

CREATE TABLE IF NOT EXISTS training_runs (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_timestamp       TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),

    -- Link to source data
    data_ingestion_id   UUID REFERENCES data_ingestion(id),

    -- Hyperparameters
    epochs_configured   INTEGER NOT NULL,
    batch_size          INTEGER NOT NULL,
    learning_rate       FLOAT NOT NULL,
    dropout             FLOAT NOT NULL,
    l2_reg              FLOAT NOT NULL,
    classifier_units    INTEGER NOT NULL,
    fingerprint_frozen  BOOLEAN NOT NULL DEFAULT TRUE,
    use_amp             BOOLEAN NOT NULL DEFAULT TRUE,
    seed                INTEGER NOT NULL DEFAULT 42,
    val_split           FLOAT NOT NULL DEFAULT 0.2,

    -- Early stopping config
    early_stopping_enabled  BOOLEAN NOT NULL DEFAULT TRUE,
    early_stopping_patience INTEGER DEFAULT 7,
    early_stopping_monitor  TEXT DEFAULT 'val_loss',
    early_stopping_min_delta FLOAT DEFAULT 0.001,

    -- Dataset info
    num_classes         INTEGER NOT NULL,
    train_size          INTEGER NOT NULL,
    val_size            INTEGER NOT NULL,
    used_cache          BOOLEAN NOT NULL DEFAULT FALSE,

    -- Results
    status              TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'success', 'failed', 'stopped_early')),
    epochs_completed    INTEGER,
    best_val_accuracy   FLOAT,
    best_val_loss       FLOAT,
    best_epoch          INTEGER,
    final_train_loss    FLOAT,

    -- Per-epoch history (stored as JSONB arrays for querying)
    epoch_history       JSONB,
    -- Example: {"train_loss": [0.5, 0.4, ...], "val_loss": [...], "val_acc": [...]}

    -- Artifacts
    checkpoint_path     TEXT,
    dvc_version_tag     TEXT,
    mlflow_run_id       TEXT,
    mlflow_experiment   TEXT,

    -- Timing
    training_duration_sec FLOAT,

    -- Error tracking
    error_message       TEXT,

    -- Metadata
    triggered_by        TEXT DEFAULT 'prefect_schedule',
    config_snapshot     JSONB
);

CREATE INDEX idx_training_timestamp ON training_runs (run_timestamp DESC);
CREATE INDEX idx_training_status ON training_runs (status);
CREATE INDEX idx_training_best_acc ON training_runs (best_val_accuracy DESC);

-- ══════════════════════════════════════════════════════════════════════════════
-- 3. EVALUATION RUNS
-- ══════════════════════════════════════════════════════════════════════════════
-- One row per evaluation. Stores metrics, drift detection results, and
-- links to the training run that produced the evaluated model.

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_timestamp       TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),

    -- Link to training
    training_run_id     UUID REFERENCES training_runs(id),
    checkpoint_path     TEXT NOT NULL,

    -- Overall metrics
    status              TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'success', 'failed', 'skipped')),
    accuracy            FLOAT,
    precision_score     FLOAT,
    recall              FLOAT,
    f1_score            FLOAT,
    num_samples         INTEGER,
    num_classes         INTEGER,

    -- Per-class metrics (JSONB for flexible schema)
    classification_report JSONB,
    confusion_matrix    JSONB,

    -- Drift detection
    drift_detected      BOOLEAN DEFAULT FALSE,
    accuracy_drop       FLOAT,
    f1_drop             FLOAT,
    drift_threshold_accuracy FLOAT DEFAULT 0.05,
    drift_threshold_f1  FLOAT DEFAULT 0.05,
    best_historical_accuracy FLOAT,
    best_historical_f1  FLOAT,
    drift_action        TEXT DEFAULT 'none'
        CHECK (drift_action IN ('none', 'retrain_recommended', 'alert_sent', 'auto_retrain_triggered')),

    -- Artifacts
    report_path         TEXT,
    plots_generated     BOOLEAN DEFAULT FALSE,
    mlflow_run_id       TEXT,

    -- Timing
    evaluation_duration_sec FLOAT,

    -- Error tracking
    error_message       TEXT,

    -- Metadata
    triggered_by        TEXT DEFAULT 'prefect_schedule',
    config_snapshot     JSONB
);

CREATE INDEX idx_evaluation_timestamp ON evaluation_runs (run_timestamp DESC);
CREATE INDEX idx_evaluation_drift ON evaluation_runs (drift_detected) WHERE drift_detected = TRUE;
CREATE INDEX idx_evaluation_accuracy ON evaluation_runs (accuracy DESC);

-- ══════════════════════════════════════════════════════════════════════════════
-- 4. INFERENCE LOGS
-- ══════════════════════════════════════════════════════════════════════════════
-- One row per prediction request. Tracks inputs, outputs, latency, and
-- which model version served the request.

CREATE TABLE IF NOT EXISTS inference_logs (
    id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    request_timestamp   TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),

    -- Request info
    request_type        TEXT NOT NULL
        CHECK (request_type IN ('triplet', 'subject_dir')),
    fingerprint_path    TEXT,
    iris_left_path      TEXT,
    iris_right_path     TEXT,
    subject_dir         TEXT,

    -- Model info
    checkpoint_path     TEXT NOT NULL,
    training_run_id     UUID REFERENCES training_runs(id),
    model_num_classes   INTEGER,

    -- Prediction results
    status              TEXT NOT NULL DEFAULT 'success'
        CHECK (status IN ('success', 'failed', 'missing_modality')),
    predicted_class     INTEGER,
    confidence          FLOAT,
    top_k_predictions   JSONB,
    -- Example: [{"class": 5, "confidence": 0.92}, {"class": 12, "confidence": 0.04}]

    -- Performance
    inference_latency_ms FLOAT,
    preprocessing_latency_ms FLOAT,

    -- Feedback (optional, for retraining)
    true_label          INTEGER,
    is_correct          BOOLEAN,

    -- Error tracking
    error_message       TEXT,

    -- Metadata
    client_ip           TEXT,
    api_version         TEXT DEFAULT 'v1'
);

CREATE INDEX idx_inference_timestamp ON inference_logs (request_timestamp DESC);
CREATE INDEX idx_inference_predicted ON inference_logs (predicted_class);
CREATE INDEX idx_inference_confidence ON inference_logs (confidence);
CREATE INDEX idx_inference_status ON inference_logs (status);

-- ══════════════════════════════════════════════════════════════════════════════
-- ANALYTICAL VIEWS
-- ══════════════════════════════════════════════════════════════════════════════

-- Daily inference summary
CREATE OR REPLACE VIEW daily_inference_summary AS
SELECT
    DATE(request_timestamp) AS date,
    COUNT(*) AS total_requests,
    COUNT(*) FILTER (WHERE status = 'success') AS successful,
    COUNT(*) FILTER (WHERE status = 'failed') AS failed,
    AVG(inference_latency_ms) AS avg_latency_ms,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY inference_latency_ms) AS p95_latency_ms,
    AVG(confidence) AS avg_confidence,
    COUNT(DISTINCT predicted_class) AS unique_classes_predicted
FROM inference_logs
GROUP BY DATE(request_timestamp)
ORDER BY date DESC;

-- Model performance trend (evaluation over time)
CREATE OR REPLACE VIEW model_performance_trend AS
SELECT
    e.run_timestamp,
    e.accuracy,
    e.f1_score,
    e.drift_detected,
    e.accuracy_drop,
    t.best_val_accuracy AS training_accuracy,
    t.epochs_completed,
    t.learning_rate
FROM evaluation_runs e
LEFT JOIN training_runs t ON e.training_run_id = t.id
WHERE e.status = 'success'
ORDER BY e.run_timestamp DESC;

-- Data freshness overview
CREATE OR REPLACE VIEW data_freshness AS
SELECT
    run_timestamp,
    num_files_detected,
    has_new_data,
    preprocessing_status,
    num_persons_processed,
    preprocessing_duration_sec,
    dvc_version_tag
FROM data_ingestion
ORDER BY run_timestamp DESC
LIMIT 30;
